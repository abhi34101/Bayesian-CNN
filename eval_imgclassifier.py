"""Evaluate image-classifier checkpoints or saved predictions, optionally in MLflow.

Each evaluation is a new run. Training histories and model registry versions
are never modified. The source experiment is inferred only after its training
run has been verified against the connected tracking store.
"""

import argparse
import json
import os
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import torch

from analysis import ANALYSES, load_predictions, run_analyses
from inference_imgclassifier import add_inference_arguments, create_output_dir, run_inference, save_json


def resolve_experiment(client, provenance, experiment_name=None):
    """Verify source-run provenance and choose an existing evaluation experiment.

    An explicit name allows evaluation in another experiment or tracking store.
    Missing source runs are then recorded as unverified, never silently guessed.
    Without an override, source-run and experiment metadata must agree.
    """
    source_run_id = provenance.get("source_training_run_id")
    verified = False
    source = None
    if source_run_id:
        from mlflow.exceptions import MlflowException
        try:
            source = client.get_run(source_run_id)
        except MlflowException as error:
            if experiment_name is None or error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
        if source is not None:
            source_experiment = provenance.get("source_experiment_id")
            if source_experiment is not None and str(source_experiment) != str(source.info.experiment_id):
                raise ValueError("Checkpoint experiment ID disagrees with its source run on this server.")
            expected_name = provenance.get("source_experiment_name")
            actual = client.get_experiment(source.info.experiment_id)
            if expected_name and expected_name != actual.name and experiment_name is None:
                raise ValueError("Source experiment name differs from the checkpoint; supply an explicit destination if it was renamed.")
            verified = True
    if experiment_name is not None:
        experiment = client.get_experiment_by_name(experiment_name)
        experiment_id = experiment.experiment_id if experiment else client.create_experiment(experiment_name)
    elif verified:
        experiment_id = source.info.experiment_id
    else:
        raise ValueError("Cannot verify the source training run. Set --experiment_name explicitly or evaluate without --log_mlflow.")
    return str(experiment_id), verified


def log_evaluation_artifacts(mlflow, output_dir, predictions_dir, upload_samples=False):
    """Upload summaries/plots and compact predictions; raw arrays are opt-in."""
    output_dir, predictions_dir = Path(output_dir), Path(predictions_dir)
    for path in output_dir.iterdir():
        if path.name == "predictions":
            continue
        if path.is_dir():
            mlflow.log_artifacts(str(path), artifact_path=f"evaluation/{path.name}")
        else:
            mlflow.log_artifact(str(path), artifact_path="evaluation")
    for path in predictions_dir.iterdir():
        if path.is_file() and (upload_samples or path.name not in {"sampled_probabilities.npy", "images.npy"}):
            mlflow.log_artifact(str(path), artifact_path="evaluation/predictions")


def main(args):
    """Run inference/analysis and publish an independent, traceable evaluation.

    A checkpoint supplies architecture, dataset, and source-run metadata. Saved
    predictions can instead be reanalysed in a fresh directory, preserving the
    original predictions and their settings. Thresholds are never fitted to test
    labels. Runtime failures leave status metadata and mark tracked runs failed.
    """
    if bool(args.checkpoint) == bool(args.predictions_dir):
        raise ValueError("Supply exactly one of --checkpoint and --predictions_dir.")
    if not 0 <= args.probability_threshold <= 1 or args.n_bins < 1 or args.top_k < 1:
        raise ValueError("Threshold must be in [0, 1]; n_bins and top_k must be positive.")
    if args.interval_level is not None and not 0 < args.interval_level < 1:
        raise ValueError("interval_level must be in (0, 1).")
    if args.predictions_dir:
        predictions_dir = Path(args.predictions_dir).resolve()
        with open(predictions_dir.parent / "metadata.json") as handle:
            metadata = json.load(handle)
        provenance = metadata.copy()
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        provenance = {"source_training_run_id": checkpoint.get("run_id"),
            "source_experiment_id": checkpoint.get("experiment_id"),
            "source_experiment_name": checkpoint["config"].get("experiment_name"),
            "model": checkpoint["config"]["run_tags"]["model"], "checkpoint_epoch": checkpoint.get("epoch")}
        metadata = provenance.copy()
    run_options = None
    mlflow = None
    if args.log_mlflow:
        import mlflow
        mlflow.set_tracking_uri(args.tracking_uri)
        experiment_id, verified = resolve_experiment(mlflow.MlflowClient(), provenance, args.experiment_name)
        n_preds = metadata.get("n_preds", args.n_preds)
        run_name = args.run_name or (f"{provenance['model']}_test_epoch{provenance.get('checkpoint_epoch', 'na')}_mc{n_preds}_"
                                    + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
        tags = {"run_type": "test_evaluation", "dataset_split": "test", "model": provenance["model"],
                "source_run_verified": str(verified).lower()}
        for name in ("source_training_run_id", "source_experiment_id"):
            if provenance.get(name) is not None:
                tags[name] = str(provenance[name])
        run_options = dict(experiment_id=experiment_id, run_name=run_name, tags=tags,
                           log_system_metrics=True)
    output_dir = create_output_dir(args.output_dir, args.evaluation_name)
    metadata.update(status="running", evaluation_name=output_dir.name)
    save_json(output_dir / "metadata.json", metadata)
    with (mlflow.start_run(**run_options) if mlflow is not None else nullcontext(None)) as run:
        try:
            if args.checkpoint:
                args.interval_level = args.interval_level if args.interval_level is not None else 0.9
                _, metadata = run_inference(args, output_dir=output_dir)
                predictions_dir = output_dir / "predictions"
            else:
                metadata["source_predictions_dir"] = str(predictions_dir)
            interval_level = args.interval_level if args.interval_level is not None else metadata["interval_level"]
            data = load_predictions(predictions_dir)
            selected = args.analyses or list(ANALYSES)
            metrics, skipped = run_analyses(data, output_dir, metadata, analyses=selected,
                probability_threshold=args.probability_threshold, interval_level=interval_level,
                n_bins=args.n_bins, top_k=args.top_k)
            metadata.update(status="complete", evaluation_name=output_dir.name,
                evaluation_created_at=datetime.now(timezone.utc).isoformat(),
                analysis_settings={"analyses": selected, "probability_threshold": args.probability_threshold,
                    "interval_level": interval_level, "ece_n_bins": args.n_bins, "ambiguous_top_k": args.top_k},
                skipped_analyses=skipped)
            # Keep source provenance distinct from this new evaluation run.
            metadata.pop("evaluation_run_id", None)
            metadata.pop("evaluation_experiment_id", None)
            if args.registered_model_uri:
                metadata["reported_registered_model_uri"] = args.registered_model_uri
                metadata["registry_association"] = "User-supplied reference; checkpoint identified by SHA256"
            if run is not None:
                metadata.update(evaluation_run_id=run.info.run_id,
                                evaluation_experiment_id=run.info.experiment_id)
            prefixed = {f"test_{name}": value for name, value in metrics.items()}
            save_json(output_dir / "summary.json", {"metrics": prefixed, "skipped_analyses": skipped,
                "num_samples": metadata["num_samples"], "complete_test_split": metadata["complete_test_split"]})
            save_json(output_dir / "metadata.json", metadata)
            if mlflow is not None:
                mlflow.log_metrics(prefixed)
                params = {name: metadata[name] for name in ("n_preds", "seed", "batch_size", "num_samples",
                          "complete_test_split", "device", "checkpoint_epoch") if metadata.get(name) is not None}
                params.update(probability_threshold=args.probability_threshold, interval_level=interval_level,
                              ece_n_bins=args.n_bins, analyses=",".join(selected))
                mlflow.log_params(params)
                mlflow.set_tags({"checkpoint_sha256": metadata["checkpoint_sha256"], "dataset": metadata["dataset"],
                                 "model_type": metadata["model_type"], "complete_test_split": str(metadata["complete_test_split"]).lower()})
                if args.registered_model_uri:
                    mlflow.set_tag("reported_registered_model_uri", args.registered_model_uri)
                log_evaluation_artifacts(mlflow, output_dir, predictions_dir, args.upload_samples)
        except Exception as error:
            metadata.update(status="failed", error_type=type(error).__name__, error=str(error))
            save_json(output_dir / "metadata.json", metadata)
            if mlflow is not None:
                mlflow.log_artifact(str(output_dir / "metadata.json"), artifact_path="evaluation")
            raise
    print(f"Evaluation saved to {output_dir}")
    return output_dir


def parse_args():
    """Parse shared inference settings and optional analysis/tracking controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_inference_arguments(parser, require_checkpoint=False)
    parser.add_argument("--predictions_dir", help="Reanalyse a saved predictions/ folder, without inference.")
    parser.add_argument("--analyses", nargs="+", choices=ANALYSES, help="Default: run every analysis.")
    parser.add_argument("--probability_threshold", type=float, default=0.1,
                        help="Fixed inclusion threshold, chosen before test evaluation.")
    parser.add_argument("--n_bins", type=int, default=15)
    parser.add_argument("--top_k", type=int, default=12, help="Number of ambiguous-case panels.")
    parser.add_argument("--log_mlflow", action="store_true")
    parser.add_argument("--tracking_uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    parser.add_argument("--experiment_name", help="Override the verified source experiment.")
    parser.add_argument("--run_name", help="Override the generated evaluation run name.")
    parser.add_argument("--registered_model_uri", help="Optional provenance reference; does not register or export a model.")
    parser.add_argument("--upload_samples", action="store_true", help="Also upload raw MC arrays and any saved images.")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
