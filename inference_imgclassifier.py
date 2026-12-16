"""Generate reproducible image-classifier predictions from portable checkpoints.

The official test split is used without fitting calibration or decision rules.
Analysis and MLflow tracking live in separate modules. Raw Monte Carlo samples
are optionally stored as a memory-mapped array to avoid retaining them in RAM.
"""

import argparse
import hashlib
import json
import platform
import random
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from BayesianCNN.datasets import fetchDataset
from BayesianCNN.utils import createBayesianNN


def save_json(path, values):
    """Write portable JSON and reject NaN/Infinity rather than hiding errors."""
    with open(path, "w") as handle:
        json.dump(values, handle, indent=2, allow_nan=False)
        handle.write("\n")


def file_hash(path):
    """Return a file's SHA256 fingerprint without loading the file into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_worker(worker_id):
    """Seed NumPy and Python RNGs from each DataLoader worker's Torch seed."""
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def load_checkpoint(checkpoint_path, device="auto"):
    """Construct the checkpoint's Bayesian or deterministic model and load it.

    Requires the metadata-rich checkpoint written by the training scripts, not
    a bare state dictionary or an MLflow pt2 export. Loading is strict, and
    weights_only=True prevents arbitrary object reconstruction. Bayesian eval
    mode preserves sampled weights while freezing batch-normalization state.
    Returns the device-ready model, checkpoint mapping, and resolved device.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    required = {"config", "model_state_dict", "input_channels", "numclasses"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("Expected a training checkpoint with configuration, dimensions and model_state_dict.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    cfg = checkpoint["config"]
    model_name = cfg["run_tags"]["model"]
    model_type = cfg["run_tags"].get("model_type")
    if model_type is None:
        model_type = "bayesian" if "bayesian" in cfg["params"] else "deterministic"
    if model_type == "bayesian":
        model = createBayesianNN(model_name, checkpoint["input_channels"],
                                 checkpoint["numclasses"], cfg["params"]["bayesian"], device=device)
    elif model_type == "deterministic":
        from CNN.utils import createCNN
        model = createCNN(model_name, checkpoint["input_channels"], checkpoint["numclasses"], device=device)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint, device


def class_names(dataset, numclasses):
    """Read CIFAR or MedMNIST label names, falling back to class indices."""
    base = dataset
    while isinstance(base, torch.utils.data.Subset):
        base = base.dataset
    names = getattr(base, "classes", None)
    if names is None and hasattr(base, "info"):
        labels = base.info.get("label", {})
        names = [labels.get(str(i), str(i)) for i in range(numclasses)]
    return list(names) if names is not None else [str(i) for i in range(numclasses)]


def generate_predictions(model, dataloader, numclasses, output_dir, n_preds=50,
                         device="cpu", interval_level=0.9, save_samples=True,
                         save_images=False, sample_ids=None):
    """Save MC probabilities and sufficient statistics for later analyses.

    The nonshuffled loader may yield images alone or (images, integer labels).
    Samples have layout (MC sample, image, class); summary arrays have layout
    (image, class) or (image,). NLLs use log-space calculations to avoid loss of
    information from probability underflow. Image arrays, when requested, are
    model inputs; their normalization is retained for faithful provenance.
    Returns summary arrays and a fingerprint of the ordered processed data.
    """
    if n_preds < 1 or not 0 < interval_level < 1:
        raise ValueError("n_preds must be positive and interval_level must be in (0, 1).")
    if isinstance(dataloader.sampler, torch.utils.data.RandomSampler) or dataloader.drop_last:
        raise ValueError("Prediction loaders must preserve order and must not drop the last batch.")
    total = len(dataloader.dataset)
    if total < 1:
        raise ValueError("The inference dataset is empty.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    sample_ids = np.arange(total) if sample_ids is None else np.asarray(sample_ids)
    if len(sample_ids) != total or len(np.unique(sample_ids)) != total:
        raise ValueError("sample_ids must uniquely identify every dataset example.")
    arrays = {"sample_ids": sample_ids,
              "mean_probabilities": np.empty((total, numclasses), dtype=np.float64),
              "probability_lower": np.empty((total, numclasses), dtype=np.float64),
              "probability_upper": np.empty((total, numclasses), dtype=np.float64),
              "expected_entropy": np.empty(total, dtype=np.float64),
              "winning_frequencies": np.empty((total, numclasses), dtype=np.float64)}
    sampled = None
    if save_samples:
        sampled = np.lib.format.open_memmap(output_dir / "sampled_probabilities.npy", mode="w+",
                                           dtype="float32", shape=(n_preds, total, numclasses))
    images = None
    image_digest, label_digest = hashlib.sha256(), hashlib.sha256()
    labelled = None
    offset = 0
    model.eval()
    with torch.inference_mode():
        for batch_index, batch in enumerate(dataloader):
            if isinstance(batch, (tuple, list)):
                inputs, labels = batch
            else:
                inputs, labels = batch, None
            has_labels = labels is not None
            if labelled is not None and labelled != has_labels:
                raise ValueError("All batches must consistently include or omit labels.")
            if labelled is None:
                labelled = has_labels
                if labelled:
                    arrays.update(labels=np.empty(total, dtype=np.int64),
                                  expected_nll=np.empty(total), predictive_nll=np.empty(total))
            batch_size = inputs.shape[0]
            end = offset + batch_size
            image_digest.update(inputs.cpu().contiguous().numpy().tobytes())
            if save_images:
                if images is None:
                    images = np.lib.format.open_memmap(output_dir / "images.npy", mode="w+",
                        dtype="float32", shape=(total, *inputs.shape[1:]))
                images[offset:end] = inputs.cpu().numpy()
            if labelled:
                labels = torch.as_tensor(labels)
                if labels.ndim != 1 or labels.dtype != torch.int64:
                    raise ValueError("Labels must be int64 class indices of shape (B,).")
                if torch.any((labels < 0) | (labels >= numclasses)):
                    raise ValueError("Labels are outside the checkpoint's class range.")
                arrays["labels"][offset:end] = labels.cpu().numpy()
                label_digest.update(labels.cpu().contiguous().numpy().tobytes())
            inputs = inputs.to(device)
            log_samples = []
            for _ in range(n_preds):
                output = model(inputs)
                logits = output[0] if isinstance(output, tuple) else output
                if logits.shape != (batch_size, numclasses) or not torch.isfinite(logits).all():
                    raise ValueError("Model outputs must be finite logits of shape (batch, classes).")
                log_samples.append(Fn.log_softmax(logits, dim=1))
            # Float64 statistics reduce cancellation in uncertainty decompositions.
            log_samples = torch.stack(log_samples).double()
            log_mean = torch.logsumexp(log_samples, dim=0) - np.log(n_preds)
            probs = log_samples.exp().cpu().numpy()
            arrays["mean_probabilities"][offset:end] = log_mean.exp().cpu().numpy()
            quantiles = np.quantile(probs, [(1 - interval_level) / 2, (1 + interval_level) / 2], axis=0)
            arrays["probability_lower"][offset:end], arrays["probability_upper"][offset:end] = quantiles
            arrays["expected_entropy"][offset:end] = -(probs * log_samples.cpu().numpy()).sum(axis=2).mean(axis=0)
            winners = probs.argmax(axis=2)
            arrays["winning_frequencies"][offset:end] = (winners[:, :, None] == np.arange(numclasses)).mean(axis=0)
            if labelled:
                indices = labels.to(device).view(1, -1, 1).expand(n_preds, -1, 1)
                arrays["expected_nll"][offset:end] = -log_samples.gather(2, indices).squeeze(2).mean(0).cpu().numpy()
                arrays["predictive_nll"][offset:end] = -log_mean.gather(1, labels.to(device)[:, None]).squeeze(1).cpu().numpy()
            if sampled is not None:
                sampled[:, offset:end] = probs
            offset = end
            if (batch_index + 1) % max(1, len(dataloader) // 10) == 0:
                print(f"Inference: {offset}/{total} images ({n_preds} weight samples)", flush=True)
    if offset != total:
        raise ValueError("Loader did not visit every dataset example exactly once.")
    arrays["predicted_classes"] = arrays["mean_probabilities"].argmax(axis=1)
    np.savez_compressed(output_dir / "predictions.npz", **arrays)
    if sampled is not None:
        sampled.flush()
    if images is not None:
        images.flush()
    fingerprint = hashlib.sha256((image_digest.hexdigest() + label_digest.hexdigest()).encode()
                                  + np.asarray(sample_ids).tobytes()).hexdigest()
    return arrays, fingerprint


def create_output_dir(output_dir, evaluation_name=None):
    """Create a fresh evaluation directory; never overwrite existing results."""
    name = evaluation_name or datetime.now(timezone.utc).strftime("evaluation_%Y%m%dT%H%M%S_%fZ")
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("evaluation_name must be a single directory name.")
    path = Path(output_dir) / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def run_inference(args, output_dir=None):
    """Generate holdout predictions and metadata using checkpoint data settings.

    max_samples is for smoke checks and selects an explicitly recorded prefix;
    it must not be confused with evaluation of the complete test split.
    """
    if args.batch_size < 1 or args.num_workers < 0 or args.seed < 0:
        raise ValueError("batch_size must be positive; num_workers and seed must be nonnegative.")
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model, checkpoint, device = load_checkpoint(args.checkpoint, args.device)
    cfg = checkpoint["config"]
    model_name, dataset_name = cfg["run_tags"]["model"], cfg["run_tags"]["dataset"]
    image_size = checkpoint.get("image_size") or (128 if model_name.lower() == "alexnet" else 32)
    dataset, channels, numclasses = fetchDataset(dataset_name, test=True, image_size=image_size)
    if channels != checkpoint["input_channels"] or numclasses != checkpoint["numclasses"]:
        raise ValueError("Dataset dimensions disagree with the checkpoint.")
    full_size = len(dataset)
    names = class_names(dataset, numclasses)
    transform = repr(getattr(dataset, "transform", None))
    if args.max_samples is not None:
        if not 0 < args.max_samples <= full_size:
            raise ValueError("max_samples must be between 1 and the test-set size.")
        dataset = torch.utils.data.Subset(dataset, range(args.max_samples))
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed))
    output_dir = Path(output_dir) if output_dir is not None else create_output_dir(args.output_dir, args.evaluation_name)
    arrays, fingerprint = generate_predictions(model, loader, numclasses, output_dir / "predictions",
        n_preds=args.n_preds, device=device, interval_level=args.interval_level,
        save_samples=not args.no_save_samples, save_images=args.save_images)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                            cwd=Path(__file__).parent, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    packages = {}
    for name in ("torch", "numpy", "mlflow", "matplotlib", "scikit-learn"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    metadata = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": file_hash(args.checkpoint),
        "source_training_run_id": checkpoint.get("run_id"), "source_experiment_id": checkpoint.get("experiment_id"),
        "source_experiment_name": cfg.get("experiment_name"), "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_valid_accuracy": checkpoint.get("valid_accuracy"), "model": model_name,
        "model_type": cfg["run_tags"].get("model_type", "bayesian" if "bayesian" in cfg["params"] else "deterministic"),
        "dataset": dataset_name, "dataset_split": "test", "num_samples": len(dataset), "full_test_size": full_size,
        "complete_test_split": len(dataset) == full_size, "processed_dataset_sha256": fingerprint,
        "preprocessing": transform, "image_size": image_size, "class_names": names,
        "numclasses": numclasses, "n_preds": args.n_preds, "seed": args.seed, "device": device,
        "batch_size": args.batch_size, "num_workers": args.num_workers, "interval_level": args.interval_level,
        "device_name": torch.cuda.get_device_name(torch.device(device)) if torch.device(device).type == "cuda" else platform.processor(),
        "saved_samples": not args.no_save_samples, "saved_images": args.save_images,
        "sample_layout": "MC sample, image, class", "argmax_ties": "lowest class index",
        "interval_interpretation": "Empirical quantiles across approximate posterior weight samples; no coverage guarantee",
        "git_commit": revision, "python_version": platform.python_version(), "package_versions": packages,
        "source_files_sha256": {str(path.relative_to(Path(__file__).parent)): file_hash(path)
            for path in [Path(__file__), Path(__file__).with_name("analysis.py"),
                         Path(__file__).with_name("eval_imgclassifier.py"),
                         *Path(__file__).with_name("src").rglob("*.py")] if path.is_file()},
        "reproducibility": "Seeds recorded; bitwise equality across hardware or batch sizes is not guaranteed",
        "status": "predictions_complete"}
    save_json(output_dir / "metadata.json", metadata)
    return output_dir, metadata


def add_inference_arguments(parser, require_checkpoint=True):
    """Add shared inference options to a standalone or evaluation CLI parser."""
    parser.add_argument("--checkpoint", required=require_checkpoint, help="Metadata-rich best_model.pt checkpoint.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a specific CUDA device such as cuda:1.")
    parser.add_argument("--n_preds", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=28215)
    parser.add_argument("--interval_level", type=float, default=None if not require_checkpoint else 0.9)
    parser.add_argument("--no_save_samples", action="store_true", help="Keep summaries but omit raw MC probabilities.")
    parser.add_argument("--save_images", action="store_true", help="Save model-input images for ambiguity panels (can be large).")
    parser.add_argument("--max_samples", type=int, help="Evaluate only a prefix, for smoke checks.")
    parser.add_argument("--output_dir", default="evaluation_results")
    parser.add_argument("--evaluation_name")


def main():
    """Run checkpoint inference without analysis or a tracking-server dependency."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_inference_arguments(parser)
    args = parser.parse_args()
    output_dir, _ = run_inference(args)
    print(f"Predictions saved to {output_dir}")


if __name__ == "__main__":
    main()
