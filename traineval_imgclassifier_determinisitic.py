"""Train a deterministic 4Conv3FC baseline with MLflow tracking.

Uses the Bayesian classifier's dataset pipeline, split and architecture.
Loss is mean cross-entropy, equivalent to predictive NLL, without KL or
Monte Carlo samples. Best checkpoints are selected by validation accuracy.
"""

import argparse
import copy
import json
import math
from importlib.metadata import version
import platform
import tempfile
from pathlib import Path

import mlflow
import torch
from torch import nn

from BayesianCNN.datasets import fetchDataset
from CNN.utils import createCNN, createOptimizer


def cli_override(cfg, cli_args):
    """Apply supplied CLI overrides without changing unspecified config values."""
    for key in ("experiment_name",):
        if getattr(cli_args, key) is not None:
            cfg[key] = getattr(cli_args, key)
    for key in ("model", "dataset"):
        if getattr(cli_args, key) is not None:
            cfg.setdefault("run_tags", {})[key] = getattr(cli_args, key)
    for option, key in (("optimizer", "name"), ("learning_rate", "lr")):
        if getattr(cli_args, option) is not None:
            cfg["params"]["optimizer"][key] = getattr(cli_args, option)
    for key in ("n_epochs", "batch_size"):
        if getattr(cli_args, key) is not None:
            cfg["params"]["training"][key] = getattr(cli_args, key)
    return cfg


def trainCNN(model, optimizer, loss_func, trainloader, device=None):
    """Update one epoch; return sample-weighted mean cross-entropy and accuracy."""
    model.train()
    total_loss = total_correct = total_samples = 0
    for train_X, train_y in trainloader:
        train_X, train_y = train_X.to(device), train_y.to(device)
        optimizer.zero_grad()
        logits = model(train_X)
        loss = loss_func(logits, train_y)
        loss.backward()
        optimizer.step()
        batch_size = train_y.shape[0]
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == train_y).sum().item()
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model, loss_func, validloader, epoch=None, device=None):
    """Return mean cross-entropy and accuracy without modifying model weights.

    epoch is accepted for consistency with the Bayesian evaluation interface.
    """
    model.eval()
    total_loss = total_correct = total_samples = 0
    for valid_X, valid_y in validloader:
        valid_X, valid_y = valid_X.to(device), valid_y.to(device)
        logits = model(valid_X)
        batch_size = valid_y.shape[0]
        total_samples += batch_size
        total_loss += loss_func(logits, valid_y).item() * batch_size
        total_correct += (logits.argmax(dim=1) == valid_y).sum().item()
    return total_loss / total_samples, total_correct / total_samples


def main(args):
    """Train, track system/epoch metrics and retain the best validation model.

    Accepts the shared JSON format but excludes Bayesian-only settings from
    the effective configuration. Checkpoints contain inference state, not
    optimizer state for training resumption. Epoch indices are zero-based.
    Optional pt2 export/registration uses the best model and validation images.
    """
    with open(args.config) as handle:
        cfg = cli_override(json.load(handle), args)
    cfg = copy.deepcopy(cfg)
    cfg["params"].pop("bayesian", None)
    training = cfg["params"]["training"]
    for key in list(training):
        if key.startswith(("kl_", "n_preds")) or key == "beta":
            training.pop(key)
    n_epochs, batch_size = training["n_epochs"], training["batch_size"]
    if n_epochs < 1 or batch_size < 1:
        raise ValueError("n_epochs and batch_size must be positive.")
    tags = cfg.setdefault("run_tags", {})
    model_name = tags.get("model", "4Conv3FC")
    if model_name.lower() != "4conv3fc":
        raise ValueError("Only the deterministic 4Conv3FC model is supported.")
    dataset_name = tags.get("dataset", "CIFAR10")
    if dataset_name.lower() not in ("cifar10", "cifar100"):
        raise ValueError("4Conv3FC supports CIFAR10 and CIFAR100 at 32x32.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    tags.update(model=model_name, dataset=dataset_name, model_type="deterministic", device=device)
    if device == "cuda":
        tags["gpu_name"] = torch.cuda.get_device_name(0)
        tags.pop("cpu_arch", None)
    else:
        tags["cpu_arch"] = platform.processor()
        tags.pop("gpu_name", None)
    trainset, validset, input_channels, numclasses = fetchDataset(
        dataset_name, trainval_split=0.8, test=False, image_size=32,
    )
    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, num_workers=args.num_workers, shuffle=True,
    )
    valid_loader = torch.utils.data.DataLoader(
        validset, batch_size=batch_size, num_workers=args.num_workers,
    )
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(cfg["experiment_name"])
    mlflow.set_experiment_tags(cfg.get("experiment_tags", {}))
    run_name = f"{model_name}_deterministic_{tags.get('run_type', 'baseline')}"
    with tempfile.TemporaryDirectory(prefix="cnn-checkpoint-") as checkpoint_dir, \
            mlflow.start_run(run_name=run_name, log_system_metrics=True) as run:
        mlflow.log_params(cfg["params"]["optimizer"])
        mlflow.log_params(training)
        mlflow.log_params({"lr_schedule_enabled": args.lr_schedule,
                           "initialization": "pytorch_default", "num_workers": args.num_workers})
        mlflow.log_dict(cfg, "config.json")
        mlflow.set_tags(tags)
        model = createCNN(model_name, input_channels, numclasses, device=device)
        optimizer = createOptimizer(model.parameters(), cfg["params"]["optimizer"])
        if args.lr_schedule:
            schedule = cfg["params"]["scheduler"]
            warmup_epochs = schedule["warmup_epochs"]
            if not 0 < warmup_epochs < n_epochs:
                raise ValueError("LR scheduling requires 0 < warmup_epochs < n_epochs.")
            mlflow.log_params(schedule)
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=schedule["start_factor"],
                end_factor=schedule["end_factor"], total_iters=warmup_epochs,
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_epochs - warmup_epochs, eta_min=1e-6,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs],
            )
        loss_func = nn.CrossEntropyLoss()
        best_valid_accuracy = -math.inf
        checkpoint_path = Path(checkpoint_dir) / "best_model.pt"
        for epoch in range(n_epochs):
            train_loss, train_acc = trainCNN(model, optimizer, loss_func, train_loader, device=device)
            valid_loss, valid_acc = evaluate(model, loss_func, valid_loader, epoch, device=device)
            print(f"Epoch: {epoch}\tTraining Loss: {train_loss:.4f}\tTraining Accuracy: {train_acc:.4f}"
                  f"\tValidation Loss: {valid_loss:.4f}\tValidation Accuracy: {valid_acc:.4f}")
            mlflow.log_metrics({
                "train_loss": train_loss, "train_accuracy": train_acc,
                "valid_loss": valid_loss, "valid_accuracy": valid_acc,
                "train_predictive_nll": train_loss, "valid_predictive_nll": valid_loss,
                "train_loss_per_example": train_loss, "valid_loss_per_example": valid_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }, step=epoch)
            if math.isfinite(valid_acc) and valid_acc > best_valid_accuracy:
                best_valid_accuracy = valid_acc
                torch.save({
                    "model_state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                    "config": cfg, "input_channels": input_channels, "numclasses": numclasses,
                    "image_size": 32, "epoch": epoch, "valid_accuracy": valid_acc,
                    "valid_loss": valid_loss, "run_id": run.info.run_id,
                    "experiment_id": run.info.experiment_id,
                }, checkpoint_path)
                mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")
                mlflow.log_metrics({"best_valid_accuracy": valid_acc, "best_epoch": epoch}, step=epoch)
            if args.lr_schedule:
                scheduler.step()
        if not checkpoint_path.exists():
            raise RuntimeError("No finite validation accuracy; no best checkpoint was saved.")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        if args.logging_name is not None:
            prediction_model = model.cpu().eval()
            example_inputs = torch.stack([validset[i][0] for i in range(2)])
            input_example = example_inputs.numpy()
            with torch.no_grad():
                example_outputs = prediction_model(example_inputs).numpy()
            mlflow.pytorch.log_model(
                prediction_model, name=args.logging_name, code_paths=["src/CNN"],
                registered_model_name=args.register_name or f"{args.logging_name}_registered",
                serialization_format="pt2", input_example=input_example,
                pip_requirements=[f"{name}=={version(name)}" for name in ("torch", "numpy", "mlflow")],
                signature=mlflow.models.infer_signature(input_example, example_outputs),
            )


def parse_args():
    """Parse options matching the Bayesian runner, plus device/worker controls."""
    parser = argparse.ArgumentParser(description="Train a deterministic 4Conv3FC image classifier.")
    parser.add_argument("config", help="JSON experiment configuration.")
    parser.add_argument("--lr_schedule", action="store_true", help="Enable LR warmup and cosine decay.")
    for key in ("logging_name", "register_name", "experiment_name", "model", "dataset", "optimizer"):
        parser.add_argument(f"--{key}", default=None)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--n_epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--num_workers", type=int, default=12)
    parser.add_argument("--tracking_uri", default="http://localhost:5000")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
