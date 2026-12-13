import argparse
from pathlib import Path
import platform
import tempfile

import torch
import numpy as np
import mlflow
import json
import math

from BayesianCNN.datasets import fetchDataset
from BayesianCNN.utils import (
    createOptimizer, createBayesianNN, loss_ELBO, BetaScheduler, PredictionModel,
)
import torch.nn.functional as Fn

mlflow.set_tracking_uri('http://localhost:5000')

def cli_override(cfg, cli_args):
    """Apply explicitly supplied CLI settings to the experiment configuration.

    Args:
        cfg (dict): Parsed JSON settings with experiment_name, run_tags, and
            nested params entries for optimizer and training settings.
        cli_args (argparse.Namespace): Parsed experiment_name, model, dataset,
            optimizer, learning_rate, n_epochs, and batch_size options. None
            leaves the corresponding JSON setting unchanged.

    Returns:
        dict: The same cfg object, modified in place. learning_rate maps to
        optimizer['lr']; dataset/model overrides update run_tags.
    """
    if cli_args.experiment_name:
        cfg["experiment_name"] = cli_args.experiment_name
    if cli_args.model:
        cfg.setdefault("run_tags", {})["model"] = cli_args.model
    if cli_args.dataset:
        cfg.setdefault("run_tags", {})["dataset"] = cli_args.dataset
    if cli_args.optimizer:
        cfg["params"].setdefault("optimizer", {})["name"] = cli_args.optimizer
    if cli_args.learning_rate is not None:
        cfg["params"].setdefault("optimizer", 
                        {})["lr"] = cli_args.learning_rate
    if cli_args.n_epochs is not None:
        cfg["params"].setdefault("training", {})["n_epochs"] = cli_args.n_epochs
    if cli_args.batch_size is not None:
        cfg["params"].setdefault("training", {})["batch_size"] = cli_args.batch_size
    return cfg

def trainBayesianNN(model, optimizer, loss_func, 
                    trainloader, n_preds=1,
                    kl_beta=1.0, device=None):
    """Train one epoch with Monte Carlo likelihood estimates and weighted KL.

    Args:
        model (nn.Module): Device-ready Bayesian classifier with numclasses
            and forward outputs ``(logits, scalar_KL)``.
        optimizer (torch.optim.Optimizer): Optimizer bound to model parameters.
        loss_func (callable): Accepts mean log probabilities, labels, mean KL,
            and beta, and returns a differentiable scalar loss.
        trainloader (DataLoader): Nonempty batches of images ``(B, C, H, W)``
            and int64 class labels ``(B,)``.
        n_preds (int): Positive number of sampled forwards per batch. Defaults
            to 1; multiple computation graphs are retained until backward.
        kl_beta (float): Epoch's KL multiplier. Defaults to 1.0.
        device (str or torch.device, optional): Device for input/label tensors;
            must match the model. None preserves their current device.

    Returns:
        tuple[float, float, float, float, float]: Sample-weighted epoch loss,
        accuracy in [0, 1], raw KL, expected negative log-likelihood (NLL), and
        predictive NLL. Expected NLL averages log probabilities across weight
        samples; predictive NLL uses the log of averaged probabilities.

    Notes:
        Sets training mode and updates parameters in place. KL values are
        measured before each update and averaged over examples seen, so the
        returned KL is not a single final-model evaluation. LR and beta
        scheduling are handled by the caller.
    """
    model.train()
    train_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_kl = 0.0
    total_expected_nll = 0.0
    total_predictive_nll = 0.0

    for train_X, train_y in trainloader:
        train_X, train_y = train_X.to(device), train_y.to(device) 
        outputs = torch.zeros(train_X.shape[0], model.numclasses, n_preds).to(device)

        optimizer.zero_grad()

        kl = 0.0
        for pred_iter in range(n_preds):
            y_pred, klout = model(train_X)
            kl += klout
            outputs[:, :, pred_iter] = Fn.log_softmax(y_pred, dim=1)

        kl = kl / n_preds
        log_outputs = torch.logsumexp(outputs, dim=2) - math.log(outputs.size(2))

        
        mean_log_probs = outputs.mean(dim=2)
        loss = loss_func(mean_log_probs, train_y, kl, kl_beta)
        loss.backward()
        optimizer.step()

        batch_size = train_y.shape[0]
        total_expected_nll += Fn.nll_loss(
            mean_log_probs.detach(), train_y, reduction="sum"
        ).item()
        total_predictive_nll += Fn.nll_loss(
            log_outputs.detach(), train_y, reduction="sum"
        ).item()
        total_samples += batch_size
        total_correct += (log_outputs.argmax(dim=1)== train_y).sum().item()
        train_loss += loss.item() * batch_size
        total_kl += kl.detach().item() * batch_size
    return (
        train_loss / total_samples,
        total_correct / total_samples,
        total_kl / total_samples,
        total_expected_nll / total_samples,
        total_predictive_nll / total_samples,
    )

@torch.no_grad()
def evaluate(model, loss_func, validloader, epoch, 
             n_preds=1, kl_beta=1.0, device=None):
    """Evaluate one dataset pass without gradients using sampled Bayesian weights.

    Args:
        model (nn.Module): Device-ready classifier returning logits and KL,
            with a numclasses attribute.
        loss_func (callable): Loss accepting mean log probabilities, labels,
            mean KL, and beta. The CLI uses the training-set size for scaling.
        validloader (DataLoader): Nonempty image batches and int64 labels of
            shape ``(B,)``.
        epoch (int): Current epoch index; retained for the calling interface
            but not used in the calculation.
        n_preds (int): Positive number of sampled forwards per batch. Defaults
            to 1. Sampling remains active despite evaluation mode.
        kl_beta (float): KL multiplier, normally the same as for training in
            this epoch. Defaults to 1.0.
        device (str or torch.device, optional): Input and label device matching
            the model. None preserves the tensors' current device.

    Returns:
        tuple[float, float, float, float, float]: Sample-weighted loss,
        predictive accuracy, raw KL, expected negative log-likelihood (NLL), and
        predictive NLL. Expected NLL averages log probabilities across weight
        samples; predictive NLL uses the log of averaged probabilities.
        Loss is ELBO-style, including KL, rather than predictive NLL alone.

    Notes:
        Sets evaluation mode, freezing batch-normalization statistics, and
        disables autograd. No parameters or optimizer states are updated.
    """
    model.eval()
    valid_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_kl = 0.0
    total_expected_nll = 0.0
    total_predictive_nll = 0.0

    for valid_X, valid_y in validloader:
        valid_X, valid_y = valid_X.to(device), valid_y.to(device)
        outputs = torch.zeros(valid_X.shape[0], model.numclasses, n_preds).to(device)

        kl = 0.0
        for pred_iter in range(n_preds):
            y_pred, klout = model(valid_X)
            kl += klout
            outputs[:, :, pred_iter] = Fn.log_softmax(y_pred, dim=1)

        kl = kl / n_preds
        log_outputs = torch.logsumexp(outputs, dim=2) - math.log(outputs.size(2))

        mean_log_probs = outputs.mean(dim=2)
        batch_size = valid_y.shape[0]
        total_expected_nll += Fn.nll_loss(
            mean_log_probs, valid_y, reduction="sum"
        ).item()
        total_predictive_nll += Fn.nll_loss(
            log_outputs, valid_y, reduction="sum"
        ).item()
        total_kl += kl.item() * batch_size
        total_samples += batch_size
        valid_loss += loss_func(mean_log_probs, 
                                valid_y, 
                                kl, 
                                kl_beta).item() * batch_size
        total_correct += (log_outputs.argmax(dim=1) == valid_y).sum().item()

    return (
        valid_loss / total_samples,
        total_correct / total_samples,
        total_kl / total_samples,
        total_expected_nll / total_samples,
        total_predictive_nll / total_samples,
    )

def main(args):
    # load config file and apply CLI overrides, if any.
    """Run a configured training experiment and record its results in MLflow.

    Args:
        args (argparse.Namespace): CLI settings including the required config
            JSON path, optional configuration overrides, lr_schedule flag,
            logging_name, and register_name.

    Returns:
        None: Results are printed and logged rather than returned.

    Raises:
        FileNotFoundError: If the configuration path does not identify a file.
        json.JSONDecodeError: If the configuration is not valid JSON.
        KeyError: If required configuration sections/settings are absent.

    Notes:
        Downloads datasets as needed, selects CUDA when available, and uses
        12-worker DataLoaders. Optional LR warmup/cosine decay is separate from
        KL warmup; training.beta is the constant KL multiplier when kl_weighting
        is False, or the warmup target when True (default 1.0 in both cases).
        MLflow must be reachable at the tracking URI configured in this module.
        Saves the best validation checkpoint to checkpoints/best_model.pt in
        the active run artifacts (epoch is zero-based; ties keep the earlier model).
        This is an inference checkpoint, without optimizer/resume state.
        When logging_name is supplied, exports that best CPU pt2 prediction model using
        two test images and registers it under register_name (or the default
        '<logging_name>_registered'). The exported wrapper returns logits only.
    """
    if Path(args.config).is_file():
        with open(args.config) as f:
            cfg = json.load(f)
    else:
        raise FileNotFoundError(f"Input JSON file '{args.config}' does not exist.")

    cfg = cli_override(cfg, args)

    #mlflow log
    mlflow.set_experiment(cfg["experiment_name"])
    mlflow.set_experiment_tags(cfg["experiment_tags"])

    #unpack params
    optimizer_params = cfg["params"]["optimizer"]
    n_epochs = cfg["params"]["training"]["n_epochs"]
    batch_size = cfg["params"]["training"]["batch_size"]
    n_preds_train = cfg["params"]["training"].get("n_preds_train", cfg["params"]["training"].get("n_preds", 1))
    n_preds_valid = cfg["params"]["training"].get("n_preds_valid", cfg["params"]["training"].get("n_preds", 1))
    kl_weighting = cfg["params"]["training"]["kl_weighting"]
    configured_beta = cfg["params"]["training"].setdefault("beta", 1.0)
    bayesian_params = cfg["params"]["bayesian"]

    if kl_weighting:
        kl_warmup_epochs = cfg["params"]["training"]["kl_warmup_epochs"]
        kl_schedule = cfg["params"]["training"]["kl_schedule"]

    if n_epochs < 1:
        raise ValueError("n_epochs must be at least 1 to select a best checkpoint.")

    #load dataset
    image_size = 128 if cfg["run_tags"]["model"].lower() == "alexnet" else None
    trainset, validset, input_channels, numclasses = fetchDataset(
                                        cfg["run_tags"].get("dataset", "na"),
                                        trainval_split=0.8,
                                        test=False,
                                        image_size=image_size,
                                        )

    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                               num_workers=12, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(validset, batch_size=batch_size,
                                               num_workers=12)
    
    run_name = f"{cfg['run_tags'].get('model', 'na')}_{cfg['run_tags'].get('run_type', 'na')}"

    with tempfile.TemporaryDirectory(prefix="bayesiancnn-checkpoint-") as checkpoint_dir, \
            mlflow.start_run(run_name=run_name, log_system_metrics=True) as run:
        checkpoint_path = Path(checkpoint_dir) / "best_model.pt"
        best_valid_accuracy = -math.inf
        mlflow.log_params(cfg["params"]["optimizer"])
        mlflow.log_params(cfg["params"]["training"])
        mlflow.log_params(cfg["params"]["bayesian"])
        mlflow.log_param("lr_schedule_enabled", args.lr_schedule)

        
        if torch.cuda.is_available():
            device = "cuda"
            cfg["run_tags"].setdefault("device", "cuda")
            cfg["run_tags"].setdefault("gpu_name", torch.cuda.get_device_name(0))
        else:
            device = "cpu"
            cfg["run_tags"].setdefault("device", "cpu")
            cfg["run_tags"].setdefault("cpu_arch", platform.processor())

        mlflow.log_dict(cfg, "config.json")

        mlflow.set_tags(cfg["run_tags"])

        model = createBayesianNN(cfg["run_tags"].get("model", "na"), 
                                input_channels, 
                                numclasses,
                                bayesian_params, device=device).to(device)

        optimizer = createOptimizer(model.parameters(),  optimizer_params)

        if args.lr_schedule:
            scheduler_params = cfg["params"]["scheduler"]

            mlflow.log_params(scheduler_params)

            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=scheduler_params["start_factor"],
                end_factor=scheduler_params["end_factor"],
                total_iters=scheduler_params["warmup_epochs"]
            )

            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=n_epochs - scheduler_params["warmup_epochs"],
                eta_min=0.0005
            )

            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup, cosine],
                milestones=[scheduler_params["warmup_epochs"]]
            )

        loss_func = loss_ELBO(len(trainset))

        if kl_weighting:
            beta_scheduler = BetaScheduler(warmup_epochs=kl_warmup_epochs,
                                           method=kl_schedule,
                                           target_beta=configured_beta)

        
        for epoch in range(n_epochs):
            beta = beta_scheduler(epoch) if kl_weighting else configured_beta
            (train_loss, train_acc, train_kl,
             train_expected_nll, train_predictive_nll) = trainBayesianNN(
                                            model, optimizer, loss_func,
                                            train_loader,
                                            n_preds=n_preds_train,
                                            kl_beta=beta,
                                            device=device)

            (valid_loss, valid_acc, valid_kl,
             valid_expected_nll, valid_predictive_nll) = evaluate(model, loss_func, valid_loader,
                                            epoch, n_preds=n_preds_valid,
                                            kl_beta=beta,
                                            device=device)
            
            #print commands
            print(f'Epoch: {epoch} \tTraining Loss: {train_loss:.4f} \tTraining Accuracy: {train_acc:.4f} \tValidation Loss: {valid_loss:.4f} \tValidation Accuracy: {valid_acc:.4f} \ttrain_kl_div: {train_kl:.4f}')

            # Compare the objective components on a per-training-example scale.
            n_train = loss_func.train_size
            #log metrics to mlflow
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "train_kl": train_kl,
                    "valid_loss": valid_loss,
                    "valid_accuracy": valid_acc,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "train_expected_nll": train_expected_nll,
                    "valid_expected_nll": valid_expected_nll,
                    "train_predictive_nll": train_predictive_nll,
                    "valid_predictive_nll": valid_predictive_nll,
                    "valid_kl": valid_kl,
                    "beta": beta,
                    "train_kl_per_example": train_kl / n_train,
                    "valid_kl_per_example": valid_kl / n_train,
                    "train_weighted_kl_per_example": beta * train_kl / n_train,
                    "valid_weighted_kl_per_example": beta * valid_kl / n_train,
                    "train_loss_per_example": train_loss / n_train,
                    "valid_loss_per_example": valid_loss / n_train,
                },
                step=epoch,
                )
            if math.isfinite(valid_acc) and valid_acc > best_valid_accuracy:
                best_valid_accuracy = valid_acc
                # CPU tensors make the checkpoint portable across GPU/CPU hosts.
                torch.save({
                    "model_state_dict": {
                        name: tensor.detach().cpu()
                        for name, tensor in model.state_dict().items()
                    },
                    "config": cfg,
                    "input_channels": input_channels,
                    "numclasses": numclasses,
                    "image_size": image_size,
                    "epoch": epoch,
                    "valid_accuracy": valid_acc,
                    "valid_loss": valid_loss,
                    "beta": beta,
                    "n_preds_valid": n_preds_valid,
                    "run_id": run.info.run_id,
                    "experiment_id": run.info.experiment_id,
                }, checkpoint_path)
                # Reuse one artifact path, keeping only the best checkpoint.
                mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")
                mlflow.log_metrics({
                    "best_valid_accuracy": valid_acc,
                    "best_epoch": epoch,
                }, step=epoch)

            if args.lr_schedule:
                scheduler.step()

        if not checkpoint_path.exists():
            raise RuntimeError("No finite validation accuracy; no best checkpoint was saved.")

        # Any optional model export/registration must use the selected checkpoint.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])

        # Export the best model when requested.
        if args.logging_name is not None:
            if args.register_name is None:
                args.register_name = f"{args.logging_name}_registered"
            testset, _, _ = fetchDataset(
                cfg["run_tags"]["dataset"], test=True, image_size=image_size,
            )
            example_inputs = torch.stack([testset[i][0] for i in range(2)])
            input_example = example_inputs.cpu().numpy()

            # Export on CPU so the saved model can also run without a GPU.
            prediction_model = PredictionModel(model).cpu().eval()
            with torch.no_grad():
                example_outputs = prediction_model(example_inputs.cpu()).numpy()
            signature = mlflow.models.infer_signature(input_example, example_outputs)

            mlflow.pytorch.log_model(
                prediction_model, name=args.logging_name,
                code_paths=["src/BayesianCNN"],
                registered_model_name=args.register_name,
                serialization_format="pt2",
                input_example=input_example,
                signature=signature,
                step=checkpoint["epoch"],
            )
    return None

if __name__=='__main__':
    parser = argparse.ArgumentParser(
        description="""
        Train a Pytorch Bayesian Image Classification Model.
        """
        )
    parser.add_argument('config', 
                        type=str, 
                        help="JSON file containing params and additional information on the experiment and run.")
    parser.add_argument('--lr_schedule', action="store_true", 
                        help="Enable learning rate scheduling.")
    parser.add_argument('--logging_name', 
                        default=None, 
                        type=str, 
                        help="Model name for logging to MLFlow." )
    parser.add_argument('--register_name',
                        default=None,
                        type=str,
                        help="New or existing model registration name for deployment.")
    parser.add_argument('--experiment_name', 
                        type=str, 
                        help="Name for a new or existing experiment set.")
    parser.add_argument('--model', 
                        type=str,
                        help="""Choose between 4Conv3FC,
                        AlexNet, and ResNet20.""")
    parser.add_argument('--dataset',
                        type=str,
                        help="""Choose between CIFAR10 (32x32), 
                        CIFAR100 (32x32), and TissueMNIST (128x128) 
                        datasets.""")
    parser.add_argument('--optimizer',
                        type=str,
                        help="""Choice of optimizer""")
    parser.add_argument('--learning_rate',
                        type=float,
                        help="""Set the learning rate for the optimizer.""")
    parser.add_argument('--n_epochs',
                        type=int,
                        help="""Set the number of epochs""")
    parser.add_argument('--batch_size',
                        type=int,
                        help="""Set the batch size for training.""")
    
    inargs = parser.parse_args()

    main(inargs)
    


