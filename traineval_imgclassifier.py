import argparse
from pathlib import Path
import platform

import torch
import numpy as np
import mlflow
import json
import math

from BayesianNN.datasets import fetchDataset
from BayesianNN.utils import (
    createOptimizer, createBayesianNN, loss_ELBO, BetaScheduler, PredictionModel,
)
import torch.nn.functional as Fn

mlflow.set_tracking_uri('http://localhost:5000')

def cli_override(cfg, cli_args):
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
    model.train()
    train_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_kl = 0.0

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
        total_samples += batch_size
        total_correct += (log_outputs.argmax(dim=1)== train_y).sum().item()
        train_loss += loss.item() * batch_size
        total_kl += kl.detach().item() * batch_size
    return (train_loss / total_samples, 
            total_correct / total_samples, 
            total_kl / total_samples)

@torch.no_grad()
def evaluate(model, loss_func, validloader, epoch, 
             n_preds=1, kl_beta=1.0, device=None):
    model.eval()
    valid_loss = 0.0
    total_correct = 0
    total_samples = 0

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
        total_samples += batch_size
        valid_loss += loss_func(mean_log_probs, 
                                valid_y, 
                                kl, 
                                kl_beta).item() * batch_size
        total_correct += (log_outputs.argmax(dim=1) == valid_y).sum().item()

    return valid_loss / total_samples, total_correct / total_samples

def main(args):
    # load config file and apply CLI overrides, if any.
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
    n_preds = cfg["params"]["training"]["n_preds"]
    kl_weighting = cfg["params"]["training"]["kl_weighting"]
    bayesian_params = cfg["params"]["bayesian"]

    if kl_weighting:
        kl_warmup_epochs = cfg["params"]["training"]["kl_warmup_epochs"]
        kl_schedule = cfg["params"]["training"]["kl_schedule"]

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

    with mlflow.start_run(run_name=run_name, log_system_metrics=True):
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
                eta_min=1e-6
            )

            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup, cosine],
                milestones=[scheduler_params["warmup_epochs"]]
            )

        loss_func = loss_ELBO(len(trainset))

        if kl_weighting:
            beta_scheduler = BetaScheduler(warmup_epochs=kl_warmup_epochs,
                                           method=kl_schedule)

        
        for epoch in range(n_epochs):
            beta = beta_scheduler(epoch) if kl_weighting else 1.0
            train_loss, train_acc, train_kl = trainBayesianNN(
                                            model, optimizer, loss_func,
                                            train_loader,
                                            n_preds=n_preds,
                                            kl_beta=beta,
                                            device=device)

            valid_loss, valid_acc = evaluate(model, loss_func, valid_loader,
                                            epoch, n_preds=n_preds,
                                            kl_beta=beta,
                                            device=device)
            
            #print commands
            print(f'Epoch: {epoch} \tTraining Loss: {train_loss:.4f} \tTraining Accuracy: {train_acc:.4f} \tValidation Loss: {valid_loss:.4f} \tValidation Accuracy: {valid_acc:.4f} \ttrain_kl_div: {train_kl:.4f}')

            #log metrics to mlflow
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "train_kl": train_kl,
                    "valid_loss": valid_loss,
                    "valid_accuracy": valid_acc,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                },
                step=epoch,
                )
            if args.lr_schedule:
                scheduler.step()

        #we can also log models (important), we can also register it, versioning or deploy the models.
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
                code_paths=["src/BayesianNN"],
                registered_model_name=args.register_name,
                serialization_format="pt2",
                input_example=input_example,
                signature=signature,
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
    


