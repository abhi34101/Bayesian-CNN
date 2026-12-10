import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from .models import BB4Conv3FC, BBAlexNet, BBResNet20

class PredictionModel(nn.Module):
    """Expose Bayesian model logits to MLflow without the training KL term."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        logits, _ = self.model(inputs)
        return logits

class loss_ELBO(nn.Module):
    def __init__(self, train_size):
        super(loss_ELBO, self).__init__()
        self.train_size = train_size

    def forward(self, input, target, kl, beta):
        return Fn.nll_loss(input, 
                           target, 
                           reduction='mean') * self.train_size + beta * kl

class BetaScheduler:
    def __init__(self, warmup_epochs, method="linear"):
        self.warmup_epochs = warmup_epochs
        self.method = method.strip().lower()

        if self.method not in {"linear", "cosine"}:
            raise ValueError(f"Unsupported beta schedule: {method}")

    def __call__(self, epoch):
        if self.warmup_epochs <= 0:
            return 1.0

        progress = min(
            1.0,
            max(0.0, (epoch + 1) / self.warmup_epochs),
        )

        if self.method == "linear":
            return progress

        return 0.5 * (1.0 - math.cos(math.pi * progress))

def createOptimizer(model_params, config):
    optimizers = {
        "sgd": torch.optim.SGD,
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "rmsprop": torch.optim.RMSprop,
    }

    
    kwargs = config.copy()
    name = kwargs.pop("name")

    key = name.strip().lower()
    if key not in optimizers:
        supported = ", ".join(optimizers)
        raise ValueError(
            f"Unsupported optimizer '{name}'. Choose from: {supported}"
        )
    
    return optimizers[key](model_params, **kwargs)

def createBayesianNN(model_name, channels, numclasses, bayesian_params, device):
    priors = {
        "prior_mu": bayesian_params["prior_mu"],
        "prior_sigma": bayesian_params["prior_sigma"]
    }

    posterior_inits = {
        "posterior_mu_init": bayesian_params["posterior_mu_init"],
        "posterior_rho_init": bayesian_params["posterior_rho_init"]
    }

    if model_name.lower() == "4conv3fc":
        return BB4Conv3FC(input_channels=channels, numclasses=numclasses, priors=priors, posterior_inits=posterior_inits, device=device)
    elif model_name.lower() == "alexnet":
        return BBAlexNet(input_channels=channels, numclasses=numclasses, priors=priors, posterior_inits=posterior_inits, device=device)
    elif model_name.lower() == "resnet20":
        return BBResNet20(input_channels=channels, numclasses=numclasses, priors=priors, posterior_inits=posterior_inits, device=device)
    else:
        raise ValueError(f"The model {model_name} is not implemented.")


