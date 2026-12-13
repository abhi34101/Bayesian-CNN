import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from .models import BB4Conv3FC, BBAlexNet, BBResNet20

class PredictionModel(nn.Module):
    """Adapt a Bayesian classifier to MLflow's single-tensor prediction interface.

    Discards the KL value returned by the wrapped model and returns raw class
    logits. It does not average Monte Carlo predictions or disable stochastic
    weight sampling, and it shares parameters with the original model.
    """

    def __init__(self, model):
        """Register the classifier to export or serve.

        Args:
            model (nn.Module): Classifier whose forward returns ``(logits, KL)``.
                The model is stored by reference rather than copied.
        """
        super().__init__()
        self.model = model

    def forward(self, inputs):
        """Return one sampled set of class logits without the accompanying KL.

        Args:
            inputs (torch.Tensor): Preprocessed image batch accepted by the model.

        Returns:
            torch.Tensor: Raw logits of shape ``(B, numclasses)``. Apply softmax
            externally to obtain probabilities for this sampled forward pass.
        """
        logits, _ = self.model(inputs)
        return logits

class loss_ELBO(nn.Module):
    """Negative-ELBO estimator with full-training-set likelihood scaling.

    Computes ``train_size * mean_nll + beta * KL``. For multiple weight samples,
    supply the mean of their log probabilities, rather than the log of their
    mean probabilities. Beta=1 preserves the standard likelihood/KL balance.
    """
    def __init__(self, train_size):
        """Store the dataset size used to scale each minibatch likelihood estimate.

        Args:
            train_size (int): Positive number of training examples, not the batch
                size or the number of minibatches.
        """
        super(loss_ELBO, self).__init__()
        self.train_size = train_size

    def forward(self, input, target, kl, beta):
        """Combine the scaled data-fit term with weighted KL regularization.

        Args:
            input (torch.Tensor): Class log probabilities of shape ``(B, C)``,
                averaged over weight samples when estimating the Monte Carlo ELBO.
            target (torch.Tensor): Class indices of shape ``(B,)`` and dtype int64.
            kl (torch.Tensor): Scalar model KL, summed over Bayesian parameters.
            beta (float): KL multiplier; normally 1, or an annealed warmup value.

        Returns:
            torch.Tensor: Differentiable scalar negative-ELBO estimate. Its scale
            is that of a full-dataset objective rather than a mean per-example loss.
        """
        return Fn.nll_loss(input, 
                           target, 
                           reduction='mean') * self.train_size + beta * kl

class BetaScheduler:
    """Stateless linear or cosine warmup toward a configurable target beta.

    Calling the instance with a zero-based epoch returns that epoch's beta.
    The first epoch uses progress 1/warmup_epochs; the last warmup epoch reaches
    target_beta, which is held thereafter. Cosine is an increasing ramp,
    rather than cosine decay or a restart schedule.
    """
    def __init__(self, warmup_epochs, method="linear", target_beta=1.0):
        """Configure KL warmup without changing the model or optimizer.

        Args:
            warmup_epochs (int): Number of warmup epochs. A nonpositive value
                disables warmup and returns target_beta for every epoch.
            method (str): Case-insensitive ``linear`` or ``cosine``. Leading and
                trailing whitespace is ignored. Defaults to ``linear``.
            target_beta (float): Finite, nonnegative final KL multiplier.
                Defaults to 1.0. Zero disables the KL penalty.

        Raises:
            ValueError: If method is unsupported or target_beta is negative or
                nonfinite, even when warmup is disabled.
        """
        self.warmup_epochs = warmup_epochs
        self.method = method.strip().lower()
        self.target_beta = float(target_beta)
        if not math.isfinite(self.target_beta) or self.target_beta < 0:
            raise ValueError("target_beta must be finite and nonnegative.")

        if self.method not in {"linear", "cosine"}:
            raise ValueError(f"Unsupported beta schedule: {method}")

    def __call__(self, epoch):
        """Compute the KL weight for an epoch without advancing internal state.

        Args:
            epoch (int): Zero-based training epoch; normally nonnegative.

        Returns:
            float: Beta in [0, target_beta]. Returns target_beta once warmup
            completes or when warmup_epochs is nonpositive.
        """
        if self.warmup_epochs <= 0:
            return self.target_beta

        progress = min(
            1.0,
            max(0.0, (epoch + 1) / self.warmup_epochs),
        )

        if self.method == "linear":
            return self.target_beta * progress

        return self.target_beta * 0.5 * (1.0 - math.cos(math.pi * progress))

def createOptimizer(model_params, config):
    """Construct a PyTorch optimizer from parameters and a configuration mapping.

    Args:
        model_params (iterable): Trainable parameters or PyTorch parameter-group
            dictionaries. Construct the optimizer after moving the model to its
            training device.
        config (dict): Required ``name`` selects SGD, Adam, AdamW, or RMSprop,
            case-insensitively. Remaining keys, such as ``lr``, are passed to
            that optimizer unchanged. The original mapping is not modified.

    Returns:
        torch.optim.Optimizer: Configured optimizer bound to model_params.

    Raises:
        KeyError: If config lacks name.
        ValueError: If the optimizer name or its numeric settings are invalid.
        TypeError: If an argument is unsupported by the selected optimizer.
    """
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
    """Construct a supported Bayesian image classifier from shared settings.

    Args:
        model_name (str): ``4Conv3FC``, ``AlexNet``, or ``ResNet20``,
            case-insensitively. The first expects 32 by 32 images, the second
            128 by 128; ResNet20 uses adaptive global pooling.
        channels (int): Input channel count: 3 for CIFAR, 1 for TissueMNIST.
        numclasses (int): Number of classification outputs.
        bayesian_params (dict): Required keys ``prior_mu``, ``prior_sigma``,
            ``posterior_mu_init``, and ``posterior_rho_init``. Initialization
            values are ``(mean, std)`` pairs; prior_sigma is a positive std.
        device (str or torch.device): Initial Bayesian parameter device.

    Returns:
        ModuleWrapper: Classifier returning logits and scalar KL. Call
        ``model.to(device)`` afterward to also move any CPU-created buffers
        and parameters in batch-normalization layers.

    Raises:
        ValueError: If model_name is unsupported.
        KeyError: If a required Bayesian setting is missing.
    """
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


