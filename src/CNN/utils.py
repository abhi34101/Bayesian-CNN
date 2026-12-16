"""Model and optimizer factories for deterministic classification."""

import torch
from .models import CNN4Conv3FC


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

def createCNN(model_name, channels, numclasses, device=None):
    """Create the deterministic 4Conv3FC classifier; reject unsupported models."""
    if model_name.strip().lower() != "4conv3fc":
        raise ValueError(f"Unsupported deterministic model: {model_name}. Choose 4Conv3FC.")
    return CNN4Conv3FC(channels, numclasses, device=device)
