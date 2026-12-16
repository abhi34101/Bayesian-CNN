"""Deterministic image classification architectures."""

import torch.nn as nn


class CNN4Conv3FC(nn.Sequential):
    """Four convolutions and three linear layers matching BB4Conv3FC.

    Accepts (B, input_channels, 32, 32) images and returns (B, numclasses)
    logits. Uses PyTorch's standard Conv2d/Linear initialization, without
    dropout, batch normalization, weight sampling, or KL regularization.
    """

    def __init__(self, input_channels, numclasses, device=None):
        """Build the same layer widths, activations and pooling as BB4Conv3FC."""
        super().__init__()
        self.input_channels = input_channels
        self.numclasses = numclasses
        self.add_module("conv1", nn.Conv2d(input_channels, 32, 3, padding=1))
        self.add_module("act1", nn.ReLU())
        self.add_module("conv2", nn.Conv2d(32, 64, 3, padding=1))
        self.add_module("act2", nn.ReLU())
        self.add_module("pool1", nn.MaxPool2d(2, 2))
        self.add_module("conv3", nn.Conv2d(64, 64, 3, padding=1))
        self.add_module("act3", nn.ReLU())
        self.add_module("pool2", nn.MaxPool2d(2, 2))
        self.add_module("conv4", nn.Conv2d(64, 128, 3, padding=1))
        self.add_module("act4", nn.ReLU())
        self.add_module("pool3", nn.MaxPool2d(2, 2))
        self.add_module("flatten", nn.Flatten())
        self.add_module("fc1", nn.Linear(128 * 4 * 4, 1024))
        self.add_module("act5", nn.ReLU())
        self.add_module("fc2", nn.Linear(1024, 516))
        self.add_module("act6", nn.ReLU())
        self.add_module("classifier", nn.Linear(516, numclasses))
        if device is not None:
            self.to(device)
