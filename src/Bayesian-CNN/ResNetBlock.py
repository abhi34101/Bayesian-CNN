
import torch.nn as nn

from .layers import ModuleWrapper, BBConv2d


class BasicBlock(ModuleWrapper):
    """
    The ResNet BasicBlock with skip connection
    """
    def __init__(self, in_channels, out_channels, device, 
                 priors, posterior_inits, downsample=False):
        super(BasicBlock, self).__init__()
        self.downsample = downsample
        if downsample:
            self.conv1 = BBConv2d(
                in_channels=in_channels, 
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                stride=2,
                priors=priors,
                posterior_inits=posterior_inits,
                device=device
            )
        else:
            self.conv1 = BBConv2d(
                in_channels=in_channels, 
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                stride=1,
                priors=priors,
                posterior_inits=posterior_inits,
                device=device
            )
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU()
        self.conv2 = BBConv2d(
                in_channels=out_channels, 
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                stride=1,
                priors=priors,
                posterior_inits=posterior_inits,
                device=device
            )
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU()

        if self.downsample:
            self.skip_downsample = BBConv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=2,
                priors=priors,
                posterior_inits=posterior_inits,
                device=device
            )
            self.skip_norm = nn.BatchNorm2d(out_channels, device=device)

    def forward(self, X):
        if self.downsample:
            initial = self.skip_norm(self.skip_downsample(X))
        else:
            initial = X
        X = self.conv1(X)
        X = self.norm1(X)
        X = self.act1(X)
        X = self.conv2(X)
        X = self.norm2(X)
        X += initial
        X = self.act2(X)
        
        return X
    