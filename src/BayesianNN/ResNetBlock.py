
import torch.nn as nn

from .layers import ModuleWrapper, BBConv2d


class BasicBlock(ModuleWrapper):
    """Two Bayesian convolutions with batch normalization and a residual shortcut.

    Downsampling uses stride two and a learned Bayesian projection in the
    shortcut. Unlike ModuleWrapper.forward, this block returns only features.
    """
    def __init__(self, in_channels, out_channels, device, 
                 priors, posterior_inits, downsample=False):
        """Build the residual and optional projection paths.

        Args:
            in_channels (int): Number of input feature channels.
            out_channels (int): Number of output feature channels. Must equal
                in_channels when downsample is False so the identity can be added.
            device (str or torch.device): Initial Bayesian parameter device. Move
                the complete block/model with ``to(device)`` before execution.
            priors (dict or None): ``prior_mu`` and ``prior_sigma``; None selects
                the Bayesian layers' default Gaussian prior.
            posterior_inits (dict or None): Initialization ``(mean, std)`` pairs
                under ``posterior_mu_init`` and ``posterior_rho_init``.
            downsample (bool): Halve spatial resolution using stride two and
                project the shortcut to out_channels. Defaults to False.
        """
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
        """Compute residual features, add the shortcut, and apply ReLU.

        Args:
            X (torch.Tensor): Features of shape ``(B, in_channels, H, W)``.

        Returns:
            torch.Tensor: Features with out_channels and unchanged spatial size,
            or stride-two spatial size when downsampling. No KL term is returned.
        """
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
    