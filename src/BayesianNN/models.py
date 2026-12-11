import torch.nn as nn
from .layers import BBConv2d, BBLinear, ModuleWrapper
from .ResNetBlock import BasicBlock

class BB4Conv3FC(ModuleWrapper):
    """Bayesian image classifier with four convolutions and three linear layers.

    Intended for 32 by 32 CIFAR10/CIFAR100 images. The inherited forward method
    accepts ``(B, input_channels, 32, 32)`` and returns logits of shape
    ``(B, numclasses)`` plus the scalar model KL. Weight sampling remains active
    in evaluation mode. The fully connected input size assumes 32 by 32 images.
    """

    def __init__(self, input_channels, numclasses, 
                 priors, posterior_inits, device):
        """Construct the classifier and initialize its Bayesian layers.

        Args:
            input_channels (int): Number of channels in each input image.
            numclasses (int): Number of output classes.
            priors (dict): Gaussian ``prior_mu`` and positive
                ``prior_sigma`` standard deviation.
            posterior_inits (dict): ``posterior_mu_init`` and
                ``posterior_rho_init`` pairs of initialization mean and
                standard deviation.
            device (str or torch.device): Initial Bayesian parameter device.
                Call ``model.to(device)`` to place all parameters and buffers,
                including any batch-normalization layers, on the same device.
        """
        super(BB4Conv3FC, self).__init__()

        self.numclasses = numclasses
        self.input_channels = input_channels
        self.priors = priors
        self.posterior_inits = posterior_inits

        self.conv1 = BBConv2d(
            self.input_channels, 32, 3, 
            padding=1, device=device, 
            priors=self.priors, 
            posterior_inits=self.posterior_inits
            )
        self.act1 = nn.ReLU()
        self.conv2 = BBConv2d(
            32, 64, 3, 
            padding=1, device=device, 
            priors=self.priors,
            posterior_inits=self.posterior_inits
            )
        self.act2 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, 
                                  stride=2) #16x16 output

        self.conv3 = BBConv2d(
            64, 64, 3, 
            padding=1, device=device, 
            priors=self.priors, 
            posterior_inits=self.posterior_inits
            )
        self.act3 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, 
                                  stride=2) #8x8 output

        self.conv4 = BBConv2d(
            64, 128, 3, 
            padding=1, device=device, 
            priors=self.priors,
            posterior_inits=self.posterior_inits
            )
        self.act4 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, 
                                  stride=2) #4x4 output

        self.flatten = nn.Flatten()
        self.fc1 = BBLinear(
            128*4*4, 1024,
            device=device,
            priors=self.priors, 
            posterior_inits=self.posterior_inits
            )
        self.act5 = nn.ReLU()

        self.fc2 = BBLinear(
            1024, 516, 
            device=device,
            priors=self.priors,
            posterior_inits=self.posterior_inits
            )
        self.act6 = nn.ReLU()

        self.classifier = BBLinear(
            516, self.numclasses, 
            device=device,
            priors=self.priors,
            posterior_inits=self.posterior_inits
        )


class BBAlexNet(ModuleWrapper):
    """AlexNet-inspired Bayesian classifier for 128 by 128 images.

    The inherited forward method returns ``(logits, KL)``, where logits 
    have shape ``(B, numclasses)`` and KL is scalar. Evaluation still 
    samples weights. The fully connected input size assumes 128 by 128 
    images.
    """
    def __init__(self, input_channels, numclasses, priors, 
                 posterior_inits, device):
        """Construct the classifier and initialize its Bayesian layers.

        Args:
            input_channels (int): Number of channels in each input image.
            numclasses (int): Number of output classes.
            priors (dict): Gaussian ``prior_mu`` and positive
                ``prior_sigma`` standard deviation.
            posterior_inits (dict): ``posterior_mu_init`` and
                ``posterior_rho_init`` pairs of initialization mean and
                standard deviation.
            device (str or torch.device): Initial Bayesian parameter device.
                Call ``model.to(device)`` to place all parameters and buffers,
                including any batch-normalization layers, on the same device.
        """
        super(BBAlexNet, self).__init__()

        self.input_channels = input_channels
        self.numclasses = numclasses
        self.priors = priors
        self.posterior_inits = posterior_inits

        self.conv1 = BBConv2d(
            self.input_channels, 96, 11, stride=4,
            padding=5, 
            device=device,
            priors=self.priors,
            posterior_inits=self.posterior_inits
        ) #32X32
        self.act1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2,
                                  stride=2) # 16X16

        self.conv2 = BBConv2d(
            96, 192, 5, stride=1,
            device=device,
            padding=2, priors=self.priors,
            posterior_inits=self.posterior_inits
        ) #16x16
        self.act2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2,
                                  stride=2) #8x8

        self.conv3 = BBConv2d(
            192, 256, 3, stride=1,
            device=device,
            padding=1, priors=self.priors,
            posterior_inits=self.posterior_inits
            ) #8x8
        self.act3 = nn.ReLU()

        self.conv4 = BBConv2d(
            256, 256, 3, stride=1,
            device=device,
            padding=1, priors=self.priors,
            posterior_inits=self.posterior_inits
            ) #8x8
        self.act4 = nn.ReLU()

        self.conv5 = BBConv2d(
            256, 128, 3, stride=1,
            device=device,
            padding=1, priors=self.priors,
            posterior_inits=self.posterior_inits
            ) #8x8
        self.act5 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size= 2,
                                  stride=2) #4x4

        self.flatten = nn.Flatten()
        self.fc1 = BBLinear(
            128 * 4 * 4, 1024,
            device=device,
            priors=self.priors, 
            posterior_inits=self.posterior_inits
            )
        self.act6 = nn.ReLU()

        self.fc2 = BBLinear(
            1024, 516, 
            device=device,
            priors=self.priors,
            posterior_inits=self.posterior_inits
            )
        self.act7 = nn.ReLU()

        self.classifier = BBLinear(
            516, self.numclasses,
            device=device, 
            priors=self.priors,
            posterior_inits=self.posterior_inits
        )

class BBResNet20(ModuleWrapper):
    """Bayesian residual classifier with three stages of three residual blocks.

    Adaptive global pooling also permits other compatible spatial sizes. The inherited forward returns ``(B, numclasses)`` logits and scalar KL, including projection convolutions. Evaluation freezes batch-normalization statistics but still samples weights.
    """
    def __init__(self, input_channels, numclasses, 
                 priors=None, posterior_inits=None,
                 device=None):
        """Construct the classifier and initialize its Bayesian layers.

        Args:
            input_channels (int): Number of channels in each input image.
            numclasses (int): Number of output classes.
            priors (dict, optional): Gaussian ``prior_mu`` and positive
                ``prior_sigma`` standard deviation; None uses layer defaults.
            posterior_inits (dict, optional): ``posterior_mu_init`` and
                ``posterior_rho_init`` pairs of initialization mean and
                standard deviation; None uses layer defaults.
            device (str or torch.device, optional): Initial Bayesian parameter device.
                Call ``model.to(device)`` to place all parameters and buffers,
                including any batch-normalization layers, on the same device.
        """
        super(BBResNet20, self).__init__()
        self.input_channels = input_channels
        self.numclasses = numclasses
        self.priors = priors
        self.posterior_inits = posterior_inits

        self.conv1 = BBConv2d(
            in_channels=self.input_channels,
            out_channels=16,
            kernel_size=3,
            padding=1,
            device=device,
            priors=self.priors,
            posterior_inits=self.posterior_inits,
        )
        self.norm1 = nn.BatchNorm2d(16, device=device)
        self.act1 = nn.ReLU()

        self.stage1 = nn.Sequential(
            *[
                BasicBlock(
                    in_channels=16,
                    out_channels=16,
                    device=device,
                    priors=self.priors,
                    posterior_inits=self.posterior_inits,
                    downsample=False,
                )
                for _ in range(3)
            ]
        )

        self.stage2 = nn.Sequential(
            BasicBlock(
                in_channels=16,
                out_channels=32,
                device=device,
                priors=self.priors,
                posterior_inits=self.posterior_inits,
                downsample=True,
            ),
            *[
                BasicBlock(
                    in_channels=32,
                    out_channels=32,
                    device=device,
                    priors=self.priors,
                    posterior_inits=self.posterior_inits,
                    downsample=False,
                )
                for _ in range(2)
            ]
        )

        self.stage3 = nn.Sequential(
            BasicBlock(
                in_channels=32,
                out_channels=64,
                device=device,
                priors=self.priors,
                posterior_inits=self.posterior_inits,
                downsample=True,
            ),
            *[
                BasicBlock(
                    in_channels=64,
                    out_channels=64,
                    device=device,
                    priors=self.priors,
                    posterior_inits=self.posterior_inits,
                    downsample=False,
                )
                for _ in range(2)
            ]
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.classifier = BBLinear(
            64, self.numclasses, 
            priors=self.priors,
            posterior_inits=self.posterior_inits, device=device)
