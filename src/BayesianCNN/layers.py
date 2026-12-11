import torch
import torch.nn as nn 
import torch.nn.functional as Fn

from torch.distributions import Normal, kl_divergence

class ModuleWrapper(nn.Module):
    """Run available child modules sequentially and collect their Bayesian KL terms.

    Subclasses define their execution order by registering children in forward
    order. Children must return tensors. The forward method returns
    both the final tensor and the sum of every descendant's ``loss_KL()``.
    """
    def __init__(self):
        """Initialize the PyTorch module before subclasses register their layers."""
        super(ModuleWrapper, self).__init__()

    def forward(self, X):
        """Apply child modules in registration order and sum posterior-to-prior KL.

        Args:
            X (torch.Tensor): Input accepted by the first registered child.

        Returns:
            tuple: Final child output and a differentiable scalar KL sum. The KL
            value is the integer zero if no descendant implements ``loss_KL``.
        """
        for m in self.children():
            X = m(X)

        kl = 0
        for m in self.modules():
            if hasattr(m, 'loss_KL'):
                kl += m.loss_KL()

        return X, kl


class BBConv2d(ModuleWrapper):
    """A two-dimensional convolution with independent Gaussian weight posteriors.

    Means and unconstrained scales are learned for weights and optional biases. Each sampled forward uses one weight realization shared across the batch. KL regularization is available separately through ``loss_KL()``. Grouped convolution is not used.
    """
    def __init__(self, in_channels, out_channels, kernel_size, 
                 stride=1, padding=0, dilation=1, 
                 bias=True, padding_mode='constant', device=None, 
                 dtype=torch.float32, priors=None, posterior_inits=None):
        """Allocate and initialize the convolution's variational parameters.

        Args:
            in_channels (int): Number of input image or feature channels.
            out_channels (int): Number of output feature channels.
            kernel_size (int or tuple): Kernel size, or ``(height, width)``.
            stride (int or tuple): Convolution stride. Defaults to 1.
            padding (int or tuple): Symmetric padding per side, or a pair giving
                vertical and horizontal padding. Defaults to 0.
            dilation (int or tuple): Spacing between kernel elements. Defaults to 1.
            bias (bool): Whether to learn and sample biases. Defaults to True.
            padding_mode (str): ``constant`` (zero padding), ``reflect``,
                ``replicate``, or ``circular``. Defaults to ``constant``.
            device (str or torch.device, optional): Initial parameter device.
            dtype (torch.dtype): Parameter dtype. Defaults to torch.float32.
            priors (dict, optional): ``prior_mu`` and positive ``prior_sigma``
                (standard deviation). Defaults to 0 and 0.5, respectively.
            posterior_inits (dict, optional): ``posterior_mu_init`` and
                ``posterior_rho_init`` pairs of initialization mean and standard
                deviation. Defaults to ``(0, 0.2)`` and ``(-3, 0.1)``.
        """
        super(BBConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size) 
        self.stride = stride
        self.padding = (padding, padding, padding, padding) if isinstance(padding, int) else (padding[1], padding[1], padding[0], padding[0])
        self.dilation = dilation
        self.groups = 1
        self.bias = bias
        if padding_mode in ['constant', 'reflect', 'replicate', 'circular']:
            self.padding_mode = padding_mode
        else:
            raise ValueError(f"Incorrect padding mode supplied: {padding_mode}")

        self.device = device
        self.dtype = dtype

        if priors is None:
            priors = {
                'prior_mu': 0,
                'prior_sigma': 0.5,
            }

        self.priors = priors

        if posterior_inits is None:
            posterior_inits = {
                'posterior_mu_init': (0, 0.2),
                'posterior_rho_init': (-3, 0.1),
            }

        self.posterior_inits = posterior_inits

        self.weights_mu = nn.Parameter(
            torch.empty(
                (self.out_channels, self.in_channels, *self.kernel_size), device=self.device, 
                dtype=self.dtype
                )
            )

        self.weights_rho = nn.Parameter(
            torch.empty(
                (self.out_channels, self.in_channels, *self.kernel_size), device=self.device, 
                dtype=self.dtype
                )
            )
        with torch.no_grad():
            self.weights_mu.normal_(
                *self.posterior_inits['posterior_mu_init']
                )
            self.weights_rho.normal_(
                *self.posterior_inits['posterior_rho_init']
                )

        if self.bias:
            self.bias_mu = nn.Parameter(
                torch.empty(
                    (self.out_channels),
                    device=self.device, 
                    dtype=self.dtype
                    )
                )
            self.bias_rho = nn.Parameter(
                torch.empty(
                    (self.out_channels), 
                    device=self.device, 
                    dtype=self.dtype
                    )
                )
            with torch.no_grad():
                self.bias_mu.normal_(
                    *self.posterior_inits['posterior_mu_init']
                    )
                self.bias_rho.normal_(
                    *self.posterior_inits['posterior_rho_init']
                    )
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)

    def forward(self, X, sample_weights=True):
        """Pad and convolve an input batch using sampled or mean parameters.

        Args:
            X (torch.Tensor): Input of shape ``(B, in_channels, H, W)``.
            sample_weights (bool): Sample posterior weights during evaluation.
                Defaults to True; training always samples regardless of this flag.

        Returns:
            torch.Tensor: Features of shape ``(B, out_channels, H_out, W_out)``.
            Evaluation uses posterior means only when sample_weights is False;
            calling ``eval()`` alone therefore does not disable sampling.
        """
        X = Fn.pad(X, self.padding, mode=self.padding_mode, value=0)
        if self.training or sample_weights:
            weights_eps = torch.randn_like(self.weights_mu)
            self.weights_sigma = Fn.softplus(self.weights_rho)
            weights = self.weights_mu + weights_eps * self.weights_sigma

            if self.bias:
                bias_eps = torch.randn_like(self.bias_mu)
                self.bias_sigma = Fn.softplus(self.bias_rho)
                biases = self.bias_mu + bias_eps * self.bias_sigma
            else:
                biases = None
        else:
            weights = self.weights_mu
            biases = self.bias_mu if self.bias else None

        return Fn.conv2d(X, weights, bias=biases, stride=self.stride,
                         padding=0, dilation=self.dilation, groups=self.groups)

    def loss_KL(self):
        """Compute the analytic KL divergence from posterior to Gaussian prior.

        Returns:
            torch.Tensor: Returns the unweighted KL term, independent of the current sampled weights.
        """
        q = Normal(
            self.weights_mu, 
            Fn.softplus(self.weights_rho)
            )
        p = Normal(
            self.priors['prior_mu'], 
            self.priors['prior_sigma']
            )
        
        kl = torch.sum(kl_divergence(q, p))
        if self.bias:
            q_bias = Normal(
                self.bias_mu, 
                Fn.softplus(self.bias_rho)
                )
            kl += torch.sum(kl_divergence(q_bias, p))
        return kl


class BBLinear(ModuleWrapper):
    """A linear layer with independent Gaussian weight and optional bias posteriors.

    Posterior means and unconstrained scales are trainable. Softplus produces
    positive standard deviations, and reparameterization permits gradient
    propagation through sampled weights.
    """
    def __init__(self, in_features, out_features, bias=True, device=None,
                 dtype=torch.float32, priors=None, posterior_inits=None):
        """Allocate and initialize the linear layer's variational parameters.

        Args:
            in_features (int): Size of the last input dimension.
            out_features (int): Size of the last output dimension.
            bias (bool): Whether to learn and sample biases. Defaults to True.
            device (str or torch.device, optional): Initial parameter device.
            dtype (torch.dtype): Parameter dtype. Defaults to torch.float32.
            priors (dict, optional): ``prior_mu`` and positive ``prior_sigma``
                (standard deviation). Defaults to 0 and 0.5, respectively.
            posterior_inits (dict, optional): ``posterior_mu_init`` and
                ``posterior_rho_init`` initialization ``(mean, std)`` pairs.
                Defaults to ``(0, 0.2)`` and ``(-3, 0.1)``.
        """
        super(BBLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.device = device
        self.dtype = dtype
        if priors is None:
            priors = {
                'prior_mu': 0,
                'prior_sigma': 0.5,
            }
        self.priors = priors

        if posterior_inits is None:
            posterior_inits = {
                'posterior_mu_init': (0, 0.2),
                'posterior_rho_init': (-3, 0.1),
            }

        self.posterior_inits = posterior_inits

        self.weights_mu = nn.Parameter(
            torch.empty(
                (out_features, in_features), 
                device=self.device, 
                dtype=self.dtype
                )
            )
        self.weights_rho = nn.Parameter(
            torch.empty(
                (out_features, in_features),
                device=self.device,
                dtype=self.dtype
                )
            )
        with torch.no_grad():
            self.weights_mu.normal_(
                *self.posterior_inits['posterior_mu_init']
                )
            self.weights_rho.normal_(
                *self.posterior_inits['posterior_rho_init']
                )

        if self.bias:
            self.bias_mu = nn.Parameter(
                torch.empty(
                    (out_features),
                    device=self.device,
                    dtype=self.dtype
                )
            )
            self.bias_rho = nn.Parameter(
                torch.empty(
                    (out_features),
                    device=self.device,
                    dtype=self.dtype
                )
            )
            with torch.no_grad():
                self.bias_mu.normal_(
                    *self.posterior_inits['posterior_mu_init']
                    )
                self.bias_rho.normal_(
                    *self.posterior_inits['posterior_rho_init']
                    )
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)

    def forward(self, X, sample_weights=True):
        """Apply a sampled linear transformation to the final input dimension.

        Args:
            X (torch.Tensor): Input with final dimension in_features.
            sample_weights (bool): Whether evaluation samples posterior parameters.
                Defaults to True. Training always samples; deterministic posterior
                mean inference requires both ``eval()`` and sample_weights=False.

        Returns:
            torch.Tensor: Input leading dimensions followed by out_features. One
            sampled parameter realization is shared across the whole input tensor.
        """
        if self.training or sample_weights:
            weights_eps = torch.randn_like(self.weights_mu)
            self.weights_sigma = Fn.softplus(self.weights_rho)
            weights = self.weights_mu + weights_eps * self.weights_sigma

            if self.bias:
                bias_eps = torch.randn_like(self.bias_mu)
                self.bias_sigma = Fn.softplus(self.bias_rho)
                biases = self.bias_mu + bias_eps * self.bias_sigma
            else:
                biases = None
        else:
            weights = self.weights_mu
            biases = self.bias_mu if self.bias else None

        return Fn.linear(X, weights, biases)

    def loss_KL(self):
        """Compute the analytic KL divergence from posterior to Gaussian prior.

        Returns:
            torch.Tensor: Differentiable scalar ``KL(q || p)`` summed over all
            weight elements and, when enabled, all bias elements. This is the
            unweighted KL term, independent of the current sampled weights.
        """
        p = Normal(
            self.priors['prior_mu'], 
            self.priors['prior_sigma']
            )
        q = Normal(
            self.weights_mu,
            Fn.softplus(self.weights_rho)
        )
        kl = torch.sum(kl_divergence(q, p))

        if self.bias:
            q_bias = Normal(
                self.bias_mu,
                Fn.softplus(self.bias_rho)
            )
            kl += torch.sum(kl_divergence(q_bias, p))
        return kl

    

        