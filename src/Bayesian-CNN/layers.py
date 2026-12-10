import torch
import torch.nn as nn 
import torch.nn.functional as Fn

from torch.distributions import Normal, kl_divergence

class ModuleWrapper(nn.Module):
    """ This introduces a default forward prop step that is 
        appropriate for a Bayesian NN model.
    """
    def __init__(self):
        super(ModuleWrapper, self).__init__()

    def forward(self, X):
        for m in self.children():
            X = m(X)

        kl = 0
        for m in self.modules():
            if hasattr(m, 'loss_KL'):
                kl += m.loss_KL()

        return X, kl


class BBConv2d(ModuleWrapper):
    def __init__(self, in_channels, out_channels, kernel_size, 
                 stride=1, padding=0, dilation=1, 
                 bias=True, padding_mode='constant', device=None, 
                 dtype=torch.float32, priors=None, posterior_inits=None):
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
    def __init__(self, in_features, out_features, bias=True, device=None,
                 dtype=torch.float32, priors=None, posterior_inits=None):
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

    

        