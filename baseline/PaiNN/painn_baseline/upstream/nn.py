"""Minimal SchNetPack neural-network primitives used by PaiNN.

Upstream repository: https://github.com/atomistic-machine-learning/schnetpack.git
Pinned commit: 068cea8e561b72b9d97cfa39289cd9dcb8bcb1df
Original files: src/schnetpack/nn/{base,radial,cutoff,scatter,utils}.py
License: MIT, preserved at third_party/LICENSES/schnetpack-LICENSE
Local changes: imports are isolated in one module; only PaiNN-required symbols
are retained. The equations and parameter initialization are unchanged.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.init import xavier_uniform_, zeros_


class Dense(nn.Linear):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        activation=None,
        weight_init=xavier_uniform_,
        bias_init=zeros_,
    ):
        self.weight_init = weight_init
        self.bias_init = bias_init
        super(Dense, self).__init__(in_features, out_features, bias)
        self.activation = activation if activation is not None else nn.Identity()

    def reset_parameters(self):
        self.weight_init(self.weight)
        if self.bias is not None:
            self.bias_init(self.bias)

    def forward(self, inputs):
        return self.activation(F.linear(inputs, self.weight, self.bias))


def gaussian_rbf(inputs, offsets, widths):
    coeff = -0.5 / torch.pow(widths, 2)
    diff = inputs[..., None] - offsets
    return torch.exp(coeff * torch.pow(diff, 2))


class GaussianRBF(nn.Module):
    def __init__(self, n_rbf, cutoff, start=0.0, trainable=False):
        super(GaussianRBF, self).__init__()
        if int(n_rbf) < 2:
            raise ValueError("GaussianRBF requires n_rbf >= 2")
        self.n_rbf = int(n_rbf)
        offset = torch.linspace(float(start), float(cutoff), self.n_rbf)
        widths = torch.FloatTensor(torch.abs(offset[1] - offset[0]) * torch.ones_like(offset))
        if trainable:
            self.widths = nn.Parameter(widths)
            self.offsets = nn.Parameter(offset)
        else:
            self.register_buffer("widths", widths)
            self.register_buffer("offsets", offset)

    def forward(self, inputs):
        return gaussian_rbf(inputs, self.offsets, self.widths)


def cosine_cutoff(inputs, cutoff):
    values = 0.5 * (torch.cos(inputs * math.pi / cutoff) + 1.0)
    values *= (inputs < cutoff).float()
    return values


class CosineCutoff(nn.Module):
    def __init__(self, cutoff):
        super(CosineCutoff, self).__init__()
        self.register_buffer("cutoff", torch.FloatTensor([float(cutoff)]))

    def forward(self, inputs):
        return cosine_cutoff(inputs, self.cutoff)


def scatter_add(values, idx_i, dim_size, dim=0):
    shape = list(values.shape)
    shape[dim] = int(dim_size)
    output = torch.zeros(shape, dtype=values.dtype, device=values.device)
    return output.index_add(dim, idx_i, values)


def replicate_module(module_factory, n, share_params):
    if share_params:
        return nn.ModuleList([module_factory()] * int(n))
    return nn.ModuleList([module_factory() for _ in range(int(n))])

