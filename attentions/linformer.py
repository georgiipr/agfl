"""Learned token-axis projections E/F (Wang et al., 2020)."""
import torch
from torch import nn

from .mha import ProjectedMixer


DEFAULTS = {'heads': 2, 'projection_rank': 8}


class Linformer(ProjectedMixer):
    # F is signed: this is not a row-stochastic electrode-attention graph.
    routing_kind = 'signed_projected_value_operator'

    def __init__(self, dim, heads=2, tokens=None, projection_rank=8):
        if type(tokens) is not int or tokens < 1:
            raise ValueError('Linformer requires a positive fixed token count')
        if type(projection_rank) is not int or projection_rank < 1:
            raise ValueError('projection_rank must be a positive integer')
        super().__init__(dim, heads, tokens)
        rank = min(projection_rank, tokens)
        self.E = nn.Parameter(torch.empty(heads, rank, tokens))
        self.F = nn.Parameter(torch.empty(heads, rank, tokens))
        nn.init.normal_(self.E, std=tokens ** -.5)
        nn.init.normal_(self.F, std=tokens ** -.5)

    def forward(self, x):
        q, k, v = self.project(x)
        keys = torch.einsum('hrn,bhnd->bhrd', self.E, k)
        values = torch.einsum('hrn,bhnd->bhrd', self.F, v)
        weights = (q @ keys.transpose(-1, -2) / self.head_dim ** .5).softmax(-1)
        if self.diagnostics_enabled:
            self.record_routing(torch.einsum('bhnr,hrm->bhnm', weights, self.F))
        return self.combine(weights @ values)
