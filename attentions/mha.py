"""MHA and the shared learned Q/K/V projection interface for baselines."""
import torch
from torch import nn


DEFAULTS = {'heads': 2}


class ProjectedMixer(nn.Module):
    token_axis = 'electrode'
    routing_kind = 'effective_value_operator'

    def __init__(self, dim, heads, tokens=None):
        super().__init__()
        if type(dim) is not int or type(heads) is not int or min(dim, heads) < 1 or dim % heads:
            raise ValueError('Feature width must be positive and divisible by heads')
        self.dim, self.heads, self.head_dim, self.num_tokens = dim, heads, dim // heads, tokens
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.diagnostics_enabled, self.last_diagnostics = False, {}

    def project(self, x):
        batch, tokens, width = x.shape
        if width != self.dim or (self.num_tokens is not None and tokens != self.num_tokens):
            raise ValueError('Attention input dimensions differ from configured geometry')
        return self.qkv(x).reshape(batch, tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)

    def combine(self, x):
        batch, _, tokens, _ = x.shape
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, self.dim))

    def set_diagnostics(self, enabled, remove_order=None):
        if remove_order is not None:
            raise ValueError('Propagation-order intervention is only defined for AGFL')
        self.diagnostics_enabled, self.last_diagnostics = bool(enabled), {}

    def consume_diagnostics(self):
        result, self.last_diagnostics = self.last_diagnostics, {}
        return result

    def record_routing(self, weights):
        if self.diagnostics_enabled:
            self.last_diagnostics = {'routing': weights.detach().mean(1)}


class MultiHeadAttention(ProjectedMixer):
    routing_kind = 'row_stochastic_attention_weights'

    def __init__(self, dim, heads=2, tokens=None):
        super().__init__(dim, heads, tokens)

    def forward(self, x):
        q, k, v = self.project(x)
        weights = (q @ k.transpose(-1, -2) / self.head_dim ** .5).softmax(-1)
        self.record_routing(weights)
        return self.combine(weights @ v)
