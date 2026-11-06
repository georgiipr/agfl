"""FAVOR+ positive orthogonal random features (Choromanski et al., 2021)."""
import math

import torch

from .mha import ProjectedMixer


DEFAULTS = {'heads': 2, 'random_features': 64}


def orthogonal_features(rows, dim):
    blocks = []
    for _ in range(math.ceil(rows / dim)):
        q, r = torch.linalg.qr(torch.randn(dim, dim))
        blocks.append((q * torch.diag(r).sign().unsqueeze(0)).T)
    matrix = torch.cat(blocks)[:rows]
    radii = torch.linalg.vector_norm(torch.randn(rows, dim), dim=-1)
    return matrix * radii[:, None]


class Performer(ProjectedMixer):
    routing_kind = 'row_normalized_positive_feature_operator'

    def __init__(self, dim, heads=2, tokens=None, random_features=64):
        super().__init__(dim, heads, tokens)
        if type(random_features) is not int or random_features < 1:
            raise ValueError('random_features must be a positive integer')
        self.register_buffer('features', torch.stack([
            orthogonal_features(random_features, self.head_dim) for _ in range(heads)]))

    def feature_map(self, values, query):
        values = values * self.head_dim ** -.25
        logarithm = torch.einsum('bhnd,hmd->bhnm', values, self.features.to(dtype=values.dtype))
        logarithm = logarithm - values.square().sum(-1, keepdim=True) / 2
        axes = -1 if query else (-2, -1)
        maximum = logarithm.amax(dim=axes, keepdim=True).detach()
        return (logarithm - maximum).exp() / self.features.shape[1] ** .5

    def forward(self, x):
        q, k, v = self.project(x)
        original_dtype = v.dtype
        compute_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k, v = q.to(compute_dtype), k.to(compute_dtype), v.to(compute_dtype)
            q, k = self.feature_map(q, True), self.feature_map(k, False)
            context = k.transpose(-1, -2) @ v
            denominator = (q * k.sum(-2, keepdim=True)).sum(-1, keepdim=True).clamp_min(1e-12)
            result = (q @ context) / denominator
            if self.diagnostics_enabled:
                self.record_routing((q @ k.transpose(-1, -2)) / denominator)
        return self.combine(result.to(original_dtype))
