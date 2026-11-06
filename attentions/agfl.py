"""The retained AGFL polynomial, in one file.

Each head constructs A from its input features and computes
sum_k alpha[k] A**k X W[k], followed by the shared output projection.
The static, signed, zero-initialized coefficients, separate order projections,
temperature scaling and threshold-tie selection match the archived recipe.
Training self-edges are retained. Diagnostics never alter normalization.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


DEFAULTS = {
    'heads': 2, 'K': 2, 'top_k': 'scheduled',
    'top_k_schedule': {'smax': .2, 'smin': .8, 'alpha': 3.0},
    'temperature_init': 1.0,
}


def retained_count(top_k, tokens, layer_idx=0, depth=1, schedule=None):
    """Historical schedule: one layer keeps floor(.8 * tokens) entries."""
    if top_k is None:
        return tokens
    if top_k == 'scheduled':
        schedule = DEFAULTS['top_k_schedule'] if schedule is None else schedule
        sparsity = schedule['smin'] + (schedule['smax'] - schedule['smin']) * math.exp(
            -schedule['alpha'] * layer_idx / depth)
        return max(1, int((1 - sparsity) * tokens))
    if type(top_k) is int and top_k > 0:
        return min(top_k, tokens)
    if type(top_k) is float and 0 < top_k <= 1 and math.isfinite(top_k):
        return max(1, int(top_k * tokens))
    raise ValueError('top_k must be scheduled, null, a positive integer or a ratio in (0,1]')


def topk_mask(scores, count):
    if count >= scores.shape[-1]:
        return torch.ones_like(scores, dtype=torch.bool)
    threshold = torch.topk(scores, count, dim=-1).values[..., -1:]
    return scores >= threshold


def _validate(dim, heads, options):
    if type(dim) is not int or type(heads) is not int or min(dim, heads) < 1 or dim % heads:
        raise ValueError('AGFL feature width must be positive and divisible by heads')
    if type(options['K']) is not int or options['K'] < 0:
        raise ValueError('K must be a nonnegative integer')
    if not isinstance(options['temperature_init'], (float, int)) or isinstance(options['temperature_init'], bool):
        raise ValueError('temperature_init must be a finite number in [.1,5]')
    if not math.isfinite(options['temperature_init']) or not .1 <= options['temperature_init'] <= 5:
        raise ValueError('temperature_init must be a finite number in [.1,5]')
    schedule = options['top_k_schedule']
    if not isinstance(schedule, dict) or set(schedule) != {'smax', 'smin', 'alpha'}:
        raise ValueError('top_k_schedule requires smax, smin and alpha')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in schedule.values()):
        raise ValueError('top_k_schedule values must be finite numbers')
    if not 0 <= schedule['smax'] <= 1 or not 0 <= schedule['smin'] <= 1 or schedule['alpha'] < 0:
        raise ValueError('Invalid top_k_schedule')
    retained_count(options['top_k'], 10, schedule=schedule)


class GraphConstructor(nn.Module):
    def __init__(self, dim, temperature_init=1.):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(float(temperature_init)))
        self.dim = dim

    def forward(self, values):
        return (values @ values.transpose(-1, -2)) / (
            math.sqrt(self.dim) * self.temperature.clamp(.1, 5.))


class GraphFilter(nn.Module):
    def __init__(self, dim, degree):
        super().__init__()
        self.alpha_logits = nn.Parameter(torch.zeros(degree + 1))
        self.W = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(degree + 1)])

    def forward(self, graph, values, remove_order=None, capture=False):
        current, output, terms = values, None, []
        for order, transform in enumerate(self.W):
            if order:
                current = graph @ current
            term = self.alpha_logits[order] * transform(current)
            if capture:
                terms.append(term)
            if order != remove_order:
                output = term if output is None else output + term
        if output is None:
            output = torch.zeros_like(values)
        return output, terms


class AGFL(nn.Module):
    """Static polynomial AGFL with optional inference-only diagnostic capture."""
    token_axis = 'electrode'
    routing_kind = 'row_stochastic_direct_graph'

    def __init__(self, dim, heads=2, tokens=None, **options):
        super().__init__()
        unknown = set(options) - (set(DEFAULTS) - {'heads'})
        if unknown:
            raise ValueError(f'Unsupported AGFL options: {sorted(unknown)}')
        self.options = {**DEFAULTS, **options, 'heads': heads}
        self.options['top_k_schedule'] = dict(self.options['top_k_schedule'])
        _validate(dim, heads, self.options)
        self.dim, self.heads, self.dim_h = dim, heads, dim // heads
        self.num_tokens = tokens
        self.layer_idx, self.depth = 0, 1
        # Preserve the reference parameter names and initialization ordering.
        self.builders = nn.ModuleList([
            GraphConstructor(self.dim_h, self.options['temperature_init']) for _ in range(heads)])
        self.filters = nn.ModuleList([GraphFilter(self.dim_h, self.options['K']) for _ in range(heads)])
        self.proj = nn.Linear(dim, dim)
        self.diagnostics_enabled, self.remove_order = False, None
        self.last_diagnostics = {}
        self.last_adj = None

    def set_diagnostics(self, enabled, remove_order=None):
        if remove_order is not None and (type(remove_order) is not int or not 0 <= remove_order <= self.options['K']):
            raise ValueError('Removed order must be present in the fitted polynomial')
        self.diagnostics_enabled = bool(enabled)
        self.remove_order = remove_order
        self.last_diagnostics, self.last_adj = {}, None

    def consume_diagnostics(self):
        result, self.last_diagnostics = self.last_diagnostics, {}
        self.last_adj = None
        return result

    def forward(self, x, layer_idx=None, L=None):
        batch, tokens, width = x.shape
        if width != self.dim or (self.num_tokens is not None and tokens != self.num_tokens):
            raise ValueError('AGFL input dimensions differ from its configured geometry')
        layer_idx = self.layer_idx if layer_idx is None else layer_idx
        depth = self.depth if L is None else L
        if not 0 <= layer_idx < depth:
            raise ValueError('Require 0 <= layer_idx < depth')
        values = x.reshape(batch, tokens, self.heads, self.dim_h).transpose(1, 2)
        count = retained_count(self.options['top_k'], tokens, layer_idx, depth,
                               self.options['top_k_schedule'])
        outputs, graphs, head_terms = [], [], []
        for head in range(self.heads):
            scores = self.builders[head](values[:, head])
            graph = scores.masked_fill(~topk_mask(scores, count), float('-inf')).softmax(-1)
            output, terms = self.filters[head](graph, values[:, head], self.remove_order,
                                                self.diagnostics_enabled)
            outputs.append(output)
            if self.diagnostics_enabled:
                graphs.append(graph.detach())
                head_terms.append(terms)
        result = self.proj(torch.cat(outputs, dim=-1))
        if self.diagnostics_enabled:
            with torch.no_grad():
                adjacency = torch.stack(graphs, dim=1)  # [chunk,head,destination,source]
                two_hop = adjacency @ adjacency
                off_diagonal = ~torch.eye(tokens, dtype=torch.bool, device=x.device)
                new_paths = two_hop * (adjacency == 0) * off_diagonal
                projected_squares = []
                for order in range(self.options['K'] + 1):
                    concatenated = torch.cat([terms[order].detach() for terms in head_terms], dim=-1)
                    branch = F.linear(concatenated, self.proj.weight.detach(), bias=None)
                    projected_squares.append(branch.double().square().sum((-2, -1)))
                self.last_diagnostics = {
                    'routing': adjacency.mean(1),
                    'two_hop_routing': two_hop.mean(1),
                    'new_path_routing': new_paths.mean(1),
                    'new_path_mass': new_paths.sum((-2, -1)).mean(1),
                    'two_hop_mass': (two_hop * off_diagonal).sum((-2, -1)).mean(1),
                    'hop_square_sum': torch.stack(projected_squares, dim=-1),
                }
                self.last_adj = adjacency.transpose(0, 1)
        return result
