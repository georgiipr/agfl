"""AGFL and its selectable graph/covariance variants, in one file.

Each head constructs A from its input features and computes
sum_k alpha[k] A**k X W[k], followed by the shared output projection.
The static, signed, zero-initialized coefficients, separate order projections,
temperature scaling and threshold-tie selection match the archived recipe.
Training self-edges are retained. Diagnostics never alter normalization.
Optional learned similarities and landmark routing change A. Optional
log-Euclidean covariance gates make W electrode- and input-dependent.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


DEFAULTS = {
    'heads': 2, 'K': 2, 'top_k': 'scheduled',
    'top_k_schedule': {'smax': .2, 'smin': .8, 'alpha': 3.0},
    'temperature_init': 1.0,
    'graph_mode': 'direct', 'landmarks': 8, 'riemann_scope': 'none',
    'covariance_shrinkage': .1, 'covariance_epsilon': 1e-4,
}


class MatrixLogSPD(torch.autograd.Function):
    """Symmetric matrix log with a divided-difference derivative at repeated eigenvalues.

    Covariance regularization supplies positive definiteness. This backward
    avoids eigenvector-gradient division by zero for repeated eigenvalues.
    """
    @staticmethod
    def forward(ctx, matrix):
        eigenvalues, vectors = torch.linalg.eigh((matrix + matrix.transpose(-1, -2)) * .5)
        if not torch.isfinite(eigenvalues).all() or (eigenvalues <= 0).any():
            raise ValueError('Riemannian covariance is not finite positive definite')
        ctx.save_for_backward(eigenvalues, vectors)
        return (vectors * eigenvalues.log().unsqueeze(-2)) @ vectors.transpose(-1, -2)

    @staticmethod
    def backward(ctx, gradient):
        eigenvalues, vectors = ctx.saved_tensors
        left, right = eigenvalues.unsqueeze(-1), eigenvalues.unsqueeze(-2)
        delta = left - right
        close = delta.abs() <= 1e-5 * (left + right)
        denominator = torch.where(close, torch.ones_like(delta), delta)
        divided = (left.log() - right.log()) / denominator
        divided = torch.where(close, 2. / (left + right), divided)
        symmetric = (gradient + gradient.transpose(-1, -2)) * .5
        rotated = vectors.transpose(-1, -2) @ symmetric @ vectors
        return vectors @ (divided * rotated) @ vectors.transpose(-1, -2)


class CovarianceConditioner(nn.Module):
    """Per-electrode feature covariance over one complete trial, in log-Euclidean coordinates."""
    def __init__(self, dim, shrinkage, epsilon):
        super().__init__()
        self.shrinkage, self.epsilon = shrinkage, epsilon
        rows, cols = torch.triu_indices(dim, dim)
        self.register_buffer('rows', rows)
        self.register_buffer('cols', cols)
        self.register_buffer('vector_scale', torch.where(rows == cols, 1., math.sqrt(2.)))
        self.mapper = nn.Linear(len(rows), dim)
        nn.init.normal_(self.mapper.weight, std=.001)
        nn.init.zeros_(self.mapper.bias)

    def forward(self, sequence):
        # [time,electrode,feature] -> [electrode,feature,feature].
        if sequence.shape[0] < 2:
            raise ValueError('Temporal covariance needs at least two samples in a trial')
        values = sequence.double()
        centered = values - values.mean(0, keepdim=True)
        covariance = torch.einsum('tnd,tne->nde', centered, centered) / (len(values) - 1)
        dim = values.shape[-1]
        identity = torch.eye(dim, dtype=values.dtype, device=values.device)
        scale = covariance.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(self.epsilon)
        covariance = ((1. - self.shrinkage) * covariance
                      + (self.shrinkage + self.epsilon) * scale[:, None, None] * identity)
        logarithm = MatrixLogSPD.apply(covariance)
        descriptor = logarithm[:, self.rows, self.cols] * self.vector_scale
        gate = .1 * torch.tanh(self.mapper(descriptor.to(sequence.dtype)))
        return 1. + gate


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
    if options['graph_mode'] not in ('direct', 'projected', 'landmark'):
        raise ValueError('graph_mode must be direct, projected or landmark')
    if options['riemann_scope'] not in ('none', 'zero', 'all'):
        raise ValueError('riemann_scope must be none, zero or all')
    if type(options['landmarks']) is not int or options['landmarks'] < 1:
        raise ValueError('landmarks must be a positive integer')
    for name in ('covariance_shrinkage', 'covariance_epsilon'):
        value = options[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f'{name} must be finite and in (0,1)')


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
        self.conditioners = nn.ModuleDict()

    def configure_covariance(self, options):
        dim = self.W[0].in_features
        scope = options['riemann_scope']
        self.conditioners = nn.ModuleDict({str(k): CovarianceConditioner(
            dim, options['covariance_shrinkage'], options['covariance_epsilon'])
            for k in range(len(self.W)) if scope == 'all' or (scope == 'zero' and k == 0)})

    def forward(self, graph, values, remove_order=None, capture=False):
        current, output, terms = values, None, []
        self.last_gates = []
        for order, transform in enumerate(self.W):
            if order:
                current = graph @ current
            transformed = transform(current)
            gate = None
            if str(order) in self.conditioners:
                # W_k diag(g_k(log Cov_t(A^k X))) remains electrode-specific.
                gate = self.conditioners[str(order)](current)
                transformed = transformed * gate.unsqueeze(0)
            if capture and self.conditioners:
                self.last_gates.append(torch.ones_like(current[0]) if gate is None else gate.detach())
            term = self.alpha_logits[order] * transformed
            if capture:
                terms.append(term)
            if order != remove_order:
                output = term if output is None else output + term
        if output is None:
            output = torch.zeros_like(values)
        return output, terms


class AGFL(nn.Module):
    """Graph propagation with optional covariance conditioning and diagnostic capture."""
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
        self.requires_sequence = self.options['riemann_scope'] != 'none'
        if self.options['graph_mode'] != 'direct':
            self.queries = nn.ModuleList([nn.Linear(dim, self.dim_h) for _ in range(heads)])
            self.keys = nn.ModuleList([nn.Linear(dim, self.dim_h) for _ in range(heads)])
        if self.options['graph_mode'] == 'landmark':
            self.landmark_mix = nn.Parameter(torch.zeros(heads))
        # Add new parameters only after constructing the original graph/filter
        # parameters. All variants retain the same initial W and output projection.
        for graph_filter in self.filters:
            graph_filter.configure_covariance(self.options)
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

    def make_graph(self, x, values, head, count):
        temperature = self.builders[head].temperature.clamp(.1, 5.)
        if self.options['graph_mode'] == 'direct':
            scores = self.builders[head](values)
        else:
            query, key = self.queries[head](x), self.keys[head](x)
            scale = math.sqrt(self.dim_h) * temperature
            scores = (query @ key.transpose(-1, -2)) / scale
            if self.options['graph_mode'] == 'landmark':
                groups = min(x.shape[-2], self.options['landmarks'])
                query_land = torch.stack([part.mean(-2) for part in torch.tensor_split(query, groups, dim=-2)], -2)
                key_land = torch.stack([part.mean(-2) for part in torch.tensor_split(key, groups, dim=-2)], -2)
                receive = ((query @ key_land.transpose(-1, -2)) / scale).softmax(-1)
                send = ((query_land @ key.transpose(-1, -2)) / scale).softmax(-1)
                mix = self.landmark_mix[head].sigmoid()
                graph = (1. - mix) * scores.softmax(-1) + mix * (receive @ send)
                graph = graph.masked_fill(~topk_mask(graph, count), 0.)
                return graph / graph.sum(-1, keepdim=True)
        return scores.masked_fill(~topk_mask(scores, count), float('-inf')).softmax(-1)

    def forward(self, x, layer_idx=None, L=None, *, sequence=False):
        if self.requires_sequence and not sequence:
            raise ValueError('Covariance AGFL requires a complete trial temporal sequence')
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
            graph = self.make_graph(x, values[:, head], head, count)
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
                if self.requires_sequence:
                    gates = torch.stack([torch.stack(item.last_gates) for item in self.filters])
                    # [order,electrode], repeated over time for the common per-trial accumulator.
                    gate_mean = gates.mean((0, 3))
                    self.last_diagnostics['covariance_gate_mean'] = gate_mean.unsqueeze(0).expand(batch, -1, -1)
                    gate_rms = (gates - 1.).square().mean((0, 3)).sqrt()
                    self.last_diagnostics['covariance_gate_deviation_rms'] = gate_rms.unsqueeze(0).expand(batch, -1, -1)
                self.last_adj = adjacency.transpose(0, 1)
        return result
