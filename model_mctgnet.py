"""MCTGNet with one selectable spatial interaction layer.

Architecture reference: Zhan et al., Bioengineering 12(7):775 (2025),
https://doi.org/10.3390/bioengineering12070775 . Source inspected at
huangt126/MCTGNet commit a697424c6802247ea7fc48648c3bb1261a0fb5df.

The three temporal branches, depthwise electrode convolutions, local/global
temporal encoder, extra CNN residual and grouped rational classifier follow
the executable upstream architecture. A spatial residual adapter is added
between temporal feature extraction and electrode collapse. All arms retain
the same native temporal processing. This is a new trained spatial adaptation,
using fresh initialization and validation-only checkpoint selection.

Grouped rational activations follow the bundled CUDA/Triton formula using
ordinary PyTorch/autograd, avoiding timm, einops, ikan and Triton dependencies.
See the public attribution notice for the bundled MIT components.
"""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from attentions import build_attention


UPSTREAM_REVISION = 'a697424c6802247ea7fc48648c3bb1261a0fb5df'
MODEL_DEFAULTS = {
    'f1': 8, 'depth_multiplier': 2, 'kernel_sizes': [32, 64, 96],
    'pool_sizes': [8, 8], 'dropout': .5,
    'temporal_heads': 4, 'temporal_depth': 1, 'temporal_dropout': .5,
    'num_groups': 8, 'ff_ratio': 2,
    'spatial_scale': .05, 'attention_chunk_size': 256,
}
DATASET_GEOMETRY = {'bci_iv2a': (22, 4), 'openbmi': (62, 2)}
_GELU_NUMERATOR = [-.00153969, .51692871, .44075827, .0972553, -.00884418, -.00378675]
_GELU_DENOMINATOR = [-.14171056, -.06481231, -.0444695, .01283776]


def resolved_model_options(options=None):
    result = deepcopy(MODEL_DEFAULTS)
    supplied = {} if options is None else dict(options)
    unknown = set(supplied) - set(result)
    if unknown:
        raise ValueError(f'Unsupported MCTGNet options: {sorted(unknown)}')
    result.update(supplied)
    for name in ('f1', 'depth_multiplier', 'temporal_heads', 'temporal_depth',
                 'num_groups', 'ff_ratio', 'attention_chunk_size'):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name, length in (('kernel_sizes', None), ('pool_sizes', 2)):
        value = result[name]
        if not isinstance(value, (tuple, list)) or not value or (length and len(value) != length):
            raise ValueError(f'Invalid {name}')
        if any(type(v) is not int or v < 1 for v in value):
            raise ValueError(f'{name} must contain positive integers')
        result[name] = list(value)
    for name in ('dropout', 'temporal_dropout'):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
            raise ValueError(f'{name} must lie in [0,1)')
    value = result['spatial_scale']
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError('spatial_scale must lie in (0,1]')
    width = result['f1'] * result['depth_multiplier']
    if width % result['temporal_heads'] or width % result['num_groups']:
        raise ValueError('Temporal feature width must divide evenly into heads and rational groups')
    return result


def _validate_metadata(metadata, options):
    for name in ('channels', 'samples', 'num_classes'):
        if type(metadata.get(name)) is not int or metadata[name] < 1:
            raise ValueError(f'Model metadata {name} must be a positive integer')
    if metadata['num_classes'] < 2:
        raise ValueError('Classification requires at least two classes')
    dataset = metadata.get('dataset')
    if dataset is not None:
        if dataset not in DATASET_GEOMETRY:
            raise ValueError(f'Unsupported MCTGNet dataset: {dataset}')
        channels, classes = DATASET_GEOMETRY[dataset]
        if (metadata['channels'], metadata['num_classes']) != (channels, classes):
            raise ValueError(f'{dataset} requires {channels} EEG electrodes and {classes} MI classes')
    if not math.isclose(float(metadata['sampling_rate']), 250.):
        raise ValueError('This MCTGNet recipe requires 250 Hz inputs')
    if len(metadata['channel_names']) != metadata['channels']:
        raise ValueError('Electrode-name count differs from the input geometry')
    if len(set(metadata['channel_names'])) != metadata['channels']:
        raise ValueError('Electrode names must be unique')
    bins = metadata['samples'] // options['pool_sizes'][0] // options['pool_sizes'][1]
    if bins < 2:
        raise ValueError('Input must retain at least two temporal bins after pooling (128 samples with default pools)')
    return bins


def _cuda_absolute(values):
    """Match the released CUDA kernel's sign(0)=+1 backward convention."""
    return torch.where(values < 0, -values, values)


class GroupRational(nn.Module):
    """Shared degree-5 numerator and group-specific degree-4 denominator.

    P(x)/(1 + sum_j |b_group,j| |x|**(j+1)). Numerator coefficients
    are shared across groups, exactly as in the inspected KAT_Group module.
    The shipped CPU helper uses signed powers in Q; this implementation follows
    the actual upstream GPU/Triton expression consistently on both devices.
    """
    def __init__(self, features, groups):
        super().__init__()
        if features % groups:
            raise ValueError('Rational input features must be divisible by groups')
        self.features, self.groups = features, groups
        self.weight_numerator = nn.Parameter(torch.tensor(_GELU_NUMERATOR).reshape(1, 6))
        self.weight_denominator = nn.Parameter(torch.tensor(_GELU_DENOMINATOR).repeat(groups, 1))

    def forward(self, values):
        if values.shape[-1] != self.features:
            raise ValueError('Rational activation received an unexpected feature width')
        original_dtype = values.dtype
        compute_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=values.device.type, enabled=False):
            grouped = values.to(compute_dtype).reshape(*values.shape[:-1], self.groups, self.features // self.groups)
            a = self.weight_numerator.to(compute_dtype)[0]
            b = _cuda_absolute(self.weight_denominator.to(compute_dtype))
            numerator = torch.zeros_like(grouped) + a[5]
            for order in range(4, -1, -1):
                numerator = numerator * grouped + a[order]
            absolute = _cuda_absolute(grouped)
            denominator = torch.zeros_like(grouped) + b[:, 3, None]
            for order in range(2, -1, -1):
                denominator = denominator * absolute + b[:, order, None]
            denominator = denominator * absolute + 1.
            result = (numerator / denominator).reshape_as(values)
        return result.to(original_dtype)


class GroupKANLinear(nn.Module):
    def __init__(self, in_features, out_features, groups=8, dropout=0.):
        super().__init__()
        self.act = GroupRational(in_features, groups)
        self.drop = nn.Dropout(dropout)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, values):
        return self.linear(self.drop(self.act(values)))


class SameTemporalConv(nn.Module):
    """Explicit asymmetric padding, matching stride-one padding='same'."""
    def __init__(self, in_features, out_features, kernel):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv2d(in_features, out_features, (1, kernel), bias=False)

    def forward(self, values):
        left = (self.kernel - 1) // 2
        return self.conv(F.pad(values, (left, self.kernel - 1 - left, 0, 0)))


class LocalTemporalKeys(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(width, width, kernel, padding=kernel // 2)
                                    for kernel in (3, 5)])
        self.bn = nn.BatchNorm1d(2 * width)
        self.dropout = nn.Dropout(.5)

    def forward(self, values):
        return self.dropout(self.bn(torch.cat([conv(values) for conv in self.convs], dim=1)))


class LocalGlobalTemporalAttention(nn.Module):
    def __init__(self, width, heads, groups, dropout):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        self.local_keys = LocalTemporalKeys(width)
        self.query = GroupKANLinear(width, width, groups)
        self.key_local = GroupKANLinear(2 * width, width, groups)
        self.key_global = GroupKANLinear(width, width, groups)
        self.value = GroupKANLinear(width, width, groups)
        self.output = GroupKANLinear(width, width, groups)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values):
        batch, samples, width = values.shape
        local = self.local_keys(values.transpose(1, 2)).transpose(1, 2)
        def heads(projection):
            return projection.reshape(batch, samples, self.heads, self.head_dim).transpose(1, 2)
        q, k_local = heads(self.query(values)), heads(self.key_local(local))
        k_global, v = heads(self.key_global(values)), heads(self.value(values))
        local_weights = self.dropout((q @ k_local.transpose(-1, -2) / math.sqrt(self.head_dim)).softmax(-1))
        global_weights = self.dropout((q @ k_global.transpose(-1, -2) / math.sqrt(self.head_dim)).softmax(-1))
        mixed = (local_weights @ v) + (global_weights @ v)
        return self.output(mixed.transpose(1, 2).reshape(batch, samples, width))


class TemporalEncoder(nn.Module):
    def __init__(self, width, heads, groups, ratio, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = LocalGlobalTemporalAttention(width, heads, groups, dropout)
        self.norm2 = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            GroupKANLinear(width, width * ratio, groups), nn.Dropout(dropout),
            GroupKANLinear(width * ratio, width, groups), nn.Dropout(dropout))

    def forward(self, values):
        values = values + self.attention(self.norm1(values))
        return values + self.feedforward(self.norm2(values))


class MCTGNet(nn.Module):
    """Common trainable backbone; the selected layer relates EEG electrodes."""
    token_axis = 'electrode'

    def __init__(self, metadata, model_options, attention_name, attention_options):
        super().__init__()
        self.options = resolved_model_options(model_options)
        bins = _validate_metadata(metadata, self.options)
        self.metadata = dict(metadata)
        self.attention_name = attention_name
        self.channels, self.samples = metadata['channels'], metadata['samples']
        self.num_tokens = self.channels
        f1, multiplier = self.options['f1'], self.options['depth_multiplier']
        width, pool = f1 * multiplier, self.options['pool_sizes']
        self.spatial_width = f1 * len(self.options['kernel_sizes'])
        self.temporal_branches = nn.ModuleList([
            nn.Sequential(SameTemporalConv(1, f1, kernel), nn.BatchNorm2d(f1))
            for kernel in self.options['kernel_sizes']])
        self.spatial_branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(f1, width, (self.channels, 1), groups=f1, bias=False),
                nn.BatchNorm2d(width), nn.ELU(), nn.AvgPool2d((1, pool[0])),
                nn.Dropout(self.options['dropout']), SameTemporalConv(width, width, 16),
                nn.BatchNorm2d(width), nn.ELU(), nn.AvgPool2d((1, pool[1])),
                nn.Dropout(self.options['dropout']))
            for _ in self.temporal_branches])
        self.combine_conv = nn.Conv2d(width * len(self.temporal_branches), width, (1, 1), bias=False)
        self.temporal_encoders = nn.ModuleList([
            TemporalEncoder(width, self.options['temporal_heads'], self.options['num_groups'],
                            self.options['ff_ratio'], self.options['temporal_dropout'])
            for _ in range(self.options['temporal_depth'])])
        self.classifier = GroupKANLinear(bins * width, metadata['num_classes'],
                                         self.options['num_groups'], dropout=.5)
        self.adapter_norm = nn.LayerNorm(self.spatial_width, eps=1e-6)
        self.electrode_position = nn.Parameter(torch.zeros(1, self.channels, self.spatial_width))
        # Construct all common random tensors first. The attention constructor
        # consumes no outer RNG draws, even for random-feature baselines.
        with torch.random.fork_rng(devices=[]):
            selected = build_attention(attention_name, self.spatial_width, self.channels, attention_options)
        self.attention_blocks = nn.ModuleList([selected])
        self.routing_kind = selected.routing_kind
        self.diagnostics_enabled = False
        self._diagnostics = {}
        self.architecture = {
            'name': 'mctgnet_spatial_adapter_v1', 'upstream_revision': UPSTREAM_REVISION,
            'initialization': 'new_training', 'token_axis': 'electrode',
            'spatial_features': self.spatial_width, 'temporal_bins': bins,
            'native_temporal_attention_retained': True,
            'rational_implementation': 'torch_horner_matching_upstream_cuda_formula',
            'routing_kind': selected.routing_kind,
        }

    def set_diagnostics(self, enabled, remove_order=None):
        if (enabled or remove_order is not None) and self.training:
            raise ValueError('Diagnostics and fixed-weight interventions require model.eval()')
        self.diagnostics_enabled, self._diagnostics = bool(enabled), {}
        self.attention_blocks[0].set_diagnostics(enabled, remove_order)

    def consume_diagnostics(self):
        result, self._diagnostics = self._diagnostics, {}
        return result

    def _spatial_update(self, temporal):
        batch, features, channels, samples = temporal.shape
        tokens = temporal.permute(0, 3, 2, 1).reshape(batch * samples, channels, features)
        updated, accumulators = [], [dict() for _ in range(batch)]
        attention = self.attention_blocks[0]
        chunk_size = self.options['attention_chunk_size']
        requires_sequence = getattr(attention, 'requires_sequence', False)
        if requires_sequence:
            # One whole trial per call, preserving temporal covariance and trial boundaries.
            chunk_size = samples
        for start in range(0, tokens.shape[0], chunk_size):
            stop = min(start + chunk_size, tokens.shape[0])
            chunk = self.adapter_norm(tokens[start:stop] + self.electrode_position)
            updated.append(attention(chunk, sequence=True) if requires_sequence else attention(chunk))
            if self.diagnostics_enabled:
                recorded = attention.consume_diagnostics()
                # Chunks may span trial boundaries. Sum each original trial's
                # own time points; never average unweighted chunk means.
                for trial in range(start // samples, (stop - 1) // samples + 1):
                    left, right = max(0, trial * samples - start), min(stop - start, (trial + 1) * samples - start)
                    for key, values in recorded.items():
                        contribution = values[left:right].detach().double().sum(0)
                        previous = accumulators[trial].get(key)
                        accumulators[trial][key] = contribution if previous is None else previous + contribution
        if self.diagnostics_enabled:
            self._diagnostics = {
                key: torch.stack([trial[key] for trial in accumulators]) / samples
                for key in accumulators[0] if key != 'hop_square_sum'}
            if 'hop_square_sum' in accumulators[0]:
                squares = torch.stack([trial['hop_square_sum'] for trial in accumulators])
                rms = (squares / (samples * channels * features)).sqrt()
                total = rms.sum(-1, keepdim=True)
                self._diagnostics['hop_rms_fraction'] = rms / torch.where(total > 0, total, torch.ones_like(total))
                self._diagnostics['hop_rms_fraction_valid'] = total[:, 0] > 0
                self._diagnostics['hop_projected_rms'] = rms
        residual = torch.cat(updated, dim=0).reshape(batch, samples, channels, features).permute(0, 3, 2, 1)
        return temporal + self.options['spatial_scale'] * residual

    def forward(self, signals):
        if signals.ndim != 3 or signals.shape[1:] != (self.channels, self.samples):
            raise ValueError(f'MCTGNet expects [batch,{self.channels},{self.samples}]')
        if signals.shape[0] < 1:
            raise ValueError('MCTGNet requires a nonempty batch')
        self._diagnostics = {}
        temporal = torch.cat([branch(signals.unsqueeze(1)) for branch in self.temporal_branches], dim=1)
        temporal = self._spatial_update(temporal)
        branches = temporal.split(self.options['f1'], dim=1)
        spatial = torch.cat([branch(values) for branch, values in zip(self.spatial_branches, branches)], dim=1)
        cnn = self.combine_conv(spatial).squeeze(2).transpose(1, 2)
        transformed = cnn
        for encoder in self.temporal_encoders:
            transformed = encoder(transformed)
        # The extra CNN residual is present in the inspected released model.
        return self.classifier((cnn + transformed).reshape(signals.shape[0], -1))


def build_model(metadata, model_options, attention_name, attention_options):
    return MCTGNet(metadata, model_options, attention_name, attention_options)
