"""Frozen ATCNet convolutions/TCNs plus a trainable spatial attention adapter.

Architecture follows Altaheri/EEG-ATCNet, revision
65162fb359ea46a2f62c885a9987247ab491ee7a (Apache-2.0). The original five
temporal MHA branches are deliberately absent. Their removal changes the model:
this adapter is not claimed to reproduce the published classifier's accuracy.
The trainable, selected AGFL/MHA instead relates the 22 electrodes before the
pretrained depthwise convolution collapses them.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .._shared.layers import ElectrodeIdentity, check_input
from .weights import load_pretrained, validate_identity


class _SameTemporalConv2d(nn.Conv2d):
    """Explicit TensorFlow SAME padding, including even temporal kernels."""

    def __init__(self, in_channels, out_channels, kernel):
        super().__init__(in_channels, out_channels, (1, kernel), bias=False)
        self.left, self.right = (kernel - 1) // 2, kernel // 2

    def forward(self, x):
        return super().forward(F.pad(x, (self.left, self.right, 0, 0)))


class _CausalConv1d(nn.Conv1d):
    def __init__(self, dilation):
        super().__init__(32, 32, 4, dilation=dilation)
        self.left = 3 * dilation

    def forward(self, x):
        return super().forward(F.pad(x, (self.left, 0)))


class _TCNResidual(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.conv1 = _CausalConv1d(dilation)
        self.bn1 = nn.BatchNorm1d(32, eps=1e-3, momentum=.01)
        self.conv2 = _CausalConv1d(dilation)
        self.bn2 = nn.BatchNorm1d(32, eps=1e-3, momentum=.01)
        self.dropout = nn.Dropout(.3)

    def forward(self, x):
        signal = self.dropout(F.elu(self.bn1(self.conv1(x))))
        signal = self.dropout(F.elu(self.bn2(self.conv2(signal))))
        return F.elu(x + signal)


class _Window(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(_TCNResidual(1), _TCNResidual(2))
        self.classifier = nn.Linear(32, 4)

    def forward(self, x):
        return self.classifier(self.features(x))

    def features(self, x):
        return self.blocks(x)[:, :, -1]


class EEGModel(nn.Module):
    """Frozen subject-specific backbone; spatial adapter and optional heads learn."""

    model_variant = 'eeg'
    token_axis = 'electrode'
    num_tokens = 22

    def __init__(self, options, metadata, attention):
        super().__init__()
        if options['attention_axis'] != 'electrode':
            raise ValueError('ATCNet EEG attention must operate across electrodes')
        if (metadata.get('modality') != 'eeg' or int(metadata['channels']) != 22
                or int(metadata['samples']) != 1125 or int(metadata['num_classes']) != 4):
            raise ValueError('Pretrained ATCNet requires EEG [B,22,1125] and four classes')
        if not math.isclose(float(metadata.get('sampling_rate', 250)), 250):
            raise ValueError('Pretrained ATCNet requires 250 Hz EEG')
        for key in ('train_classifier',):
            if type(options[key]) is not bool:
                raise ValueError(f'model_options.{key} must be a boolean')
        if (type(options['attention_chunk_size']) is not int
                or options['attention_chunk_size'] < 1):
            raise ValueError('attention_chunk_size must be a positive integer')
        scale = options['attention_scale']
        if isinstance(scale, bool) or not isinstance(scale, (float, int)) or not 0 < scale <= 1:
            raise ValueError('attention_scale must be in (0,1]')
        dropout = options['attention_dropout']
        if isinstance(dropout, bool) or not isinstance(dropout, (float, int)) or not 0 <= dropout < 1:
            raise ValueError('attention_dropout must be in [0,1)')
        validate_identity(options)
        subject_id = metadata.get('subject_id')
        if subject_id is not None and subject_id != f"A{options['pretrained_subject']:02d}":
            raise ValueError('ATCNet checkpoint subject differs from the EEG recording subject')
        self.metadata, self.options = dict(metadata), dict(options)
        self.attention_scale = float(scale)
        self.attention_chunk_size = options['attention_chunk_size']
        self.train_classifier = options['train_classifier']

        self.temporal_conv = _SameTemporalConv2d(1, 16, 64)
        self.temporal_bn = nn.BatchNorm2d(16, eps=1e-3, momentum=.01)
        self.spatial_conv = nn.Conv2d(16, 32, (22, 1), groups=16, bias=False)
        self.spatial_bn = nn.BatchNorm2d(32, eps=1e-3, momentum=.01)
        self.temporal_conv2 = _SameTemporalConv2d(32, 32, 16)
        self.temporal_bn2 = nn.BatchNorm2d(32, eps=1e-3, momentum=.01)
        self.backbone_dropout = nn.Dropout(.3)
        self.windows = nn.ModuleList([_Window() for _ in range(5)])
        self.pretrained_parameter_names = tuple(name for name, _ in self.named_parameters())
        # On checkpoint replay, all reused tensors are restored by load_state_dict.
        # Diagnostics must not depend on a second copy of the initial NPZ asset.
        self.pretrained_provenance = (
            {'restore_from_saved_checkpoint': True}
            if getattr(attention, 'historical', False)
            else load_pretrained(self, options)
        )
        self.requires_grad_(False)
        if self.train_classifier:
            for window in self.windows:
                window.classifier.requires_grad_(True)

        self.adapter_norm = nn.LayerNorm(16, eps=1e-6)
        self.electrode_position = ElectrodeIdentity(16, 22)
        self.attn_blocks = nn.ModuleList([
            attention(16, 22, layer_idx=0, depth=1, token_axis='electrode'),
        ])
        self.attention_dropout = nn.Dropout(float(dropout))
        # One trial-level feature hook for the existing embedding diagnostics.
        self.feature_readout = nn.Identity()
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        # Frozen running means/variances and dropout are part of checkpoint reuse.
        # eval() does not block gradients through these modules to the adapter.
        for name in ('temporal_conv', 'temporal_bn', 'spatial_conv', 'spatial_bn',
                     'temporal_conv2', 'temporal_bn2', 'backbone_dropout'):
            getattr(self, name).eval()
        for window in self.windows:
            window.blocks.eval()
            window.classifier.train(mode if self.train_classifier else False)
        return self

    def _adapt(self, temporal):
        batch, features, channels, samples = temporal.shape
        tokens = temporal.permute(0, 3, 2, 1).reshape(batch * samples, channels, features)
        # Chunking bounds temporary graph allocations; every graph still has
        # exactly one node per electrode, never one node per time sample.
        mixed = []
        # Evaluation exposes one trial-major batch to the existing diagnostic
        # hooks, which reduce the B*T electrode graphs to B trial-level maps.
        # A chunk boundary can cross a trial and must not be labelled as B new
        # independent examples. Training hooks are not used for saved plots.
        chunks = tokens.split(self.attention_chunk_size) if self.training else (tokens,)
        for chunk in chunks:
            values = self.adapter_norm(self.electrode_position(chunk))
            mixed.append(self.attention_dropout(self.attn_blocks[0](values)))
        residual = torch.cat(mixed, dim=0).reshape(batch, samples, channels, features)
        return temporal + self.attention_scale * residual.permute(0, 3, 2, 1)

    def forward(self, x):
        check_input(x, self.metadata)
        temporal = self.temporal_bn(self.temporal_conv(x.unsqueeze(1)))
        signal = self._adapt(temporal)
        signal = F.elu(self.spatial_bn(self.spatial_conv(signal)))
        signal = self.backbone_dropout(F.avg_pool2d(signal, (1, 8)))
        signal = F.elu(self.temporal_bn2(self.temporal_conv2(signal)))
        signal = self.backbone_dropout(F.avg_pool2d(signal, (1, 7))).squeeze(2)
        # Native 1125-sample input -> floor(floor(1125/8)/7) = 20 bins.
        if signal.shape[-1] != 20:
            raise RuntimeError('ATCNet convolutional window length differs from 20')
        features = self.feature_readout(torch.cat([
            window.features(signal[:, :, index:index + 16])
            for index, window in enumerate(self.windows)
        ], dim=1)).reshape(len(x), 5, 32)
        logits = [window.classifier(features[:, index])
                  for index, window in enumerate(self.windows)]
        return torch.stack(logits, dim=0).mean(dim=0)
