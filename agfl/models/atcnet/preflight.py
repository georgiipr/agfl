"""Cluster-only admission of transferred tensors, frozen layers and gradients.

This is an experiment preflight, not a local development-test requirement. A
NumPy implementation checks the reused convolution/BatchNorm/TCN/head math.
It does not claim equivalence to the original temporal-MHA model or its score.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .weights import read_asset, sha256


def _elu(x):
    return np.where(x >= 0, x, np.expm1(np.minimum(x, 0)))


def _bn(x, values, prefix):
    shape = (1, x.shape[1]) + (1,) * (x.ndim - 2)
    scale = values[prefix + '.weight'].reshape(shape)
    bias = values[prefix + '.bias'].reshape(shape)
    mean = values[prefix + '.running_mean'].reshape(shape)
    variance = values[prefix + '.running_var'].reshape(shape)
    return (x - mean) / np.sqrt(variance + np.float32(.001)) * scale + bias


def _temporal(x, kernel, *, dilation=1, same=False, bias=None):
    length = kernel.shape[-1]
    total = dilation * (length - 1)
    before = total // 2 if same else total
    after = total - before if same else 0
    padded = np.pad(x, ((0, 0), (0, 0), (before, after)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, total + 1, axis=-1)
    windows = windows[..., ::dilation]
    result = np.einsum('bctk,ock->bot', windows, kernel, optimize=True)
    return result if bias is None else result + bias[None, :, None]


def _pool(x, size):
    steps = x.shape[-1] // size
    return x[..., :steps * size].reshape(*x.shape[:-1], steps, size).mean(axis=-1)


def numpy_backbone(values, weights):
    """Independent channels-first math for the transferred, frozen branches."""
    batch, channels, samples = values.shape
    kernel = weights['temporal_conv.weight'][:, 0, 0, :]
    local = _temporal(values.reshape(batch * channels, 1, samples), kernel[:, None], same=True)
    temporal = local.reshape(batch, channels, 16, samples).transpose(0, 2, 1, 3)
    temporal = _bn(temporal, weights, 'temporal_bn')
    spatial_kernel = weights['spatial_conv.weight'][:, 0, :, 0].reshape(16, 2, 22)
    signal = np.einsum('bfct,fdc->bfdt', temporal, spatial_kernel, optimize=True)
    signal = signal.reshape(batch, 32, samples)
    signal = _pool(_elu(_bn(signal, weights, 'spatial_bn')), 8)
    signal = _temporal(signal, weights['temporal_conv2.weight'][:, :, 0, :], same=True)
    signal = _pool(_elu(_bn(signal, weights, 'temporal_bn2')), 7)
    predictions = []
    for window in range(5):
        current = signal[:, :, window:window + 16]
        for block in range(2):
            prefix = f'windows.{window}.blocks.{block}'
            residual = current
            for conv in range(1, 3):
                stem = f'{prefix}.conv{conv}'
                current = _temporal(current, weights[stem + '.weight'], dilation=2 ** block,
                                    bias=weights[stem + '.bias'])
                current = _elu(_bn(current, weights, f'{prefix}.bn{conv}'))
            current = _elu(current + residual)
        prefix = f'windows.{window}.classifier'
        predictions.append(current[:, :, -1] @ weights[prefix + '.weight'].T + weights[prefix + '.bias'])
    return temporal, signal, np.stack(predictions).mean(axis=0)


def admit_model(model, *, check_gradient=True):
    """Run on the cluster before any training; raises on a failed admission."""
    device = next(model.parameters()).device
    options = model.options
    weights, _ = read_asset(options['pretrained_path'], subject=options['pretrained_subject'],
                            expected_sha256=options['pretrained_sha256'])
    state = model.state_dict()
    for name, expected in weights.items():
        if not np.array_equal(state[name].detach().cpu().numpy(), expected):
            raise RuntimeError('Transferred tensor differs before training: ' + name)
    attention_layers = [layer for layer in model.modules() if getattr(layer, 'is_attention', False)]
    if len(attention_layers) != 1 or any(layer.token_axis != 'electrode' or layer.num_tokens != 22
                                          for layer in attention_layers):
        raise RuntimeError('ATCNet must contain exactly one selected, 22-electrode attention layer')
    if any('multi_head_attention' in name or 'layer_normalization' in name for name in state):
        raise RuntimeError('Native temporal attention must not be retained in the spatial adaptation')
    frozen = {name: state[name].detach().cpu().clone() for name in weights
              if not (options['train_classifier'] and '.classifier.' in name)}
    model.train()
    if any(layer.training for layer in model.modules() if isinstance(layer, (torch.nn.BatchNorm1d,
                                                                            torch.nn.BatchNorm2d))):
        raise RuntimeError('Frozen ATCNet BatchNorm statistics were put into training mode')
    # Low-amplitude deterministic probe exercises padding, depthwise ordering,
    # moving variances, causal dilations, window indices and logit fusion.
    probe = np.random.Generator(np.random.PCG64(20261017)).normal(0, .1, (1, 22, 1125)).astype(np.float32)
    expected_temporal, expected_signal, expected_logits = numpy_backbone(probe, weights)
    tensor = torch.from_numpy(probe).to(device)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            temporal = model.temporal_bn(model.temporal_conv(tensor[:, None]))
            # Admission checks reused primitive math without constructing a
            # no-attention experiment arm or reporting a bypass accuracy.
            signal = F.elu(model.spatial_bn(model.spatial_conv(temporal)))
            signal = F.avg_pool2d(signal, (1, 8))
            signal = F.elu(model.temporal_bn2(model.temporal_conv2(signal)))
            signal = F.avg_pool2d(signal, (1, 7)).squeeze(2)
            logits = torch.stack([window(signal[:, :, i:i + 16])
                                  for i, window in enumerate(model.windows)]).mean(0)
        comparisons = [('temporal_stem', temporal, expected_temporal),
                       ('frozen_convolutions', signal, expected_signal),
                       ('frozen_tcn_classifiers', logits, expected_logits)]
        errors = {}
        for name, actual, expected in comparisons:
            actual = actual.detach().cpu().numpy()
            np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=1e-4,
                                       err_msg='ATCNet NumPy primitive parity: ' + name)
            errors[name] = float(np.max(np.abs(actual - expected)))
        if check_gradient:
            model.zero_grad(set_to_none=True)
            output = model(tensor)
            F.cross_entropy(output, torch.tensor([0], device=device)).backward()
            gradients = [parameter.grad for parameter in attention_layers[0].parameters()
                         if parameter.requires_grad and parameter.grad is not None]
            if (not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients)
                    or not any(torch.count_nonzero(gradient).item() for gradient in gradients)):
                raise RuntimeError('Spatial attention received no finite, nonzero training gradient')
            for name, parameter in model.named_parameters():
                if name in frozen and (parameter.requires_grad or parameter.grad is not None):
                    raise RuntimeError('A reused frozen parameter was made trainable: ' + name)
            model.zero_grad(set_to_none=True)
        for name, expected in frozen.items():
            if not torch.equal(model.state_dict()[name].detach().cpu(), expected):
                raise RuntimeError('A frozen ATCNet tensor changed during preflight: ' + name)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32
    return {'subject': f"A{options['pretrained_subject']:02d}",
            'attention': attention_layers[0].attention_key, 'device': str(device),
            'admission': 'passed', 'max_absolute_primitive_errors': errors,
            'source_and_converted_tensors_checked': True, 'frozen_statistics_checked': True,
            'spatial_attention_gradient_checked': bool(check_gradient),
            'native_temporal_mha_accuracy_equivalence_claimed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-dir', type=Path, required=True)
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 10)))
    parser.add_argument('--attentions', nargs='+', default=['agfl', 'mha'])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-classifier', action='store_true', help='Admit the same trainable classifier policy as the article adaptation')
    args = parser.parse_args()
    from agfl.models import get_model_spec
    metadata = {'modality': 'eeg', 'channels': 22, 'samples': 1125,
                'num_classes': 4, 'sampling_rate': 250}
    for subject in args.subjects:
        asset = args.asset_dir / f'subject-{subject}.npz'
        options = {'pretrained_subject': subject, 'pretrained_path': str(asset),
                   'pretrained_sha256': sha256(asset), 'train_classifier': args.train_classifier}
        for attention in args.attentions:
            torch.manual_seed(20261017)
            model = get_model_spec('atcnet').build(options, metadata, attention,
                                                   {'heads': 2}).to(args.device)
            print(json.dumps(admit_model(model), sort_keys=True), flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
