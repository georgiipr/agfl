"""Standalone, weight-only H5 -> NPZ conversion; never constructs a model.

Run by file path, e.g. ``python agfl/models/atcnet/convert_weights.py --help``.
Conversion uses an existing Python with h5py and NumPy; training needs neither
h5py nor TensorFlow. Source hashes, layer families, array count/shapes and
finite values are checked before output is written. No recording is loaded.
"""

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np

if __package__:
    from .weights import FORMAT, REPOSITORY, REVISION, SOURCE_SHA256, expected_shapes, sha256
else:
    # Direct file execution imports only this weight utility, never agfl or torch.
    from weights import FORMAT, REPOSITORY, REVISION, SOURCE_SHA256, expected_shapes, sha256


def _text(value):
    return value.decode('utf8') if isinstance(value, bytes) else str(value)


def _family(layers, prefix, count):
    pattern = re.compile(re.escape(prefix) + r'(?:_(\d+))?')
    names = [name for name in layers if pattern.fullmatch(name)]
    names.sort(key=lambda name: int(pattern.fullmatch(name).group(1) or 0))
    if len(names) != count:
        raise ValueError(f'Expected {count} {prefix} layers, found {len(names)}')
    return [layers[name] for name in names]


def convert_checkpoint(source, destination, subject):
    import h5py

    source, destination = Path(source), Path(destination)
    if subject not in SOURCE_SHA256 or sha256(source) != SOURCE_SHA256[subject]:
        raise ValueError('Source bytes differ from the pinned subject-specific ATCNet run-1 checkpoint')
    layers = {}
    source_names = {}
    with h5py.File(source, 'r') as handle:
        root = handle['model_weights'] if 'model_weights' in handle else handle
        for raw in root.attrs['layer_names']:
            name = _text(raw)
            group = root[name]
            weights = [_text(value) for value in group.attrs.get('weight_names', ())]
            if weights:
                layers[name] = [np.asarray(group[weight]) for weight in weights]
                source_names[name] = weights
    if sum(len(values) for values in layers.values()) != 195:
        raise ValueError('Pinned ATCNet must contain exactly 195 stored tensors')
    if any(value.dtype != np.float32 or not np.isfinite(value).all()
           for values in layers.values() for value in values):
        raise ValueError('Source tensors must be finite float32 arrays')

    conv2d = _family(layers, 'conv2d', 2)
    depthwise = _family(layers, 'depthwise_conv2d', 1)
    bn = _family(layers, 'batch_normalization', 23)
    conv1d = _family(layers, 'conv1d', 20)
    dense = _family(layers, 'dense', 5)
    _family(layers, 'layer_normalization', 5)
    _family(layers, 'multi_head_attention', 5)
    tensors = {}

    def assign(key, value, shape):
        value = np.asarray(value)
        if value.shape != shape:
            raise ValueError(f'Source tensor shape differs for {key}: {value.shape} != {shape}')
        tensors[key] = np.ascontiguousarray(value, dtype=np.float32)

    if [value.shape for value in conv2d[0]] != [(64, 1, 1, 16)]:
        raise ValueError('Unexpected pretrained temporal convolution shape')
    assign('temporal_conv.weight', conv2d[0][0].transpose(3, 2, 1, 0), (16, 1, 1, 64))
    if [value.shape for value in depthwise[0]] != [(1, 22, 16, 2)]:
        raise ValueError('Unexpected pretrained depthwise convolution shape')
    assign('spatial_conv.weight', depthwise[0][0].transpose(2, 3, 1, 0).reshape(32, 1, 22, 1),
           (32, 1, 22, 1))
    if [value.shape for value in conv2d[1]] != [(16, 1, 32, 32)]:
        raise ValueError('Unexpected pretrained second temporal convolution shape')
    assign('temporal_conv2.weight', conv2d[1][0].transpose(3, 2, 1, 0), (32, 32, 1, 16))

    def assign_bn(prefix, values, features):
        if len(values) != 4:
            raise ValueError('Expected BatchNorm gamma, beta, moving mean and moving variance')
        for name, value in zip(('weight', 'bias', 'running_mean', 'running_var'), values):
            assign(prefix + '.' + name, value, (features,))
        tensors[prefix + '.num_batches_tracked'] = np.array(0, dtype=np.int64)

    assign_bn('temporal_bn', bn[0], 16)
    assign_bn('spatial_bn', bn[1], 32)
    assign_bn('temporal_bn2', bn[2], 32)
    for window in range(5):
        for block in range(2):
            prefix = f'windows.{window}.blocks.{block}'
            for index in range(2):
                source_index = window * 4 + block * 2 + index
                values = conv1d[source_index]
                if len(values) != 2 or values[0].shape != (4, 32, 32):
                    raise ValueError('Unexpected TCN kernel/bias inventory')
                assign(f'{prefix}.conv{index + 1}.weight', values[0].transpose(2, 1, 0), (32, 32, 4))
                assign(f'{prefix}.conv{index + 1}.bias', values[1], (32,))
                assign_bn(f'{prefix}.bn{index + 1}', bn[3 + source_index], 32)
        if len(dense[window]) != 2 or dense[window][0].shape != (32, 4):
            raise ValueError('Unexpected native classifier kernel/bias inventory')
        assign(f'windows.{window}.classifier.weight', dense[window][0].T, (4, 32))
        assign(f'windows.{window}.classifier.bias', dense[window][1], (4,))
    shapes = expected_shapes()
    if set(tensors) != set(shapes) or any(tensors[name].shape != shape for name, shape in shapes.items()):
        raise ValueError('Converted tensor inventory differs from the declared backbone')
    metadata = {
        'format': FORMAT, 'repository': REPOSITORY, 'revision': REVISION,
        'subject': f'A{subject:02d}', 'source_file': f'subject-{subject}.h5',
        'source_sha256': SOURCE_SHA256[subject], 'source_tensor_count': 195,
        'reused_source_tensor_count': 145, 'added_zero_bn_counter_count': 23,
        'native_temporal_attention_reused': False,
        'discarded_source_layers': {
            name: source_names[name] for name in layers
            if name.startswith(('layer_normalization', 'multi_head_attention'))
        },
        'input_shape': [22, 1125], 'sampling_rate': 250, 'classes': 4,
        'historical_checkpoint_selection_audited': False,
        'historical_test_selection_excluded': False,
    }
    tensors['__metadata__'] = np.array(json.dumps(metadata, sort_keys=True, separators=(',', ':')))
    if destination.exists():
        with np.load(destination, allow_pickle=False) as previous:
            if set(previous.files) != set(tensors) or any(
                    not np.array_equal(previous[key], value) for key, value in tensors.items()):
                raise FileExistsError('Refusing to replace a different converted checkpoint: ' + str(destination))
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + f'.tmp-{os.getpid()}')
        try:
            with temporary.open('xb') as stream:
                np.savez_compressed(stream, **tensors)
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
    return {'subject': metadata['subject'], 'npz_sha256': sha256(destination),
            'source_sha256': SOURCE_SHA256[subject], 'tensor_count': len(tensors) - 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True,
                        help='Directory containing the pinned subject-1.h5 ... subject-9.h5')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 10)))
    args = parser.parse_args()
    for subject in args.subjects:
        if subject not in SOURCE_SHA256:
            parser.error('subjects must be integers in 1..9')
        result = convert_checkpoint(args.source_dir / f'subject-{subject}.h5',
                                    args.output_dir / f'subject-{subject}.npz', subject)
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
