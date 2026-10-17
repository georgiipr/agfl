"""Pinned, pickle-free tensor assets; no TensorFlow or HDF5 runtime is needed."""

import hashlib
import json
from pathlib import Path

import numpy as np


REVISION = '65162fb359ea46a2f62c885a9987247ab491ee7a'
REPOSITORY = 'https://github.com/Altaheri/EEG-ATCNet'
FORMAT = 'agfl-atcnet-frozen-spatial-weights-v1'
SOURCE_SHA256 = {
    1: '15a6a6cd7454d4d5b1b59adfe1d9636140fb0bd5a5e0f42adafadb4a36e9b1fd',
    2: 'e9a26fca0e07a82b1374ffbdeedf3bf8d16ba67a39603d39160613a54590171d',
    3: 'acec4e58ac81d0df72c89e1910aca444cda11a8c76465780b709c318925c2e9b',
    4: '87a3e5973b35d6e81500f6d134669a6dda16eeca41e24a90da7cbc757f457b92',
    5: '685da44928c8c0d57dcd9247016b0a48f09af02e041a923596ff5c5077c1aeee',
    6: 'ddfffffa081e197b4e5117c24a186a056a74a358cc4f81f436864ae34b16be3d',
    7: 'a9cb9da09f0b52f331fdcdd47899a7eec3affa4d4a3cfd674e2e8c4ac85f0866',
    8: '86ba692320a1d057b116b9a88f9b1de966ae7f93487bfc05d097fd87e18363c7',
    9: '46bc137b2b6e34e6ecdc092099918b2c2fd322830786bdbfc93d6f0ea7c97ba8',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def expected_shapes():
    """State keys/shapes for reused tensors, including frozen BN counters."""
    shapes = {
        'temporal_conv.weight': (16, 1, 1, 64),
        'spatial_conv.weight': (32, 1, 22, 1),
        'temporal_conv2.weight': (32, 32, 1, 16),
    }
    normalization = [('temporal_bn', 16), ('spatial_bn', 32), ('temporal_bn2', 32)]
    for window in range(5):
        for block in range(2):
            prefix = f'windows.{window}.blocks.{block}'
            for conv in ('conv1', 'conv2'):
                shapes[f'{prefix}.{conv}.weight'] = (32, 32, 4)
                shapes[f'{prefix}.{conv}.bias'] = (32,)
            normalization.extend([(f'{prefix}.bn1', 32), (f'{prefix}.bn2', 32)])
        shapes[f'windows.{window}.classifier.weight'] = (4, 32)
        shapes[f'windows.{window}.classifier.bias'] = (4,)
    for prefix, features in normalization:
        for name in ('weight', 'bias', 'running_mean', 'running_var'):
            shapes[f'{prefix}.{name}'] = (features,)
        shapes[f'{prefix}.num_batches_tracked'] = ()
    return shapes


def validate_identity(options):
    subject = options['pretrained_subject']
    if type(subject) is not int or subject not in SOURCE_SHA256:
        raise ValueError('pretrained_subject must identify this individual subject, as an integer 1..9')
    expected = options['pretrained_sha256']
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in '0123456789abcdef' for c in expected)):
        raise ValueError('pretrained_sha256 must pin the converted NPZ bytes (64 lowercase hexadecimal digits)')
    if not isinstance(options['pretrained_path'], str) or not options['pretrained_path']:
        raise ValueError('pretrained_path must name the converted subject-specific NPZ')


def read_asset(path, *, subject, expected_sha256):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'Converted ATCNet weights not found: {path}')
    if sha256(path) != expected_sha256:
        raise ValueError('Converted ATCNet asset SHA256 differs from the saved configuration')
    shapes = expected_shapes()
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(shapes) | {'__metadata__'}:
            raise ValueError('Converted ATCNet tensor inventory differs from the expected frozen backbone')
        metadata = json.loads(str(archive['__metadata__'].item()))
        if (metadata.get('format') != FORMAT or metadata.get('repository') != REPOSITORY
                or metadata.get('revision') != REVISION
                or metadata.get('subject') != f'A{subject:02d}'
                or metadata.get('source_sha256') != SOURCE_SHA256[subject]
                or metadata.get('native_temporal_attention_reused') is not False):
            raise ValueError('Converted ATCNet asset has a different subject/source/attention provenance')
        tensors = {}
        for name, shape in shapes.items():
            value = np.array(archive[name], copy=True)
            dtype = np.dtype('int64') if name.endswith('num_batches_tracked') else np.dtype('float32')
            if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError(f'Invalid converted ATCNet tensor {name}')
            if name.endswith('running_var') and not (value >= 0).all():
                raise ValueError(f'Negative frozen BatchNorm variance: {name}')
            tensors[name] = value
    return tensors, metadata


def load_pretrained(model, options):
    import torch

    tensors, metadata = read_asset(
        options['pretrained_path'], subject=options['pretrained_subject'],
        expected_sha256=options['pretrained_sha256'],
    )
    # Called before the trainable adapter is built: strict=True covers every
    # convolution, bias, normalization statistic, TCN and classifier tensor.
    model.load_state_dict({name: torch.from_numpy(value) for name, value in tensors.items()}, strict=True)
    return {**metadata, 'converted_sha256': options['pretrained_sha256']}
