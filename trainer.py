"""Train a subject, select by validation loss, and export the selected model.

All signal preprocessing lives in the dataset files. Normalization is fitted
here after the training/validation split. No test result selects an epoch.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


def json_value(value):
    """Convert NumPy scalars explicitly; never write NaN as a JSON number."""
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Refusing to serialize a nonfinite number')
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(json_value(value), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def stable_hash(value):
    return hashlib.sha256(json.dumps(json_value(value), sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def dataset_fingerprint(bundle):
    digest = hashlib.sha256()
    for key in ('x', 'y', 'sessions', 'sample_ids'):
        array = np.ascontiguousarray(bundle[key])
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(memoryview(array).cast('B'))
    digest.update(stable_hash({key: bundle[key] for key in
                              ('channel_names', 'class_names', 'sampling_rate', 'units')}).encode())
    digest.update(stable_hash(sorted(source['sha256'] for source in bundle['sources'])).encode())
    digest.update(stable_hash(bundle['metadata']).encode())
    return digest.hexdigest()


def split_subject(bundle, seed, fraction):
    """Use session 1 for adaptation/validation, session 2 only for evaluation."""
    labels = np.asarray(bundle['y'])
    sessions = np.asarray(bundle['sessions'])
    ids = np.asarray(bundle['sample_ids']).astype(str)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError('Dataset contains duplicate trial IDs')
    if set(np.unique(sessions)) != {1, 2}:
        raise ValueError('Both sessions 1 and 2 are required for subject-wise evaluation')
    pool, test = np.flatnonzero(sessions == 1), np.flatnonzero(sessions == 2)
    classes = np.arange(len(bundle['class_names']))
    if any(not np.array_equal(np.unique(labels[index]), classes) for index in (pool, test)):
        raise ValueError('Each recording session must contain every task class')
    train, validation = train_test_split(pool, test_size=fraction, random_state=int(seed),
                                        shuffle=True, stratify=labels[pool])
    indices = {'train': np.sort(train), 'validation': np.sort(validation), 'test': test}
    if any(set(indices[a]) & set(indices[b]) for a, b in
           (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise RuntimeError('Partition overlap')
    if any(not np.array_equal(np.unique(labels[indices[name]]), classes) for name in ('train', 'validation')):
        raise ValueError('Training and validation splits must each contain every task class')
    saved = {'protocol': 'session', 'validation_within_train': float(fraction), 'seed': int(seed),
             'indices': {key: value.tolist() for key, value in indices.items()},
             'sample_ids': {key: ids[value].tolist() for key, value in indices.items()},
             'class_counts': {key: np.bincount(labels[value], minlength=len(classes)).tolist()
                              for key, value in indices.items()}}
    saved['split_id'] = stable_hash(saved)
    return indices, saved


def normalization_for(bundle, indices):
    values = bundle['x'][indices['train']].astype(np.float64)
    mean = values.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    scale = values.std(axis=(0, 2), ddof=0, keepdims=True).astype(np.float32)
    scale[scale < 1e-6] = 1.
    return {'method': 'training-channel-zscore', 'mean': mean, 'scale': scale,
            'fit_ids_hash': stable_hash(np.asarray(bundle['sample_ids'])[indices['train']].tolist()),
            'axes': ['training_trial', 'time'], 'ddof': 0}


def seed_everything(seed, deterministic, threads):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def model_metadata(bundle):
    return {'dataset': bundle['metadata']['dataset'], 'modality': 'eeg', 'channels': int(bundle['x'].shape[1]),
            'samples': int(bundle['x'].shape[2]), 'num_classes': len(bundle['class_names']),
            'sampling_rate': float(bundle['sampling_rate']),
            'channel_names': list(bundle['channel_names'])}


def construct_model(config, bundle, device):
    from model_mctgnet import build_model
    if bundle['metadata']['dataset'] != config['dataset']:
        raise ValueError('Loaded dataset differs from the requested model configuration')
    return build_model(model_metadata(bundle), config['model_options'],
                       config['attention'], config['attention_options']).to(device)


def loaders_for(bundle, indices, normalization, batch_size, seed):
    loaders = {}
    for offset, (partition, index) in enumerate(indices.items()):
        values = ((bundle['x'][index] - np.asarray(normalization['mean'], dtype=np.float32)) /
                  np.asarray(normalization['scale'], dtype=np.float32))
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite normalized EEG values')
        dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)),
                                torch.from_numpy(np.asarray(bundle['y'][index], dtype=np.int64)))
        generator = torch.Generator().manual_seed(int(seed) + offset + 1)
        loaders[partition] = DataLoader(dataset, batch_size=batch_size,
                                        shuffle=partition == 'train', generator=generator,
                                        num_workers=0, drop_last=False)
    return loaders


def classification_metrics(targets, probabilities):
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (targets.ndim != 1 or probabilities.ndim != 2 or not len(targets)
            or len(targets) != len(probabilities) or not np.isfinite(probabilities).all()):
        raise ValueError('Expected finite [trials,classes] probabilities and labels')
    classes = np.arange(probabilities.shape[1])
    if (len(classes) < 2 or targets.min() < 0 or targets.max() >= len(classes)
            or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(-1), 1., atol=1e-5)):
        raise ValueError('Invalid class probabilities or labels')
    predicted = probabilities.argmax(-1)
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (targets, predicted), 1)
    result = {'accuracy': float(accuracy_score(targets, predicted)),
              'f1': float(f1_score(targets, predicted, labels=classes, average='macro', zero_division=0)),
              'roc_auc': None, 'roc_auc_reason': None, 'n_samples': len(targets),
              'class_counts': np.bincount(targets, minlength=len(classes)).tolist(),
              'confusion_matrix': confusion.tolist()}
    if len(np.unique(targets)) != len(classes):
        result['roc_auc_reason'] = 'Partition does not contain every class'
    elif len(classes) == 2:
        result['roc_auc'] = float(roc_auc_score(targets, probabilities[:, 1]))
    else:
        result['roc_auc'] = float(roc_auc_score(targets, probabilities, labels=classes,
                                               multi_class='ovr', average='macro'))
    return result


def evaluate_model(model, loader, device):
    model.eval()
    total_loss, count, labels, probabilities = 0., 0, [], []
    with torch.inference_mode():
        for values, targets in loader:
            logits = model(values.to(device))
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite model output')
            batch_loss = nn.functional.cross_entropy(logits, targets.to(device), reduction='sum').item()
            if not math.isfinite(batch_loss):
                raise ValueError('Nonfinite evaluation loss')
            total_loss += batch_loss
            count += len(targets)
            labels.append(targets.numpy())
            probabilities.append(logits.float().softmax(-1).cpu().numpy())
    targets, probability = np.concatenate(labels), np.concatenate(probabilities)
    metrics = classification_metrics(targets, probability)
    metrics['loss'] = total_loss / count
    return metrics, targets, probability


def recombine(values, targets, segments, probability, generator):
    """Class-consistent slicing of training examples only; private RNG stream."""
    if not segments or generator.random() >= probability:
        return values
    if values.shape[-1] % segments:
        raise ValueError('Crop samples must be divisible by recombine_segments')
    output = values.clone()
    width = values.shape[-1] // segments
    labels = targets.cpu().numpy()
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        for segment in range(segments):
            source = generator.choice(members, size=len(members), replace=True)
            interval = slice(segment * width, (segment + 1) * width)
            output[members, :, interval] = values[source, :, interval]
    return output


def training_pool_recombine(values, targets, segments, per_class, generator):
    """Create class-balanced S&R trials from normalized fitting data on CPU.

    Segment boundaries cover the complete crop, including a remainder. Every
    segment copies all electrodes from one same-class donor at the same time
    offset. The caller supplies only loaders['train'].dataset.tensors.
    """
    if values.device.type != 'cpu' or targets.device.type != 'cpu':
        raise ValueError('The augmentation donor pool must remain on CPU')
    if values.ndim != 3 or targets.ndim != 1 or len(values) != len(targets):
        raise ValueError('Expected aligned [trial,electrode,time] fitting data and targets')
    if type(segments) is not int or not 2 <= segments <= values.shape[-1]:
        raise ValueError('Require 2 <= segments <= crop samples')
    if type(per_class) is not int or per_class < 1:
        raise ValueError('Synthetic count per class must be positive')
    labels = targets.numpy()
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError('The fitting donor pool must contain at least two classes')
    boundaries = np.linspace(0, values.shape[-1], segments + 1, dtype=np.int64)
    augmented = torch.empty((len(classes) * per_class, *values.shape[1:]), dtype=values.dtype)
    augmented_targets = torch.empty(len(augmented), dtype=targets.dtype)
    for index, label in enumerate(classes):
        members = np.flatnonzero(labels == label)
        start, stop = index * per_class, (index + 1) * per_class
        augmented_targets[start:stop] = int(label)
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            donors = torch.from_numpy(generator.choice(members, size=per_class, replace=True))
            augmented[start:stop, :, left:right] = values[donors, :, left:right]
    order = torch.from_numpy(generator.permutation(len(augmented)))
    return augmented[order], augmented_targets[order]


def scheduler_for(optimizer, training):
    if training['scheduler'] == 'none':
        return None
    if training['scheduler'] == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=training['lr_factor'], patience=training['lr_patience'],
            threshold=0., threshold_mode='abs', min_lr=training['min_learning_rate'])
    epochs, warmup = training['epochs'], min(training['warmup_epochs'], training['epochs'])
    def multiplier(epoch):
        if warmup and epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return .5 * (1. + math.cos(math.pi * min(1., max(0., progress))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def clone_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def state_hash(model, *, common_only=False):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if common_only and name.startswith('attention_blocks.'):
            continue
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def save_checkpoint(path, checkpoint):
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix='.checkpoint-', suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(checkpoint, name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_predictions(report_dir, bundle, indices, outputs):
    arrays = {}
    for partition, (_, labels, probabilities) in outputs.items():
        arrays[partition + '_targets'] = labels
        arrays[partition + '_probabilities'] = probabilities
        arrays[partition + '_ids'] = np.asarray(bundle['sample_ids'])[indices[partition]].astype(str)
    write_arrays(Path(report_dir) / 'predictions.npz', **arrays)


def export_graphs(model, config, bundle, indices, normalization, report_dir, device,
                  reference_outputs, partition='validation', batch_size=None):
    """Inference-only, weights-preserving exports; graph calculations live in layers."""
    report_dir = Path(report_dir)
    batch_size = batch_size or config['training']['batch_size']
    loaders = loaders_for(bundle, indices, normalization, batch_size, config['seed'])
    # Graph summaries require stable trial order even for a future train export.
    if partition not in ('validation', 'test'):
        raise ValueError('Graph partition must be validation or test')
    before = state_hash(model)
    columns, labels, probabilities = {}, [], []
    model.eval()
    model.set_diagnostics(True, remove_order=None)
    try:
        with torch.inference_mode():
            for values, targets in loaders[partition]:
                logits = model(values.to(device))
                diagnostics = model.consume_diagnostics()
                if not diagnostics or 'routing' not in diagnostics:
                    raise ValueError('The model did not export electrode routing')
                for key, value in diagnostics.items():
                    value = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
                    if len(value) != len(targets) or not np.isfinite(value).all():
                        raise ValueError('Invalid per-trial diagnostic array: ' + key)
                    columns.setdefault(key, []).append(value)
                labels.append(targets.numpy())
                probabilities.append(logits.float().softmax(-1).cpu().numpy())
        arrays = {key: np.concatenate(value) for key, value in columns.items()}
        targets, probability = np.concatenate(labels), np.concatenate(probabilities)
        expected = reference_outputs[partition][2]
        if probability.shape != expected.shape or not np.isfinite(probability).all():
            raise ValueError('Graph export probability shape or finite-value check failed')
        replay_error = float(np.max(np.abs(probability - expected)))
        if (replay_error > 1e-5 or not np.array_equal(probability.argmax(-1), expected.argmax(-1))):
            raise ValueError(f'Graph export changes predictions (max error {replay_error:g})')
        arrays.update(targets=targets, probabilities=probability,
                      sample_ids=np.asarray(bundle['sample_ids'])[indices[partition]].astype(str),
                      channel_names=np.asarray(bundle['channel_names'], dtype=str),
                      class_names=np.asarray(bundle['class_names'], dtype=str))
        ablation = None
        if config['attention'] == 'agfl' and config['attention_options']['K'] >= 2:
            model.set_diagnostics(False, remove_order=2)
            ablated = {name: evaluate_model(model, loaders[name], device)
                       for name in ('validation', 'test')}
            ablation = {'kind': 'fixed-checkpoint-remove-order-2', 'retrained': False,
                        'full': {key: reference_outputs[key][0] for key in ('validation', 'test')},
                        'without_order_2': {key: ablated[key][0] for key in ('validation', 'test')}}
            for name in ('validation', 'test'):
                arrays[name + '_ablation_targets'] = ablated[name][1]
                arrays[name + '_full_probabilities'] = reference_outputs[name][2]
                arrays[name + '_without_order_2_probabilities'] = ablated[name][2]
                arrays[name + '_ablation_ids'] = np.asarray(bundle['sample_ids'])[indices[name]].astype(str)
    finally:
        model.set_diagnostics(False, remove_order=None)
    after = state_hash(model)
    if before != after:
        raise RuntimeError('Diagnostic export modified checkpoint tensors')
    destination = report_dir / 'diagnostics'
    if destination.is_symlink():
        raise ValueError('Refusing a symlinked diagnostics directory')
    destination.mkdir(parents=True, exist_ok=True)
    write_arrays(destination / 'graphs.npz', **arrays)
    routing_kind = model.attention_blocks[0].routing_kind
    stochastic = routing_kind in ('row_stochastic_direct_graph', 'row_stochastic_attention_weights',
                                   'row_normalized_positive_feature_operator')
    metadata = {'schema_version': 1, 'dataset': config['dataset'], 'model': config['model'],
                'fit_id': config['fit_id'],
                'attention': config['attention'], 'subject_id': config['subject_id'],
                'seed': config['seed'], 'split_id': config['split_id'],
                'dataset_fingerprint': config['dataset_fingerprint'], 'partition': partition,
                'n_trials': len(targets), 'channel_names': bundle['channel_names'],
                'class_names': bundle['class_names'], 'state_sha256_before': before,
                'montage': bundle['metadata'].get('montage'),
                'state_sha256_after': after, 'max_probability_replay_error': replay_error,
                'arrays': {key: {'shape': list(value.shape), 'dtype': str(value.dtype)}
                           for key, value in arrays.items()},
                'routing_axes': ['trial', 'receiving_electrode', 'source_electrode'],
                'routing_mean': 'native time points and heads within trial',
                'self_edges': 'retained; mask only for off-diagonal analysis, without renormalization',
                'routing_kind': routing_kind,
                'normalization': ('nonnegative row-normalized routing before trial averaging' if stochastic else
                                  'effective value operator; signed values/row sums need not be probabilities'),
                'graph_interpretation': 'model routing, not anatomical or causal connectivity',
                'attention_options': config['attention_options'],
                'maximum_filter_order': (config['attention_options']['K'] if config['attention'] == 'agfl' else None),
                'two_hop_operator_used_in_model': (config['attention'] == 'agfl' and
                                                   config['attention_options']['K'] >= 2),
                'definitions': {
                    'routing': 'Per-trial mean over time and heads of the direct/effective value operator.',
                    'two_hop_routing': 'AGFL mean_t,h(A_t,h @ A_t,h); squared before averaging. '
                                       'A descriptive operator if the fitted maximum order is below two.',
                    'new_path_routing': 'mean_t,h(A_squared * indicator(A == 0) * off_diagonal).',
                    'new_path_mass': 'Sum new_path_routing over receiving/source electrode pairs.',
                    'two_hop_mass': 'mean_t,h(sum_off_diagonal(A_t,h @ A_t,h)). '
                                    'Numerator/denominator masses are exported separately for aggregation.',
                    'hop_projected_rms': 'Per-trial sqrt(sum_t,electrode,feature(branch_order**2) / '
                                         '(T * N * spatial_features)); branch includes fitted signed coefficient, '
                                         'per-head/order transforms and shared output weight; excludes output bias '
                                         'and common fixed spatial_scale.',
                    'hop_rms_fraction': 'Each projected branch RMS divided by sum of order RMS values; '
                                        'magnitude shares, not explained variance or accuracy contributions.',
                    'hop_rms_fraction_valid': 'False when all branch RMS values are zero; such fractions '
                                              'are placeholders equal to zero, not a defined distribution.',
                    'ablation': 'Remove only AGFL order two at the selected fixed checkpoint; no retraining, '
                                'reselection or changes to other branches, output bias or backbone.'},
                'ablation': ablation}
    options = config['attention_options']
    if config['attention'] == 'nystromformer' or options.get('graph_mode') == 'landmark':
        groups = np.array_split(np.arange(len(bundle['channel_names'])),
                                min(options.get('landmarks', 8), len(bundle['channel_names'])))
        metadata['landmark_groups'] = [[bundle['channel_names'][int(i)] for i in group] for group in groups]
        metadata['landmark_rule'] = 'consecutive stored channel indices, segment means'
    if options.get('riemann_scope', 'none') != 'none':
        metadata['definitions'].update({
            'covariance_gate_mean': 'Per-trial, order, electrode diagonal gate mean over heads and features.',
            'covariance_gate_deviation_rms': 'Per-trial, order, electrode RMS gate deviation from one over heads and features.'})
        metadata['covariance_transform'] = {
            'scope': options['riemann_scope'], 'geometry': 'log-Euclidean feature covariance',
            'axes': 'within-trial time covariance of propagated features for each electrode and head',
            'conditioning': 'W_k multiplied by an electrode-specific diagonal gate in [0.9,1.1]',
            'interpretation': 'A^k describes routing; the full branch also contains input-dependent feature gates'}
    write_json(destination / 'manifest.json', metadata)
    return metadata


def run_training(config, bundle, indices, split, report_dir, artifact_dir, *, expected_common_hash=None):
    report_dir, artifact_dir = Path(report_dir), Path(artifact_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    training, device = config['training'], torch.device(config['device'])
    seed_everything(config['seed'], config['deterministic'], config['threads'])
    normalization = normalization_for(bundle, indices)
    model = construct_model(config, bundle, device)
    initial_common_hash = state_hash(model, common_only=True)
    if expected_common_hash is not None and initial_common_hash != expected_common_hash:
        raise ValueError('Paired attention arms have different initial common-backbone tensors')
    loaders = loaders_for(bundle, indices, normalization, training['batch_size'], config['seed'])
    constructor = torch.optim.AdamW if training['optimizer'] == 'adamw' else torch.optim.Adam
    optimizer = constructor(model.parameters(), lr=training['learning_rate'],
                            weight_decay=training['weight_decay'])
    scheduler = scheduler_for(optimizer, training)
    augmentation_rng = np.random.default_rng(np.random.SeedSequence([config['seed'], 713]))
    pool_augmentation = training.get('recombine_mode') == 'training_pool'
    if pool_augmentation:
        donor_values, donor_targets = loaders['train'].dataset.tensors
        donor_classes = len(torch.unique(donor_targets))
    write_json(report_dir / 'config.json', config)
    write_json(report_dir / 'split.json', split)
    write_json(report_dir / 'normalization.json', normalization)
    write_json(report_dir / 'history.json', [])
    started, history, best_loss, best_epoch, best_state = time.monotonic(), [], math.inf, None, None
    description = f"{config['dataset']}/{config['subject_id']}/{config['attention']}/seed_{config['seed']}"
    progress = tqdm(range(1, training['epochs'] + 1), desc=description, unit='epoch', leave=False)
    for epoch in progress:
        model.train()
        train_loss, n_train = 0., 0
        learning_rate = float(optimizer.param_groups[0]['lr'])
        for values, targets in loaders['train']:
            if pool_augmentation:
                per_class = math.ceil(training['recombine_multiplier'] * len(values) / donor_classes)
                synthetic_values, synthetic_targets = training_pool_recombine(
                    donor_values, donor_targets, training['recombine_segments'], per_class, augmentation_rng)
                # Keep original trials and cap each GPU forward at batch_size.
                # Gradients accumulate across real/synthetic microbatches; batch
                # normalization uses those microbatches, not one enlarged batch.
                batches = [(values, targets)] + list(zip(
                    synthetic_values.split(training['batch_size']), synthetic_targets.split(training['batch_size'])))
            else:
                values = recombine(values, targets, training['recombine_segments'],
                                   training['recombine_probability'], augmentation_rng)
                batches = [(values, targets)]
            examples = sum(len(batch_values) for batch_values, _ in batches)
            optimizer.zero_grad(set_to_none=True)
            for batch_values, batch_targets in batches:
                batch_values, batch_targets = batch_values.to(device), batch_targets.to(device)
                logits = model(batch_values)
                loss = nn.functional.cross_entropy(logits, batch_targets)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                (loss * (len(batch_targets) / examples)).backward()
                train_loss += loss.item() * len(batch_targets)
                n_train += len(batch_targets)
                del logits, loss, batch_values, batch_targets
            nn.utils.clip_grad_norm_(model.parameters(), training['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            del batches
        validation, _, _ = evaluate_model(model, loaders['validation'], device)
        if validation['loss'] < best_loss:
            best_loss, best_epoch, best_state = validation['loss'], epoch, clone_state(model)
            if training['save_checkpoints']:
                save_checkpoint(artifact_dir / 'checkpoint.pt',
                                {'schema_version': 3, 'model': best_state, 'config': config,
                                 'epoch': epoch, 'validation': validation,
                                 'normalization': json_value(normalization), 'split': split,
                                 'split_id': split['split_id'],
                                 'dataset_fingerprint': config['dataset_fingerprint']})
        if scheduler is not None:
            if training['scheduler'] == 'plateau':
                scheduler.step(validation['loss'])
            else:
                scheduler.step()
        history.append({'epoch': epoch, 'train_loss': train_loss / n_train,
                        'training_examples_seen': n_train,
                        'validation': validation, 'learning_rate': learning_rate,
                        'next_learning_rate': float(optimizer.param_groups[0]['lr'])})
        write_json(report_dir / 'history.json', history)
        progress.set_postfix(loss=f'{train_loss / n_train:.4f}', val_loss=f"{validation['loss']:.4f}",
                             val_acc=f"{validation['accuracy']:.1%}", refresh=False)
        if (training['early_stopping_patience'] and epoch >= training['early_stopping_min_epochs']
                and epoch - best_epoch >= training['early_stopping_patience']):
            break
    progress.close()
    if best_state is None:
        raise RuntimeError('No validation-selected checkpoint')
    model.load_state_dict(best_state)
    # The test partition is first evaluated here, after checkpoint selection.
    outputs = {name: evaluate_model(model, loaders[name], device) for name in ('validation', 'test')}
    write_predictions(report_dir, bundle, indices, outputs)
    compute_device = {'device': str(device), 'uuid': None}
    if device.type == 'cuda':
        identifier = str(torch.cuda.get_device_properties(device).uuid)
        compute_device['uuid'] = identifier if identifier.startswith('GPU-') else 'GPU-' + identifier
    result = {'schema_version': 3, 'status': 'completed', 'model': config['model'],
              'compute_device': compute_device,
              'dataset': config['dataset'], 'attention': config['attention'], 'model_variant': 'eeg',
              'subject_id': config['subject_id'], 'seed': config['seed'],
              'fit_id': config['fit_id'], 'source_sha256': config['source']['sha256'],
              'split_id': split['split_id'], 'dataset_fingerprint': config['dataset_fingerprint'],
              'epochs_trained': len(history), 'best_checkpoint_epoch': best_epoch,
              'checkpoint_policy': {'criterion': 'loss', 'partition': 'validation',
                                    'ties': 'retain-earliest', 'initial_checkpoint_eligible': False},
              'checkpoint_retained': training['save_checkpoints'],
              'validation': outputs['validation'][0], 'test': outputs['test'][0],
              'elapsed_seconds': time.monotonic() - started,
              'normalization': json_value(normalization),
              'model_state_sha256': state_hash(model),
              'initial_common_state_sha256': initial_common_hash,
              'architecture': getattr(model, 'architecture', {}),
              'graph_export_status': 'not_requested'}
    # Commit accuracy records before optional inference exports so failed graph
    # extraction never hides a completed fit or loses its predictions.
    write_json(report_dir / 'result.json', result)
    if 'graphs' in config['exports']:
        try:
            export_graphs(model, config, bundle, indices, normalization, report_dir, device,
                          outputs, partition=config['graph_partition'])
            result['graph_export_status'] = 'completed'
        except Exception as error:
            result['graph_export_status'] = 'failed'
            result['graph_export_error'] = str(error)
            write_json(report_dir / 'diagnostics_failure.json', {'error': str(error), 'fit_id': config['fit_id']})
        write_json(report_dir / 'result.json', result)
    return result


def replay_checkpoint(config, bundle, report_dir, artifact_dir, *, device, batch_size,
                      graphs=False, partition='validation', current_source=None,
                      allow_source_change=False):
    report_dir, artifact_dir = Path(report_dir), Path(artifact_dir)
    if current_source and current_source['sha256'] != config['source']['sha256'] and not allow_source_change:
        raise ValueError('Source differs from the training run; use its original checkout, or explicitly '
                         'pass --allow-source-change for prediction-verified evaluation/export')
    seed_everything(config['seed'], config['deterministic'], config['threads'])
    if dataset_fingerprint(bundle) != config['dataset_fingerprint']:
        raise ValueError('Loaded recordings differ from the training dataset fingerprint')
    checkpoint = torch.load(artifact_dir / 'checkpoint.pt', map_location='cpu', weights_only=True)
    if (checkpoint['config'] != config or checkpoint['split_id'] != config['split_id']
            or checkpoint['dataset_fingerprint'] != config['dataset_fingerprint']):
        raise ValueError('Checkpoint/configuration/split identities do not agree')
    split = json.loads((report_dir / 'split.json').read_text())
    if split != checkpoint['split']:
        raise ValueError('Saved split differs from checkpoint')
    indices = {name: np.asarray(value, dtype=np.int64) for name, value in split['indices'].items()}
    normalization = checkpoint['normalization']
    model = construct_model(config, bundle, torch.device(device))
    model.load_state_dict(checkpoint['model'])
    loaders = loaders_for(bundle, indices, normalization, batch_size, config['seed'])
    outputs = {name: evaluate_model(model, loaders[name], torch.device(device))
               for name in ('validation', 'test')}
    errors = {}
    with np.load(report_dir / 'predictions.npz', allow_pickle=False) as saved:
        for name, (_, targets, probabilities) in outputs.items():
            if not np.array_equal(targets, saved[name + '_targets']):
                raise ValueError('Prediction replay target order differs')
            original = saved[name + '_probabilities']
            if original.shape != probabilities.shape or not np.isfinite(probabilities).all():
                raise ValueError('Prediction replay probability shape differs')
            errors[name] = float(np.max(np.abs(probabilities - original)))
            if errors[name] > 1e-5 or not np.array_equal(probabilities.argmax(-1), original.argmax(-1)):
                raise ValueError(f'{name} prediction replay differs by {errors[name]:g}')
    evaluation = {'kind': 'checkpoint-replay', 'fit_id': config['fit_id'],
                  'training_source_sha256': config['source']['sha256'],
                  'evaluation_source': current_source, 'device': device,
                  'source_change_explicitly_allowed': bool(allow_source_change),
                  'probability_replay_max_error': errors,
                  'validation': outputs['validation'][0], 'test': outputs['test'][0]}
    write_json(report_dir / 'evaluation.json', evaluation)
    if graphs:
        export_graphs(model, config, bundle, indices, normalization, report_dir, torch.device(device),
                      outputs, partition=partition, batch_size=batch_size)
        write_json(report_dir / 'diagnostics' / 'evaluation_provenance.json', evaluation)
    return evaluation
