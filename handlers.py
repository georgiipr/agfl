"""Resolve arguments into subject/seed comparisons and portable reports."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import sys
import tempfile
import traceback

import numpy as np
import scipy
from scipy.stats import wilcoxon
import torch

from trainer import (dataset_fingerprint, json_value, replay_checkpoint, run_training,
                     split_subject, stable_hash, write_json)


PUBLIC_SOURCES = ('main.py', 'handlers.py', 'trainer.py', 'data_bci_iv2a.py', 'data_openbmi.py',
                  'model_mctgnet.py', 'baselines.py', 'experiments.py',
                  'attentions/__init__.py', 'attentions/agfl.py', 'attentions/mha.py',
                  'attentions/performer.py', 'attentions/linformer.py', 'attentions/nystromformer.py')
PUBLIC_SUPPORT_FILES = ('README.md', 'requirements.txt', 'pyproject.toml', 'THIRD_PARTY_NOTICES.txt')
METRICS = ('accuracy', 'f1', 'roc_auc')
LAYOUT_VERSION = 1
ARTICLE_EXCLUDED = {
    'bci_iv2a': [2, 5, 6],
    'openbmi': [1, 2, 11, 13, 14, 16, 20, 23, 24, 26, 34, 38, 39, 41, 42, 47, 50, 53, 54],
}


def selected_subjects(values, dataset):
    maximum = 9 if dataset == 'bci_iv2a' else 54
    if values == ['all']:
        return list(range(1, maximum + 1))
    output = []
    for text in values:
        for token in text.split(','):
            if '-' in token:
                ends = token.split('-')
                if len(ends) != 2 or not all(end.isdigit() for end in ends):
                    raise ValueError('Subjects must be IDs, ascending ranges, or all')
                start, stop = map(int, ends)
                if start < 1 or stop > maximum or start > stop:
                    raise ValueError(f'Subject ranges must be ascending within 1..{maximum}')
                output.extend(range(start, stop + 1))
            elif token.isdigit():
                output.append(int(token))
            else:
                raise ValueError('Subjects must be IDs, ranges such as 1-15, or all')
    if (not output or len(set(output)) != len(output)
            or any(subject < 1 or subject > maximum for subject in output)):
        raise ValueError(f'{dataset} requires unique subject IDs in 1..{maximum}')
    return sorted(output)


def positive(name, value, *, integer=False, zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < 0 or (not zero and value == 0) or (integer and int(value) != value)):
        raise ValueError(f'{name} must be a finite {"nonnegative" if zero else "positive"}'
                         f' {"integer" if integer else "number"}')
    return value


def source_manifest():
    root = Path(__file__).resolve().parent
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in PUBLIC_SOURCES}
    support = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in PUBLIC_SUPPORT_FILES}
    return {'sha256': stable_hash(files), 'snapshot_sha256': stable_hash({'code': files, 'support': support}),
            'files': files, 'support_files': support, 'pipeline': 'mctgnet-spatial-v1'}


def environment():
    return {'python': sys.version, 'platform': platform.platform(), 'torch': str(torch.__version__),
            'numpy': np.__version__, 'scipy': scipy.__version__,
            'package_versions': {name: version(name) for name in
                                 ('torch', 'numpy', 'scipy', 'scikit-learn', 'mne')},
            'cuda_runtime': torch.version.cuda,
            'selection': 'minimum validation loss; earliest tie; restore selected; then held-out test'}


def resolve_device(value):
    device = torch.device('cuda' if value == 'auto' and torch.cuda.is_available()
                          else 'cpu' if value == 'auto' else value)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Use cpu, cuda, cuda:N or auto')
    if device.type == 'cuda' and (not torch.cuda.is_available() or
                                  (device.index is not None and device.index >= torch.cuda.device_count())):
        raise ValueError(f'Requested CUDA device is not available: {device}')
    return str(device)


def assert_output_path(root, path):
    root, path = Path(root), Path(path)
    path.relative_to(root)
    for part in (path, *path.parents):
        if part == root:
            return
        if part.is_symlink():
            raise ValueError(f'Refusing a symlink inside the output session: {part}')
    raise ValueError('Output path does not belong to this session')


@contextmanager
def session_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / '.session.lock'
    assert_output_path(root, path)
    with path.open('a+b') as stream:
        if os.name == 'posix':
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('Another process is writing this output session') from error
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)
        else:
            import msvcrt
            stream.seek(0)
            stream.write(b'0')
            stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError('Another process is writing this output session') from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def initialize_session(root):
    for name, kind in (('report', 'agfl_report'), ('artifacts', 'agfl_session')):
        directory = root / name
        assert_output_path(root, directory)
        directory.mkdir(parents=True, exist_ok=True)
        marker = directory / 'session_layout.json'
        assert_output_path(root, marker)
        if marker.exists():
            metadata = json.loads(marker.read_text())
            if metadata.get('layout_version') != LAYOUT_VERSION or metadata.get('kind') != kind:
                raise ValueError('Incompatible session layout: ' + str(marker))
        else:
            write_json(marker, {'layout_version': LAYOUT_VERSION, 'kind': kind})


def run_paths(root, config):
    relative = (Path('runs') / config['dataset'] / config['model'] / config['attention'] /
                config['subject_id'] / f"seed_{config['seed']}")
    report, artifacts = root / 'report' / relative, root / 'artifacts' / relative
    assert_output_path(root, report)
    assert_output_path(root, artifacts)
    return report, artifacts


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='raise')
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def paired_statistics(subject_rows, attentions):
    """Paired subject means, percentile bootstrap CI, two-sided Wilcoxon, Holm."""
    comparisons = []
    lookup = {(row['subject_id'], row['attention']): row for row in subject_rows}
    subjects = sorted({row['subject_id'] for row in subject_rows})
    if 'agfl' not in attentions:
        return comparisons
    for baseline in attentions:
        if baseline == 'agfl':
            continue
        for metric in METRICS:
            row = {'reference': 'agfl', 'baseline': baseline, 'metric': metric,
                   'n_subjects': len(subjects), 'difference_mean': None, 'ci95_low': None,
                   'ci95_high': None, 'p_value': None, 'p_value_holm': None,
                   'status': 'pending', 'reason': None,
                   'test': 'two-sided Wilcoxon; zero_method=wilcox; method=auto',
                   'interval': 'paired-subject percentile bootstrap; 10000 draws; seed=0',
                   'unit': 'fraction', 'scipy_version': scipy.__version__}
            pairs = [(lookup.get((subject, 'agfl')), lookup.get((subject, baseline)))
                     for subject in subjects]
            if any(a is None or b is None or a['status'] != 'complete' or b['status'] != 'complete'
                   or a[f'test_{metric}_mean'] is None or b[f'test_{metric}_mean'] is None
                   for a, b in pairs):
                row['reason'] = 'Every requested subject/seed pair is required'
                comparisons.append(row)
                continue
            differences = np.asarray([a[f'test_{metric}_mean'] - b[f'test_{metric}_mean'] for a, b in pairs])
            row['difference_mean'] = float(differences.mean())
            if len(subjects) < 2:
                row['reason'] = 'At least two independent subjects are required for inference'
                comparisons.append(row)
                continue
            generator = np.random.default_rng(0)
            bootstrap = differences[generator.integers(0, len(subjects), (10000, len(subjects)))].mean(-1)
            row['ci95_low'], row['ci95_high'] = map(float, np.quantile(bootstrap, [.025, .975]))
            row['p_value'] = (1. if np.all(differences == 0) else
                              float(wilcoxon(differences, alternative='two-sided',
                                             zero_method='wilcox', method='auto').pvalue))
            row['status'] = 'complete'
            comparisons.append(row)
    valid = sorted((row for row in comparisons if row['p_value'] is not None), key=lambda row: row['p_value'])
    adjusted = 0.
    for rank, row in enumerate(valid):
        # Missing planned tests are conservatively p=1, so a partial download
        # never shrinks the declared family or receives a weaker correction.
        adjusted = max(adjusted, (len(comparisons) - rank) * row['p_value'])
        row['p_value_holm'] = min(1., adjusted)
    return comparisons


def update_tables(root, plan, records, failures, status):
    report = root / 'report'
    cells, seeds, subject_rows, aggregate = {}, [], [], []
    for result in records:
        key = result['subject_id'], result['attention'], result['seed']
        if key in cells:
            raise ValueError('Duplicate result identity: ' + str(key))
        cells[key] = result
        seeds.append({'dataset': plan['dataset'], 'model': plan['model'], 'subject_id': key[0],
                      'attention': key[1], 'seed': key[2], 'fit_id': result['fit_id'],
                      'split_id': result['split_id'], 'dataset_fingerprint': result['dataset_fingerprint'],
                      'best_checkpoint_epoch': result['best_checkpoint_epoch'],
                      **{f'test_{metric}': result['test'][metric] for metric in METRICS}})
    for subject in plan['subject_ids']:
        for attention in plan['attentions']:
            runs = [cells[subject, attention, seed] for seed in plan['seeds']
                    if (subject, attention, seed) in cells]
            complete = len(runs) == len(plan['seeds'])
            row = {'subject_id': subject, 'attention': attention, 'status': 'complete' if complete else 'pending',
                   'completed_seeds': len(runs), 'expected_seeds': len(plan['seeds'])}
            for metric in METRICS:
                values = [run['test'][metric] for run in runs]
                valid = complete and all(value is not None for value in values)
                row[f'test_{metric}_mean'] = statistics.mean(values) if valid else None
                row[f'test_{metric}_seed_sd'] = statistics.stdev(values) if valid and len(values) > 1 else None
            subject_rows.append(row)
    for attention in plan['attentions']:
        subjects = [row for row in subject_rows if row['attention'] == attention and row['status'] == 'complete']
        complete = len(subjects) == len(plan['subject_ids'])
        row = {'dataset': plan['dataset'], 'model': plan['model'], 'attention': attention,
               'status': 'complete' if complete else 'pending', 'completed_subjects': len(subjects),
               'expected_subjects': len(plan['subject_ids']), 'seeds_per_subject': len(plan['seeds']),
               'completed_fits': sum(key[1] == attention for key in cells)}
        for metric in METRICS:
            values = [subject[f'test_{metric}_mean'] for subject in subjects]
            valid = complete and all(value is not None for value in values)
            row[f'test_{metric}_mean'] = statistics.mean(values) if valid else None
            row[f'test_{metric}_between_subject_sd'] = statistics.stdev(values) if valid and len(values) > 1 else None
        aggregate.append(row)
    write_csv(report / 'seed_metrics.csv', seeds,
              ['dataset', 'model', 'subject_id', 'attention', 'seed', 'fit_id', 'split_id',
               'dataset_fingerprint', 'best_checkpoint_epoch'] + [f'test_{metric}' for metric in METRICS])
    write_csv(report / 'subject_metrics.csv', subject_rows,
              ['subject_id', 'attention', 'status', 'completed_seeds', 'expected_seeds'] +
              [f'test_{metric}_{suffix}' for metric in METRICS for suffix in ('mean', 'seed_sd')])
    write_csv(report / 'cohort_metrics.csv', aggregate,
              ['dataset', 'model', 'attention', 'status', 'completed_subjects', 'expected_subjects',
               'seeds_per_subject', 'completed_fits'] +
              [f'test_{metric}_{suffix}' for metric in METRICS for suffix in ('mean', 'between_subject_sd')])
    paired = paired_statistics(subject_rows, plan['attentions'])
    write_csv(report / 'paired_statistics.csv', paired,
              ['reference', 'baseline', 'metric', 'n_subjects', 'difference_mean', 'ci95_low', 'ci95_high',
               'p_value', 'p_value_holm', 'status', 'reason', 'test', 'interval', 'unit', 'scipy_version'])
    write_json(report / 'status.json', {'status': status, 'expected_fits': plan['expected_fits'],
               'completed_fits': len(records), 'failures': failures,
               'graph_exports_completed': sum(row.get('graph_export_status') == 'completed' for row in records),
               'requested_subjects': plan['subject_ids'], 'requested_seeds': plan['seeds'],
               'summary_unit': 'seeds within subject; then equally weighted subject means',
               'holm_family': 'all planned AGFL-baseline comparisons across accuracy, macro F1 and ROC-AUC',
               'holm_family_size': len(paired),
               'holm_family_complete': all(row['status'] == 'complete' for row in paired),
               'paired_statistics_status': 'pending' if any(row['status'] != 'complete' for row in paired) else 'complete'})
    return aggregate


def base_configuration(args):
    from attentions import ATTENTION_DEFAULTS
    from model_mctgnet import MODEL_DEFAULTS, resolved_model_options
    subjects = selected_subjects(args.subjects, args.dataset)
    cohort = getattr(args, 'cohort', 'all')
    if cohort == 'article':
        subjects = [subject for subject in subjects if subject not in ARTICLE_EXCLUDED[args.dataset]]
        if not subjects:
            raise ValueError('No requested subjects remain in the article cohort')
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds)
            or any(type(seed) is not int or seed < 0 or seed >= 2**32 for seed in args.seeds)):
        raise ValueError('Seeds must be unique integers in 0..2**32-1')
    if len(set(args.attentions)) != len(args.attentions):
        raise ValueError('Attention names must be unique')
    for name in ('epochs', 'batch_size', 'threads', 'heads', 'spatial_chunk_size'):
        positive(name, getattr(args, name), integer=True)
    for name in ('patience', 'min_epochs', 'warmup_epochs', 'order', 'recombine_segments'):
        positive(name, getattr(args, name), integer=True, zero=True)
    for name in ('learning_rate', 'gradient_clip', 'spatial_scale'):
        positive(name, getattr(args, name))
    positive('weight_decay', args.weight_decay, zero=True)
    if not 0 < args.validation_fraction < 1 or not 0 <= args.recombine_probability <= 1:
        raise ValueError('Validation fraction must be in (0,1); recombination probability in [0,1]')
    if args.scheduler == 'plateau':
        positive('lr-patience', args.lr_patience, integer=True)
        positive('min-learning-rate', args.min_learning_rate)
        if not 0 < args.lr_factor < 1 or args.min_learning_rate >= args.learning_rate:
            raise ValueError('Require 0 < lr-factor < 1 and min-learning-rate < learning-rate')
        if args.patience and args.lr_patience >= args.patience:
            raise ValueError('lr-patience must be shorter than early-stopping patience')
    if args.min_epochs > args.epochs and args.epochs >= 25:
        raise ValueError('min-epochs cannot exceed epochs')
    if args.top_k == 'scheduled':
        top_k = 'scheduled'
    else:
        top_k = int(args.top_k) if args.top_k.isdigit() else float(args.top_k)
        positive('top-k', top_k)
        if isinstance(top_k, float) and top_k > 1:
            raise ValueError('Fractional --top-k must lie in (0,1]; use an integer for a count')
    data = {'data_dir': str(Path(args.data_dir).expanduser().resolve()), 'crop_start': args.crop_start,
            'crop_end': args.crop_end, 'sampling_rate': 250.,
            'bandpass': None if args.no_filter else args.bandpass,
            'reference': args.reference, 'artifact_policy': args.artifact_policy,
            'openbmi_phases': args.openbmi_phases}
    # Validate public preprocessing before opening any recording.
    if args.dataset == 'bci_iv2a':
        from data_bci_iv2a import _settings
    else:
        from data_openbmi import _settings
    _settings(data)
    model_options = copy.deepcopy(MODEL_DEFAULTS)
    model_options.update(spatial_scale=args.spatial_scale, attention_chunk_size=args.spatial_chunk_size)
    model_options = resolved_model_options(model_options)
    training = {'epochs': args.epochs, 'batch_size': args.batch_size, 'optimizer': args.optimizer,
                'learning_rate': args.learning_rate, 'weight_decay': args.weight_decay,
                'scheduler': args.scheduler, 'warmup_epochs': args.warmup_epochs,
                'early_stopping_patience': args.patience,
                'early_stopping_min_epochs': min(args.min_epochs, args.epochs),
                'gradient_clip': args.gradient_clip, 'save_checkpoints': not args.no_checkpoints,
                'checkpoint_criterion': 'loss', 'checkpoint_tiebreaker': 'none', 'amp': False,
                'num_workers': 0, 'recombine_segments': args.recombine_segments,
                'recombine_probability': args.recombine_probability}
    if args.scheduler == 'plateau':
        training.update(lr_patience=args.lr_patience, lr_factor=args.lr_factor,
                        min_learning_rate=args.min_learning_rate)
    if args.recombine_mode == 'training_pool':
        positive('recombine-multiplier', args.recombine_multiplier, integer=True)
        if args.recombine_segments < 2 or args.recombine_probability != 1:
            raise ValueError('training_pool requires >=2 segments and --recombine-probability 1')
        training.update(recombine_mode='training_pool', recombine_multiplier=args.recombine_multiplier,
                        augmentation_donors='fitting partition only; all channels copied together',
                        augmentation_segments='integer boundaries cover entire crop without padding',
                        augmentation_microbatch_size=args.batch_size)
    samples = round((args.crop_end - args.crop_start) * 250)
    if samples // model_options['pool_sizes'][0] // model_options['pool_sizes'][1] < 2:
        raise ValueError('Crop must retain at least two pooled temporal bins (128 samples with default pools)')
    if model_options['f1'] * len(model_options['kernel_sizes']) % args.heads:
        raise ValueError('Selected attention heads must divide the spatial feature width')
    if args.recombine_segments:
        if not 2 <= args.recombine_segments <= samples:
            raise ValueError('recombine-segments must be between 2 and the crop sample count')
        if args.recombine_mode == 'minibatch' and samples % args.recombine_segments:
            raise ValueError('Minibatch recombination requires segments to divide the crop; training_pool supports uneven lengths')
    source = source_manifest()
    attention_defaults = {name: copy.deepcopy(ATTENTION_DEFAULTS[name]) for name in args.attentions}
    if 'agfl' in attention_defaults:
        for key in ('graph_mode', 'riemann_scope', 'landmarks', 'covariance_shrinkage', 'covariance_epsilon'):
            attention_defaults['agfl'][key] = getattr(args, key, ATTENTION_DEFAULTS['agfl'][key])
        from attentions.agfl import _validate
        _validate(model_options['f1'] * len(model_options['kernel_sizes']), args.heads, attention_defaults['agfl'])
    if 'nystromformer' in attention_defaults:
        positive('landmarks', getattr(args, 'landmarks', 8), integer=True)
        attention_defaults['nystromformer']['landmarks'] = getattr(args, 'landmarks', 8)
    plan = {'schema_version': 3, 'pipeline': 'mctgnet-spatial-v1', 'dataset': args.dataset,
            'model': args.model, 'subjects': subjects,
            'subject_ids': [f"{'A' if args.dataset == 'bci_iv2a' else 'S'}{subject:02d}" for subject in subjects],
            'attentions': args.attentions, 'seeds': args.seeds,
            'expected_fits': len(subjects) * len(args.attentions) * len(args.seeds),
            'output_dir': str(Path(args.output_dir).expanduser().resolve()),
            'device': resolve_device(args.device), 'threads': args.threads, 'deterministic': True,
            'source': source, 'environment': environment(), 'data': data,
            'model_options': model_options, 'training': training,
            'split': {'protocol': 'session', 'validation_within_train': args.validation_fraction},
            'exports': sorted(set(args.exports) | {'metrics', 'predictions'}),
            'graph_partition': args.partition,
            'comparison_options': {'heads': args.heads, 'K': args.order, 'top_k': top_k},
            'attention_defaults': attention_defaults,
            'cohort': {'name': cohort, 'excluded': ARTICLE_EXCLUDED[args.dataset] if cohort == 'article' else [],
                       'origin': 'frozen historical article performance-defined cohort' if cohort == 'article' else 'requested subjects'},
            'cohort_scope': 'all subjects' if len(subjects) == (9 if args.dataset == 'bci_iv2a' else 54) else 'declared subset'}
    return plan


def load_bundle(dataset, data, subject):
    if dataset == 'bci_iv2a':
        from data_bci_iv2a import load_subject
    else:
        from data_openbmi import load_subject
    return load_subject(data['data_dir'], subject, data)


def fit_configuration(plan, bundle, subject, seed, attention, split, fingerprint):
    attention_options = copy.deepcopy(plan['attention_defaults'][attention])
    attention_options['heads'] = plan['comparison_options']['heads']
    if attention == 'agfl':
        attention_options.update(K=plan['comparison_options']['K'], top_k=plan['comparison_options']['top_k'])
    config = {key: copy.deepcopy(plan[key]) for key in ('dataset', 'model', 'device', 'threads',
               'deterministic', 'source', 'environment', 'data', 'model_options', 'training', 'split',
               'exports', 'graph_partition')}
    config.update(schema_version=3, model_variant='eeg', attention=attention,
                  attention_options=attention_options, subject=subject,
                  subject_id=bundle['metadata']['subject_id'], seed=seed, seeds=[seed],
                  dataset_fingerprint=fingerprint, split_id=split['split_id'],
                  data_sources=copy.deepcopy(bundle['sources']), dataset_metadata=copy.deepcopy(bundle['metadata']))
    scientific = {key: config[key] for key in ('dataset', 'model', 'subject_id', 'seed', 'attention',
                   'attention_options', 'model_options', 'training', 'split_id', 'dataset_fingerprint',
                   'source', 'deterministic', 'threads', 'device')}
    scientific['package_versions'] = config['environment']['package_versions']
    scientific['source'] = {'sha256': config['source']['sha256']}
    config['fit_id'] = stable_hash(scientific)
    # Checkpoint and JSON replay must see identical types (including defaults
    # such as kernel tuples), not tuple/list variants of the same configuration.
    return json_value(config)


def reusable_result(report, artifact, config):
    path = report / 'result.json'
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    previous = json.loads((report / 'config.json').read_text())
    if result.get('fit_id') != config['fit_id'] or previous.get('fit_id') != config['fit_id']:
        raise ValueError('Resume refused: saved run uses different source/data/split/settings. '
                         'Use a new output folder or relaunch without --resume to overwrite this fit.')
    if result.get('status') != 'completed' or not (report / 'predictions.npz').is_file():
        return None
    if config['training']['save_checkpoints'] and not (artifact / 'checkpoint.pt').is_file():
        return None
    if (result.get('split_id') != config['split_id']
            or result.get('dataset_fingerprint') != config['dataset_fingerprint']
            or result.get('source_sha256') != config['source']['sha256']):
        raise ValueError('Saved result provenance differs from the requested fit')
    for metric in METRICS:
        value = result['test'][metric]
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('Saved result contains an invalid metric')
    return result


def graphs_available(report, result, partition):
    path = report / 'diagnostics' / 'manifest.json'
    if not path.is_file() or not (path.parent / 'graphs.npz').is_file():
        return False
    metadata = json.loads(path.read_text())
    return (metadata.get('fit_id') == result['fit_id'] and metadata.get('partition') == partition
            and metadata.get('state_sha256_before') == result['model_state_sha256']
            and metadata.get('state_sha256_after') == result['model_state_sha256'])


def run_experiment(args):
    plan = base_configuration(args)
    print(f"{plan['dataset']}/{plan['model']} attentions={plan['attentions']} "
          f"subjects={plan['subjects']} seeds={plan['seeds']} fits={plan['expected_fits']} "
          f"device={plan['device']} output={plan['output_dir']}", flush=True)
    if args.dry_run:
        print(json.dumps(json_value(plan), indent=2, sort_keys=True))
        return 0
    root, records, failures, common_hashes = Path(plan['output_dir']), [], [], {}
    with session_lock(root):
        initialize_session(root)
        previous_plan_path = root / 'report' / 'plan.json'
        assert_output_path(root, previous_plan_path)
        if previous_plan_path.exists():
            previous_plan = json.loads(previous_plan_path.read_text())
            for key in ('pipeline', 'dataset', 'model', 'subject_ids', 'attentions', 'seeds'):
                previous, current = previous_plan.get(key), plan[key]
                if isinstance(current, list) and previous is not None:
                    previous, current = sorted(previous), sorted(current)
                if previous != current:
                    raise ValueError('Use a new output folder when changing dataset/model/cohort/attentions/seeds; '
                                     'the existing session and its scope will be preserved')
            saved_plan = root / 'artifacts' / 'plans' / (stable_hash(previous_plan) + '.json')
            assert_output_path(root, saved_plan)
            write_json(saved_plan, previous_plan)
        elif (root / 'report' / 'runs').exists():
            raise ValueError('This folder contains another pipeline or an unrecognized report; use a new output folder')
        write_json(root / 'report' / 'plan.json', plan)
        source_dir = root / 'artifacts' / 'source' / plan['source']['snapshot_sha256']
        assert_output_path(root, source_dir)
        for relative in PUBLIC_SOURCES + PUBLIC_SUPPORT_FILES:
            destination = source_dir / relative
            assert_output_path(root, destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(__file__).resolve().parent / relative, destination)
            expected = plan['source']['files'].get(relative, plan['source']['support_files'].get(relative))
            if hashlib.sha256(destination.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Source changed while creating the experiment snapshot')
        update_tables(root, plan, records, failures, 'running')
        try:
            for subject in plan['subjects']:
                try:
                    bundle = load_bundle(plan['dataset'], plan['data'], subject)
                    fingerprint = dataset_fingerprint(bundle)
                except Exception as error:
                    failures.append({'stage': 'data', 'subject': subject, 'error': str(error)})
                    write_json(root / 'report' / f'data_failure_subject_{subject}.json',
                               {'error': str(error), 'traceback': traceback.format_exc()})
                    update_tables(root, plan, records, failures, 'running')
                    print(f'Subject {subject}: {error}', file=sys.stderr, flush=True)
                    continue
                for seed in plan['seeds']:
                    try:
                        indices, split = split_subject(bundle, seed, plan['split']['validation_within_train'])
                    except Exception as error:
                        failure = {'stage': 'split', 'subject': subject, 'seed': seed, 'error': str(error)}
                        failures.append(failure)
                        write_json(root / 'report' / f'split_failure_subject_{subject}_seed_{seed}.json', failure)
                        update_tables(root, plan, records, failures, 'running')
                        continue
                    for attention in plan['attentions']:
                        if source_manifest()['sha256'] != plan['source']['sha256']:
                            raise RuntimeError('Public source changed during the experiment; stopping to preserve provenance')
                        config = fit_configuration(plan, bundle, subject, seed, attention, split, fingerprint)
                        report, artifact = run_paths(root, config)
                        print(f"Fit {len(records) + 1}/{plan['expected_fits']}: "
                              f"{config['subject_id']}/{attention}/seed_{seed}", flush=True)
                        if args.resume:
                            result = reusable_result(report, artifact, config)
                            if result is not None:
                                common_key = subject, seed
                                common_hash = result['initial_common_state_sha256']
                                if common_hash != common_hashes.setdefault(common_key, common_hash):
                                    raise ValueError('Resumed arms have different initial common-backbone tensors')
                                if 'graphs' in config['exports']:
                                    try:
                                        if not graphs_available(report, result, config['graph_partition']):
                                            original = json.loads((report / 'config.json').read_text())
                                            replay_checkpoint(original, bundle, report, artifact,
                                                device=config['device'], batch_size=config['training']['batch_size'],
                                                graphs=True, partition=config['graph_partition'], current_source=plan['source'])
                                        result['graph_export_status'] = 'completed'
                                        result.pop('graph_export_error', None)
                                    except Exception as error:
                                        result['graph_export_status'] = 'failed'
                                        result['graph_export_error'] = str(error)
                                        failures.append({'stage': 'graphs', 'subject': subject, 'seed': seed,
                                                         'attention': attention, 'error': str(error)})
                                    write_json(report / 'result.json', result)
                                records.append(result)
                                update_tables(root, plan, records, failures, 'running')
                                continue
                        for directory in (report, artifact):
                            assert_output_path(root, directory)
                            if directory.exists():
                                shutil.rmtree(directory)
                            directory.mkdir(parents=True)
                        write_json(report / 'config.json', config)
                        write_json(report / 'split.json', split)
                        try:
                            result = run_training(config, bundle, indices, split, report, artifact,
                                                  expected_common_hash=common_hashes.get((subject, seed)))
                            common_hashes.setdefault((subject, seed), result['initial_common_state_sha256'])
                            records.append(result)
                            if result.get('graph_export_status') == 'failed':
                                failures.append({'stage': 'graphs', 'subject': subject, 'seed': seed,
                                                 'attention': attention, 'error': result['graph_export_error']})
                            print(f"Selected epoch {result['best_checkpoint_epoch']}; "
                                  f"test accuracy {result['test']['accuracy']:.2%}", flush=True)
                        except Exception as error:
                            failure = {'stage': 'training', 'subject': subject, 'seed': seed,
                                       'attention': attention, 'error': str(error), 'fit_id': config['fit_id']}
                            failures.append(failure)
                            write_json(report / 'failure.json', {**failure, 'traceback': traceback.format_exc()})
                            print(str(error), file=sys.stderr, flush=True)
                        update_tables(root, plan, records, failures, 'running')
                del bundle
        except BaseException as error:
            failures.append({'stage': 'orchestration', 'error': str(error), 'type': type(error).__name__})
            write_json(root / 'report' / 'session_failure.json',
                       {'error': str(error), 'type': type(error).__name__, 'traceback': traceback.format_exc()})
            update_tables(root, plan, records, failures,
                          'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed')
            raise
        complete = len(records) == plan['expected_fits'] and not failures
        tables = update_tables(root, plan, records, failures, 'complete' if complete else 'partial')
        for row in tables:
            accuracy, sd = row['test_accuracy_mean'], row['test_accuracy_between_subject_sd']
            text = ('Pending' if accuracy is None else f'{accuracy:.2%}' +
                    (f' +/- {100 * sd:.2f} pp' if sd is not None else ''))
            print(f"{row['attention']}: {text} ({row['completed_subjects']}/{row['expected_subjects']} subjects)")
        return 0 if complete else 1


def evaluate_experiment(args):
    root = Path(args.directory).expanduser().resolve()
    if root.name in ('report', 'artifacts'):
        raise ValueError('Pass the complete experiment folder, not report/ or artifacts/')
    plan = json.loads((root / 'report' / 'plan.json').read_text())
    subjects = selected_subjects(args.subjects, plan['dataset']) if args.subjects else plan['subjects']
    attentions = args.attentions or plan['attentions']
    seeds = args.seeds if args.seeds is not None else plan['seeds']
    if (not set(subjects) <= set(plan['subjects']) or not set(attentions) <= set(plan['attentions'])
            or not set(seeds) <= set(plan['seeds']) or len(set(seeds)) != len(seeds)
            or len(set(attentions)) != len(attentions)):
        raise ValueError('Evaluation selections must be unique subsets of the recorded plan')
    device, source, failures, completed = resolve_device(args.device), source_manifest(), [], 0
    positive('batch-size', args.batch_size, integer=True)
    with session_lock(root):
        for subject in subjects:
            data = copy.deepcopy(plan['data'])
            if args.data_dir:
                data['data_dir'] = args.data_dir
            try:
                bundle = load_bundle(plan['dataset'], data, subject)
            except Exception as error:
                failures.append({'stage': 'data', 'subject': subject, 'error': str(error)})
                print(str(error), file=sys.stderr, flush=True)
                continue
            for seed in seeds:
                for attention in attentions:
                    key = {'dataset': plan['dataset'], 'model': plan['model'], 'attention': attention,
                           'subject_id': f"{'A' if plan['dataset'] == 'bci_iv2a' else 'S'}{subject:02d}", 'seed': seed}
                    report, artifact = run_paths(root, key)
                    try:
                        config = json.loads((report / 'config.json').read_text())
                        replay_checkpoint(config, bundle, report, artifact, device=device,
                                          batch_size=args.batch_size, graphs=args.command == 'export',
                                          partition=args.partition, current_source=source,
                                          allow_source_change=args.allow_source_change)
                        if args.command == 'export' and (report / 'result.json').is_file():
                            result = json.loads((report / 'result.json').read_text())
                            result['graph_export_status'] = 'completed'
                            result.pop('graph_export_error', None)
                            write_json(report / 'result.json', result)
                        completed += 1
                        print(f"Replayed {key['subject_id']}/{attention}/seed_{seed}", flush=True)
                    except Exception as error:
                        failures.append({**key, 'error': str(error)})
                        print(str(error), file=sys.stderr, flush=True)
            del bundle
        write_json(root / 'report' / (args.command + '_status.json'),
                   {'completed': completed, 'expected': len(subjects) * len(seeds) * len(attentions),
                    'failures': failures, 'source': source, 'training': False})
    return 1 if failures else 0
