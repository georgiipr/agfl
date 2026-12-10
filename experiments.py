"""Persistent multi-device study queue and dependency-free SVG reporting.

The full-cohort study uses 4–38 Hz, 0.5–4 seconds and seeds zero and one.
Combined AGFL retains the graph choices from the preceding validation study.
Each worker is a separate process; completed fits survive errors and restarts.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

from handlers import (PUBLIC_SOURCES, PUBLIC_SUPPORT_FILES, environment,
                      paired_statistics, positive, resolve_device, selected_subjects,
                      session_lock, source_manifest, write_csv)
from trainer import stable_hash, write_json


CONDITIONS = {
    'B3_4-38Hz_0.5-4s': ([4., 38.], .5),
}
VARIANTS = {
    'original': ('direct', 'none'),
    'riemann_zero': ('direct', 'zero'),
    'projected': ('projected', 'none'),
    'landmark': ('landmark', 'none'),
}
REFERENCE_METHODS = ['mha']
CLASSICAL_METHODS = ['csp_lda', 'riemann_ts_lr']
STUDY_METHODS = ['agfl_combined', 'mha', 'csp_lda']
COMBINED_GRAPHS = {'bci_iv2a': 'landmark', 'openbmi': 'projected'}
COMBINED_ORIGIN = {
    'source_sha256': '0a9f264463c112be210a90788e8cd774eaa39097e5455a7e0b8f6651efbf4ce4',
    'condition': 'B2_8-30Hz_0.5-4s', 'seed': 0, 'partition': 'validation',
    'cohort_sizes': {'bci_iv2a': 6, 'openbmi': 35},
    'validation_accuracy': {
        'bci_iv2a': {'landmark': .7241379310344828, 'projected': .7212643678160919},
        'openbmi': {'landmark': .7671428571428571, 'projected': .7728571428571428}},
}
TRAINING_RECIPE = {
    'scheduler': 'plateau', 'lr_patience': 10, 'lr_factor': .5, 'min_learning_rate': .00001,
    'recombine_mode': 'training_pool', 'recombine_segments': 8,
    'recombine_multiplier': 2, 'recombine_probability': 1.,
    'donors': 'fitting partition only; originals retained; same-class, same-offset, all-channel segments',
    'microbatches': 'GPU forward capped at batch_size; weighted gradient accumulation; microbatch batch normalization',
}
ROOT = Path(__file__).resolve().parent


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_files(value):
    if isinstance(value, dict):
        return [path for child in value.values() for path in source_files(child)]
    return [] if value is None else [Path(value)]


def admit_data(datasets):
    """Validate required filenames and hash every subject in the declared plan."""
    manifest = {}
    for dataset, options in datasets.items():
        if dataset == 'bci_iv2a':
            from data_bci_iv2a import find_subject_files
        else:
            from data_openbmi import find_subject_files
        for subject in options['subjects']:
            for path in source_files(find_subject_files(options['data_dir'], subject)):
                print(f'Checking input {path.name}', flush=True)
                manifest[str(path)] = {'sha256': file_hash(path), 'bytes': path.stat().st_size}
    return manifest


def build_plan(args):
    datasets = {}
    for dataset, directory in [('bci_iv2a', args.bci_dir), ('openbmi', args.openbmi_dir)]:
        if directory:
            datasets[dataset] = {'data_dir': str(Path(directory).expanduser().resolve()),
                                 'subjects': selected_subjects(['all'], dataset),
                                 'excluded': []}
    if not datasets:
        raise ValueError('Supply --bci-dir, --openbmi-dir, or both')
    if args.seeds != [0, 1]:
        raise ValueError('This fixed study requires --seeds 0 1; custom comparisons use the run command')
    for key in ('epochs', 'batch_size', 'threads'):
        positive(key, getattr(args, key), integer=True)
    positive('retries', args.retries, integer=True, zero=True)
    workers = worker_devices(args)
    return {'schema_version': 4, 'protocol': 'full-cohort-three-methods-two-seeds-v3',
            'datasets': datasets, 'seeds': args.seeds, 'methods': STUDY_METHODS,
            'development_seed': args.seeds[0], 'conditions': CONDITIONS, 'variants': VARIANTS,
            'epochs': args.epochs, 'batch_size': args.batch_size, 'threads': args.threads,
            'device': 'cuda:0' if workers[0]['uuid'] else 'cpu', 'workers': workers,
            'source': source_manifest(), 'environment': environment(),
            'selection': 'fixed preprocessing and historical validation-selected graph per dataset; covariance scope fixed at zero; no extra selection fits',
            'combined_graphs': COMBINED_GRAPHS, 'combined_origin': COMBINED_ORIGIN,
            'training_recipe': TRAINING_RECIPE,
            'cohort_origin': 'all dataset subjects; no performance-based exclusions',
            'classical_recipe': 'new matched implementation; supplied nine-subject aggregate scores are external references',
            'development_note': 'Two seeds averaged within each subject; graph choices frozen before this study from the preceding validation experiment.'}


def worker_devices(args):
    """Bind workers by UUID so restarting a fit on another GPU retains its identity."""
    requested = args.devices or [args.device]
    if requested == ['auto']:
        count = min(2, torch.cuda.device_count())
        if not torch.cuda.is_available() or not count:
            raise ValueError('Automatic study launch requires at least one available CUDA GPU')
        requested = [f'cuda:{index}' for index in range(count)]
    devices = [resolve_device(value) for value in requested]
    if len(devices) > 2:
        raise ValueError('This study supports at most two GPU workers')
    if 'cpu' in devices and len(devices) != 1:
        raise ValueError('Use either one CPU worker or a list of CUDA devices')
    workers = []
    for device in devices:
        if device == 'cpu':
            workers.append({'device': 'cpu', 'uuid': None, 'name': 'CPU'})
        else:
            index = torch.device(device).index or 0
            properties = torch.cuda.get_device_properties(index)
            identifier = str(properties.uuid)
            if not identifier.startswith('GPU-'):
                identifier = 'GPU-' + identifier
            workers.append({'device': f'cuda:{index}', 'uuid': identifier, 'name': properties.name})
    if len({worker['uuid'] for worker in workers}) != len(workers):
        raise ValueError('Each worker must use a different physical device')
    return workers


def job_spec(root, plan, dataset, condition, variant, seed, stage, subject, modes=None):
    kind = 'classical' if variant == 'classical' else 'neural'
    attentions = REFERENCE_METHODS if variant == 'references' else ['agfl']
    graph, scope = modes or VARIANTS.get(variant, VARIANTS['original'])
    subject_id = f"{'A' if dataset == 'bci_iv2a' else 'S'}{subject:02d}"
    identifier = f'{dataset}/{condition}/{variant}/{subject_id}/seed_{seed}'
    folder = root / 'artifacts' / 'jobs' / identifier
    band, start = plan['conditions'][condition]
    data = {'data_dir': plan['datasets'][dataset]['data_dir'], 'crop_start': start,
            'crop_end': 4., 'sampling_rate': 250., 'bandpass': band,
            'reference': 'none', 'artifact_policy': 'include', 'openbmi_phases': 'both'}
    return {'id': identifier, 'kind': kind, 'dataset': dataset, 'condition': condition,
            'variant': variant, 'seed': seed, 'stage': stage,
            'subjects': [subject], 'data': data,
            'attentions': attentions, 'methods': ['csp_lda'] if kind == 'classical' else attentions,
            'graph_mode': graph, 'riemann_scope': scope,
            'output_dir': str(folder), 'source': plan['source'], 'environment': plan['environment'],
            'threads': plan['threads']}


def command_for(job, plan, job_path):
    if job['kind'] == 'classical':
        return [sys.executable, '-u', str(ROOT / 'baselines.py'), str(job_path)]
    command = [sys.executable, '-u', str(ROOT / 'main.py'), 'run',
               '--dataset', job['dataset'], '--data-dir', job['data']['data_dir'],
               '--output-dir', job['output_dir'], '--cohort', 'all',
               '--subjects', *map(str, job['subjects']), '--attentions', *job['attentions'],
               '--seeds', str(job['seed']), '--device', plan['device'],
               '--epochs', str(plan['epochs']), '--batch-size', str(plan['batch_size']),
               '--threads', str(plan['threads']), '--bandpass', *map(str, job['data']['bandpass']),
               '--crop-start', str(job['data']['crop_start']), '--crop-end', '4',
               '--graph-mode', job['graph_mode'], '--riemann-scope', job['riemann_scope'], '--resume']
    recipe = plan.get('training_recipe')
    if recipe:
        for key in ('scheduler', 'lr_patience', 'lr_factor', 'min_learning_rate',
                    'recombine_mode', 'recombine_segments', 'recombine_multiplier', 'recombine_probability'):
            command.extend(['--' + key.replace('_', '-'), str(recipe[key])])
        command.extend(['--warmup-epochs', '0'])
    return command


def synchronize_report(root, job):
    source = Path(job['output_dir']) / 'report'
    destination = root / 'report' / 'jobs' / job['id']
    if not source.exists():
        return
    # A restarted fit may have removed an incomplete result. Its mirrored copy
    # must disappear too, otherwise a partial report could display stale scores.
    for target in destination.rglob('*'):
        if target.is_file() and not (source / target.relative_to(destination)).is_file():
            target.unlink()
    for path in source.rglob('*'):
        if path.is_file() and not path.name.endswith('.tmp'):
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name('.' + target.name + '.link')
            if temporary.exists():
                temporary.unlink()
            try:
                os.link(path, temporary)
            except FileNotFoundError:
                continue  # An interrupted-fit cleanup can race a live report scan.
            except OSError:
                try:
                    shutil.copy2(path, temporary)
                except FileNotFoundError:
                    continue
            os.replace(temporary, target)


def result_files(job):
    return sorted((Path(job['output_dir']) / 'report' / 'runs').rglob('result.json'))


def read_results(job, root=None):
    if root is None:
        paths = result_files(job)
    else:
        # Downloading report/ alone is sufficient for rebuilding figures.
        directory = root / 'report' / 'jobs' / job['id'] / 'runs'
        paths = sorted(directory.rglob('result.json'))
    return [json.loads(path.read_text()) for path in paths]


def expected_fits(job):
    return len(job['subjects']) * (len(job.get('methods', CLASSICAL_METHODS)) if job['kind'] == 'classical' else len(job['attentions']))


def seal_job(job, diagnostics=False):
    folder = Path(job['output_dir'])
    results = read_results(job)
    if len(results) != expected_fits(job) or any(record.get('status') != 'completed' for record in results):
        raise ValueError('Worker exited without every expected completed fit')
    prefix = 'A' if job['dataset'] == 'bci_iv2a' else 'S'
    methods = job.get('methods', CLASSICAL_METHODS) if job['kind'] == 'classical' else job['attentions']
    expected = {(f'{prefix}{subject:02d}', method, job['seed']) for subject in job['subjects'] for method in methods}
    identities = {(row['subject_id'], row.get('method', row.get('attention')), row['seed']) for row in results}
    if identities != expected or any(row['source_sha256'] != job['source']['sha256'] for row in results):
        raise ValueError('Worker results differ from the declared identities or source')
    files = list((folder / 'report').rglob('*'))
    files += list((folder / 'artifacts' / 'runs').rglob('checkpoint.pt'))
    files += list((folder / 'artifacts').rglob('estimator.pkl'))
    if diagnostics:
        manifests = list((folder / 'report' / 'runs').rglob('manifest.json'))
        if len(manifests) != expected_fits(job):
            raise ValueError('Diagnostic export is incomplete')
    sealed = {}
    for path in files:
        if (not path.is_file() or path.name.endswith('.tmp') or path.name in
                ('status.json', 'export_status.json', 'evaluate_status.json', 'session_layout.json')):
            continue
        relative = path.relative_to(folder)
        if not diagnostics and ('diagnostics' in relative.parts or path.name == 'evaluation.json'):
            continue
        if not diagnostics and path.name == 'result.json':
            # Inference may update only graph status. Preserve the accuracy,
            # predictions and checkpoint seal across interrupted diagnostic jobs.
            value = json.loads(path.read_text())
            for key in ('graph_export_status', 'graph_export_error'):
                value.pop(key, None)
            sealed[str(relative)] = {'training_result_sha256': stable_hash(value)}
        else:
            sealed[str(relative)] = file_hash(path)
    return sealed


def intact(job, seal):
    folder = Path(job['output_dir'])
    if not seal:
        return False
    try:
        for relative, digest in seal.items():
            path = folder / relative
            if isinstance(digest, dict):
                value = json.loads(path.read_text())
                for key in ('graph_export_status', 'graph_export_error'):
                    value.pop(key, None)
                if stable_hash(value) != digest['training_result_sha256']:
                    return False
            elif not path.is_file() or file_hash(path) != digest:
                return False
    except (OSError, ValueError, KeyError):
        return False
    return True


def save_queue(root, state, status='running'):
    state['status'] = status
    state['updated_unix'] = time.time()
    write_json(root / 'report' / 'queue.json', state)
    write_json(root / 'report' / 'status.json', {
        'status': status, 'completed_jobs': sum(job.get('status') == 'complete' for job in state['jobs'].values()),
        'queued_jobs': len(state['jobs']), 'running': state.get('running'),
        'failed_jobs': [key for key, job in state['jobs'].items() if job.get('status') == 'failed'],
        'startup': state.get('startup'), 'decisions': state['decisions']})


def prepare_job(root, state, job, diagnostics):
    key = job['id'] + ('/diagnostics' if diagnostics else '')
    entry = state['jobs'].setdefault(key, {'spec': job, 'status': 'pending', 'attempts': 0})
    before, after = dict(entry['spec']), dict(job)
    before.pop('stage'); after.pop('stage')
    if before != after:
        raise ValueError('Queue identity refers to different settings: ' + key)
    if entry['status'] == 'complete' and intact(job, entry.get('seal')):
        synchronize_report(root, job)
        return key, True
    if entry['status'] == 'complete' and not diagnostics:
        folder = Path(job['output_dir'])
        if folder.exists():
            archive = root / 'artifacts' / 'recovery' / f'{stable_hash(key)[:16]}-{time.time_ns()}'
            archive.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(archive)
            mirror = root / 'report' / 'jobs' / job['id']
            if mirror.exists():
                mirror.rename(archive / 'downloaded_report_copy')
        dependent = state['jobs'].get(job['id'] + '/diagnostics')
        if dependent:
            dependent.update(status='pending', seal={})
    entry.update(status='pending', seal={})
    if entry.get('last_launch') != state['launch_id']:
        entry.update(last_launch=state['launch_id'], attempts_this_launch=0)
    return key, False


def stop_process(process):
    if process.poll() is not None:
        return
    try:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            if os.name == 'posix':
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.wait()


def confirm_first_fit(root, state, active):
    """Only a newly committed real training result can establish worker readiness."""
    startup = state.get('startup')
    worker = active['worker']
    if not startup or not worker or active['diagnostics']:
        return
    identifier = worker['uuid'] or 'cpu'
    if identifier in startup['first_fits']:
        return
    job = active['job']
    for path in result_files(job):
        try:
            if path.stat().st_mtime_ns < active['started_ns']:
                continue  # Never treat a reused old result as a fresh successful fit.
            row = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        relative = path.parent.relative_to(Path(job['output_dir']) / 'report')
        checkpoint = Path(job['output_dir']) / 'artifacts' / relative / 'checkpoint.pt'
        if (row.get('status') != 'completed' or row.get('source_sha256') != job['source']['sha256']
                or not checkpoint.is_file() or not (path.parent / 'predictions.npz').is_file()
                or not math.isfinite(row['test']['accuracy']) or not math.isfinite(row['validation']['accuracy'])):
            continue
        if worker['uuid'] and row.get('compute_device', {}).get('uuid') != worker['uuid']:
            raise RuntimeError('Completed fit does not identify its assigned GPU: ' + str(path))
        startup['first_fits'][identifier] = {'job': job['id'], 'subject': row['subject_id'],
            'attention': row['attention'], 'seed': row['seed'], 'fit_id': row['fit_id'],
            'completed_unix': time.time(), 'result': str(path), 'device': worker}
        print(f"FIRST FIT OK | {worker['device']} | {identifier} | {row['subject_id']}/{row['attention']}", flush=True)
        if all(key in startup['first_fits'] for key in startup['required_devices']):
            startup['status'] = 'ready'
            print('STARTUP VERIFIED: every requested GPU completed a new training fit. Study is ongoing.', flush=True)
        write_json(root / 'report' / 'startup.json', startup)
        break


def execute_jobs(root, plan, state, jobs, retries, diagnostics=False):
    """One subprocess per GPU, plus one CPU baseline; only this thread mutates queue state."""
    pending, requested = [], []
    for job in jobs:
        key, done = prepare_job(root, state, job, diagnostics)
        requested.append(key)
        if not done:
            pending.append((key, job))
    workers = plan['workers']
    slots = list(range(len(workers))) + ['classical']
    active = {}
    last_refresh = 0.
    try:
        while pending or active:
            for slot in slots:
                if slot in active:
                    continue
                candidate = next((index for index, (_, job) in enumerate(pending)
                                  if (job['kind'] == 'classical') == (slot == 'classical')), None)
                if candidate is None:
                    continue
                key, job = pending.pop(candidate)
                entry = state['jobs'][key]
                if entry['attempts_this_launch'] >= retries + 1:
                    entry['status'] = 'failed'
                    continue
                if source_manifest()['sha256'] != plan['source']['sha256']:
                    raise RuntimeError('Source changed during the study; use a new output directory')
                worker = None if slot == 'classical' else workers[slot]
                environment_vars = dict(os.environ)
                environment_vars['CUDA_VISIBLE_DEVICES'] = worker['uuid'] if worker and worker['uuid'] else ''
                environment_vars.update(OMP_NUM_THREADS=str(plan['threads']),
                                        MKL_NUM_THREADS=str(plan['threads']), OPENBLAS_NUM_THREADS=str(plan['threads']))
                job_path = root / 'artifacts' / 'queue' / (stable_hash(key) + '.json')
                write_json(job_path, job)
                command = command_for(job, plan, job_path)
                if diagnostics:
                    command = [sys.executable, '-u', str(ROOT / 'main.py'), 'export', job['output_dir'],
                               '--device', plan['device'], '--partition', 'validation',
                               '--batch-size', str(plan['batch_size'])]
                log_path = root / 'report' / 'logs' / (key.replace('/', '__') + '.log')
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log = log_path.open('ab', buffering=0)
                log.write(('\n' + ' '.join(command) + '\n').encode())
                entry.update(status='running', attempts=entry['attempts'] + 1,
                             attempts_this_launch=entry['attempts_this_launch'] + 1,
                             worker=worker, log=str(log_path), started_unix=time.time())
                print(f"Study {job['stage']} | {key} | worker={worker or 'CPU baseline'} | log={log_path}", flush=True)
                try:
                    started_ns = time.time_ns()
                    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                               env=environment_vars, start_new_session=os.name == 'posix')
                except BaseException:
                    log.close()
                    entry['status'] = 'failed'
                    raise
                active[slot] = {'process': process, 'log': log, 'job': job, 'key': key, 'worker': worker,
                                'diagnostics': diagnostics, 'started_ns': started_ns}
            for slot, running in list(active.items()):
                key, job = running['key'], running['job']
                entry = state['jobs'][key]
                if state.get('startup', {}).get('status') == 'waiting':
                    failures = []
                    for path in (Path(job['output_dir']) / 'report').rglob('*failure*.json'):
                        try:
                            if path.stat().st_mtime_ns >= running['started_ns']:
                                failures.append(path)
                        except FileNotFoundError:
                            pass
                    if failures:
                        raise RuntimeError('Startup fit failed; stopped before declaring readiness: ' + str(failures[0]))
                confirm_first_fit(root, state, running)
                code = running['process'].poll()
                if code is None:
                    continue
                running['log'].close()
                del active[slot]
                if code == 130:
                    raise KeyboardInterrupt
                try:
                    if code:
                        raise RuntimeError(f"Worker exit code {code}; see {entry['log']}")
                    entry.update(status='complete', seal=seal_job(job, diagnostics), error=None)
                    if diagnostics:
                        state['jobs'][job['id']]['seal'] = seal_job(job)
                    print(f"Completed queue item: {key}", flush=True)
                except Exception as error:
                    entry.update(status='failed', error=str(error))
                    print(f'Queue item failed: {key}: {error}', file=sys.stderr, flush=True)
                    if entry['attempts_this_launch'] < retries + 1:
                        pending.append((key, job))
                synchronize_report(root, job)
                report_study(root, plan, state)
            state['running'] = [running['key'] for running in active.values()]
            if time.monotonic() - last_refresh >= 30 or not active:
                for running in active.values():
                    synchronize_report(root, running['job'])
                save_queue(root, state)
                last_refresh = time.monotonic()
            if active:
                time.sleep(1)
    except BaseException:
        for running in active.values():
            stop_process(running['process'])
            running['log'].close()
            state['jobs'][running['key']]['status'] = 'interrupted'
            synchronize_report(root, running['job'])
        raise
    finally:
        state['running'] = []
        save_queue(root, state)
    return all(state['jobs'][key]['status'] == 'complete' for key in requested)


def validation_score(job, methods=None):
    records = read_results(job)
    if len(records) != expected_fits(job):
        raise ValueError('Selection requires complete matched subject results')
    scores = [row['validation']['accuracy'] for row in records
              if methods is None or row.get('attention', row.get('method')) in methods]
    if not scores or not np.isfinite(scores).all():
        raise ValueError('Missing or invalid validation scores for selection')
    return float(np.mean(scores))


def freeze_decision(root, state, key, decision):
    previous = state['decisions'].get(key)
    if previous is not None and previous != decision:
        raise ValueError('Saved validation selection differs from current artifacts: ' + key)
    state['decisions'][key] = decision
    save_queue(root, state)


def collect_rows(root, state):
    rows, provenance = [], {}
    for key, entry in state['jobs'].items():
        if key.endswith('/diagnostics'):
            continue
        job = entry['spec']
        for result in read_results(job, root):
            method = result.get('method', result.get('attention'))
            if job['variant'] not in ('references', 'classical'):
                method = 'agfl_' + job['variant']
            row = {'dataset': job['dataset'], 'condition': job['condition'], 'method': method,
                   'subject_id': result['subject_id'], 'seed': result['seed'],
                   'fit_id': result['fit_id'], 'split_id': result['split_id'],
                   'dataset_fingerprint': result['dataset_fingerprint'],
                   'source_sha256': result['source_sha256'],
                   'initial_common_state_sha256': result.get('initial_common_state_sha256'),
                   'development_seed': result['seed'] == state['development_seed']}
            identity = job['dataset'], job['condition'], result['subject_id'], result['seed']
            paired = provenance.setdefault(identity, {})
            for field in ('split_id', 'dataset_fingerprint', 'source_sha256', 'initial_common_state_sha256'):
                if row[field] is not None and paired.setdefault(field, row[field]) != row[field]:
                    raise ValueError(f'Paired methods disagree on {field}: {identity}')
            for partition in ('validation', 'test'):
                for metric in ('accuracy', 'f1', 'roc_auc'):
                    row[partition + '_' + metric] = result[partition][metric]
            rows.append(row)
    return rows


def write_figure(path, rows, dataset):
    """Standalone SVG mean +/- between-subject SD; no plotting dependency."""
    selected = [row for row in rows if row['dataset'] == dataset and row['status'] == 'complete']
    width, height = 1120, 100 + len(selected) * 48
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="white"/>',
                '<g font-family="sans-serif" font-size="14" fill="#202a34">',
                f'<text x="20" y="25">{html.escape(dataset)} — test accuracy, mean ± between-subject SD</text>']
    if not selected:
        elements.append('<text x="20" y="60">Awaiting a complete subject/seed comparison.</text>')
    for tick in range(0, 101, 20):
        x = 560 + tick * 4.8
        elements += [f'<line x1="{x}" y1="45" x2="{x}" y2="{height-28}" stroke="#e2e5e9"/>',
                     f'<text x="{x-10}" y="{height-7}">{tick}%</text>']
    for index, row in enumerate(selected):
        y = 65 + index * 48
        mean, sd = row['mean_accuracy'], row['std_accuracy'] or 0.
        x, left, right = 560 + 480 * mean, 560 + 480 * max(0., mean - sd), 560 + 480 * min(1., mean + sd)
        label = html.escape(row['condition'] + ' / ' + row['method'])
        elements += [f'<text x="20" y="{y+5}">{label}</text>',
                     f'<text x="20" y="{y+21}" font-size="11" fill="#666">n={row["n_subjects"]}, {row["seeds_per_subject"]} seed(s); {row["phase"]}</text>',
                     f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="#266b99" stroke-width="2"/>',
                     f'<path d="M{left},{y-5}v10 M{right},{y-5}v10" stroke="#266b99"/>',
                     f'<circle cx="{x}" cy="{y}" r="4" fill="#266b99"/>']
    elements += ['</g></svg>']
    temporary = path.with_suffix('.svg.tmp')
    temporary.write_text('\n'.join(elements) + '\n')
    temporary.replace(path)


def report_study(root, plan, state):
    rows = collect_rows(root, state)
    columns = ['dataset', 'condition', 'method', 'subject_id', 'seed', 'fit_id', 'split_id',
               'dataset_fingerprint', 'source_sha256', 'initial_common_state_sha256', 'development_seed']
    columns += [partition + '_' + metric for partition in ('validation', 'test') for metric in ('accuracy', 'f1', 'roc_auc')]
    write_csv(root / 'report' / 'seed_metrics.csv', rows, columns)
    groups = {}
    for row in rows:
        groups.setdefault((row['dataset'], row['condition'], row['method']), []).append(row)
    summary, subject_rows, paired_rows = [], [], []
    for (dataset, condition, method), runs in sorted(groups.items()):
        chosen = state['decisions'].get(dataset + '/preprocessing', {}).get('condition')
        expected_seeds = plan['seeds'] if chosen == condition else [plan['development_seed']]
        expected_subjects = plan['datasets'][dataset]['subjects']
        prefix = 'A' if dataset == 'bci_iv2a' else 'S'
        valid_subjects = []
        for subject in expected_subjects:
            subject_id = f'{prefix}{subject:02d}'
            values = [row for row in runs if row['subject_id'] == subject_id and row['seed'] in expected_seeds]
            if len({row['seed'] for row in values}) != len(values):
                raise ValueError('Duplicate subject/seed/method results')
            complete = {row['seed'] for row in values} == set(expected_seeds)
            item = {'dataset': dataset, 'condition': condition, 'attention': method, 'subject_id': subject_id,
                    'status': 'complete' if complete else 'pending', 'completed_seeds': len(values),
                    'expected_seeds': len(expected_seeds)}
            for metric in ('accuracy', 'f1', 'roc_auc'):
                scores = [row['test_' + metric] for row in values]
                item['test_' + metric + '_mean'] = statistics.mean(scores) if complete and None not in scores else None
                item['test_' + metric + '_seed_sd'] = statistics.stdev(scores) if complete and len(scores) > 1 and None not in scores else None
            subject_rows.append(item)
            if complete:
                valid_subjects.append(item)
        complete = len(valid_subjects) == len(expected_subjects)
        item = {'dataset': dataset, 'condition': condition, 'method': method,
                'phase': ('two_seed_comparison' if plan.get('protocol') == 'full-cohort-three-methods-two-seeds-v3'
                          else 'single_seed_comparison' if plan.get('protocol') in
                          ('fixed-band-one-seed-v1', 'full-cohort-fixed-band-one-seed-v2')
                          else 'confirmation' if chosen == condition else 'preprocessing_development'),
                'status': 'complete' if complete else 'pending', 'n_subjects': len(valid_subjects),
                'expected_subjects': len(expected_subjects), 'seeds_per_subject': len(expected_seeds)}
        for metric in ('accuracy', 'f1', 'roc_auc'):
            scores = [row['test_' + metric + '_mean'] for row in valid_subjects]
            usable = complete and None not in scores
            item['mean_' + metric] = statistics.mean(scores) if usable else None
            item['std_' + metric] = statistics.stdev(scores) if usable and len(scores) > 1 else None
            if metric == 'accuracy':
                for name, quantile in [('median', .5), ('q1', .25), ('q3', .75)]:
                    item[name + '_accuracy'] = float(np.quantile(scores, quantile)) if usable else None
                item['iqr_accuracy'] = item['q3_accuracy'] - item['q1_accuracy'] if usable else None
        summary.append(item)
    if subject_rows:
        write_csv(root / 'report' / 'subject_metrics.csv', subject_rows, list(subject_rows[0]))
    else:
        (root / 'report' / 'subject_metrics.csv').unlink(missing_ok=True)
    if summary:
        write_csv(root / 'report' / 'accuracy_table.csv', summary, list(summary[0]))
    else:
        (root / 'report' / 'accuracy_table.csv').unlink(missing_ok=True)
    for dataset in plan['datasets']:
        chosen = state['decisions'].get(dataset + '/preprocessing', {}).get('condition')
        matches = [row for row in subject_rows if row['dataset'] == dataset and row['condition'] == chosen]
        for reference in [method for method in plan.get('methods', STUDY_METHODS) if method.startswith('agfl')]:
            if chosen is None:
                continue
            methods = [method for method in plan.get('methods', STUDY_METHODS) if not method.startswith('agfl')]
            if reference != 'agfl' and 'agfl' in plan.get('methods', []):
                methods.append('agfl_original_control')
            remapped = []
            for row in matches:
                name = row['attention']
                if name == reference:
                    name = 'agfl'
                elif name == 'agfl' and reference != 'agfl':
                    name = 'agfl_original_control'
                elif name not in methods:
                    continue
                remapped.append({**row, 'attention': name})
            present = {(row['subject_id'], row['attention']) for row in remapped}
            prefix = 'A' if dataset == 'bci_iv2a' else 'S'
            for subject in plan['datasets'][dataset]['subjects']:
                for method in ['agfl', *methods]:
                    subject_id = f'{prefix}{subject:02d}'
                    if (subject_id, method) not in present:
                        remapped.append({'subject_id': subject_id, 'attention': method, 'status': 'pending',
                                         **{f'test_{metric}_mean': None for metric in ('accuracy', 'f1', 'roc_auc')}})
            for row in paired_statistics(remapped, ['agfl', *methods]):
                paired_rows.append({'dataset': dataset, 'condition': chosen, **row, 'reference': reference})
        write_figure(root / 'report' / f'{dataset}_accuracy.svg', summary, dataset)
    # Correct over all planned variants x baselines x metrics within each dataset.
    for dataset in plan['datasets']:
        family = [row for row in paired_rows if row['dataset'] == dataset]
        adjustment = 0.
        for rank, row in enumerate(sorted((row for row in family if row['p_value'] is not None), key=lambda row: row['p_value'])):
            adjustment = max(adjustment, (len(family) - rank) * row['p_value'])
            row['p_value_holm'] = min(1., adjustment)
    if paired_rows:
        write_csv(root / 'report' / 'paired_statistics.csv', paired_rows, list(paired_rows[0]))
    else:
        (root / 'report' / 'paired_statistics.csv').unlink(missing_ok=True)
    write_json(root / 'report' / 'summary.json', {'status': state['status'], 'table': summary,
               'decisions': state['decisions'], 'cohorts': plan['datasets'],
               'dispersion': 'sample SD across subject means after averaging every requested seed',
               'scope': plan.get('cohort_origin', 'cohort declared in saved plan')
                        + '; ' + plan.get('development_note', 'see saved selection protocol'),
               'selection_partition': 'validation only', 'seed_metrics_unit': 'fractions',
               'classical_recipe': plan['classical_recipe']})
    return summary


def study_complete(plan, state):
    trained_fits = sum(expected_fits(entry['spec']) for key, entry in state['jobs'].items()
                       if not key.endswith('/diagnostics') and entry['status'] == 'complete')
    selected_neural = [entry['spec'] for key, entry in state['jobs'].items()
                       if not key.endswith('/diagnostics') and entry['spec']['kind'] == 'neural'
                       and entry['spec']['condition'] == state['decisions'].get(
                           entry['spec']['dataset'] + '/preprocessing', {}).get('condition')]
    graphs_complete = all(state['jobs'].get(job['id'] + '/diagnostics', {}).get('status') == 'complete'
                          for job in selected_neural)
    return (trained_fits == plan['expected_training_fits'] and graphs_complete
            and len(state['decisions']) == 2 * len(plan['datasets'])
            and all(entry['status'] == 'complete' for entry in state['jobs'].values()))


def run_study(args):
    root = Path(args.output_dir).expanduser().resolve()
    if args.report_only or args.diagnostics_only:
        with session_lock(root):
            plan = json.loads((root / 'report' / 'plan.json').read_text())
            state = json.loads((root / 'report' / 'queue.json').read_text())
            if args.diagnostics_only:
                if source_manifest()['sha256'] != plan['source']['sha256']:
                    raise ValueError('Checkpoint diagnostics require the saved source version')
                plan['workers'] = worker_devices(args)
                plan['device'] = 'cuda:0' if plan['workers'][0]['uuid'] else 'cpu'
                state['launch_id'] = time.time_ns()
                jobs = [entry['spec'] for key, entry in state['jobs'].items()
                        if not key.endswith('/diagnostics') and entry['status'] == 'complete'
                        and entry['spec']['kind'] == 'neural'
                        and entry['spec']['condition'] == state['decisions'].get(
                            entry['spec']['dataset'] + '/preprocessing', {}).get('condition')]
                if not jobs:
                    raise ValueError('No completed selected-condition checkpoints are available yet')
                try:
                    execute_jobs(root, plan, state, jobs, args.retries, diagnostics=True)
                    save_queue(root, state, 'complete' if study_complete(plan, state) else 'partial')
                except BaseException:
                    save_queue(root, state, 'interrupted')
                    raise
            report_study(root, plan, state)
        return 0 if args.report_only or state['status'] == 'complete' else 1
    plan = build_plan(args)
    subject_count = sum(len(value['subjects']) for value in plan['datasets'].values())
    count = subject_count * len(plan['methods']) * len(plan['seeds'])
    plan['expected_training_fits'] = count
    print(f"Study: {subject_count} subjects, {count} planned fits, device={plan['device']}", flush=True)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    with session_lock(root):
        (root / 'report').mkdir(exist_ok=True)
        plan['data_manifest'] = admit_data(plan['datasets'])
        plan = json.loads(json.dumps(plan))
        plan_path = root / 'report' / 'plan.json'
        if plan_path.exists():
            previous_plan = json.loads(plan_path.read_text())
            # Physical execution devices can change; the scientific worker device
            # stays cuda:0 inside a UUID-isolated process. Preserve every launch below.
            comparable = lambda value: {key: item for key, item in value.items() if key != 'workers'}
            if comparable(previous_plan) != comparable(plan):
                raise ValueError('Study source, environment, data or settings changed. Use a new output directory.')
        write_json(plan_path, plan)
        source_folder = root / 'artifacts' / 'source' / plan['source']['snapshot_sha256']
        for relative in PUBLIC_SOURCES + PUBLIC_SUPPORT_FILES:
            destination = source_folder / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, destination)
        queue_path = root / 'report' / 'queue.json'
        state = json.loads(queue_path.read_text()) if queue_path.exists() else {
            'jobs': {}, 'decisions': {}, 'status': 'running', 'development_seed': plan['development_seed']}
        for entry in state['jobs'].values():
            if entry['status'] in ('running', 'failed', 'interrupted'):
                entry['status'] = 'pending'
        state['running'] = None
        state['launch_id'] = time.time_ns()
        state.setdefault('worker_history', []).append({'launch_id': state['launch_id'], 'workers': plan['workers']})
        state['startup'] = {'status': 'waiting', 'launch_id': state['launch_id'],
                            'required_devices': [worker['uuid'] or 'cpu' for worker in plan['workers']],
                            'first_fits': {}}
        write_json(root / 'report' / 'startup.json', state['startup'])
        save_queue(root, state)
        previous_signal = signal.getsignal(signal.SIGTERM)
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        completed = True
        try:
            condition = next(iter(plan['conditions']))
            initial_jobs = []
            for dataset, options in plan['datasets'].items():
                freeze_decision(root, state, dataset + '/preprocessing', {
                    'condition': condition, 'source': 'fixed user configuration', 'selected_from_data': False})
                graph = plan['combined_graphs'][dataset]
                freeze_decision(root, state, dataset + '/components', {
                    'graph': graph, 'riemann': 'riemann_zero', 'selected_in_this_study': False,
                    'source': 'preceding validation experiment; frozen before current study',
                    'provenance': plan['combined_origin']})
                for subject in options['subjects']:
                    for seed in plan['seeds']:
                        for variant in ('references', 'combined', 'classical'):
                            modes = (graph, 'zero') if variant == 'combined' else None
                            initial_jobs.append(job_spec(root, plan, dataset, condition, variant,
                                                         seed, 'comparison', subject, modes))
            # The same pool serves both datasets; subject-sized jobs allow either
            # GPU to pick up work whenever it finishes, including combined fits.
            execute_jobs(root, plan, state, initial_jobs, args.retries)
            diagnostic_jobs = [job for job in initial_jobs if job['kind'] == 'neural'
                               and state['jobs'][job['id']]['status'] == 'complete']
            execute_jobs(root, plan, state, diagnostic_jobs, args.retries, diagnostics=True)
            completed = study_complete(plan, state)
            save_queue(root, state, 'complete' if completed else 'partial')
            report_study(root, plan, state)
        except KeyboardInterrupt:
            save_queue(root, state, 'interrupted')
            report_study(root, plan, state)
            raise
        except Exception:
            save_queue(root, state, 'failed')
            report_study(root, plan, state)
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_signal)
    print(f"Study {state['status']}. Tables and figures: {root / 'report'}", flush=True)
    return 0 if state['status'] == 'complete' else 1
