"""CSP/LDA and affine-invariant tangent-space/logistic-regression baselines.

Covariance estimation, reference means, CSP and normalization use fitting
trials only. Hyperparameters are chosen by validation log loss. These explicit
recipes do not claim to reproduce externally supplied aggregate accuracies.
"""
from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
import time
import traceback
import warnings

import numpy as np
from mne.decoding import CSP
from sklearn.covariance import oas
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from trainer import (classification_metrics, dataset_fingerprint, normalization_for,
                     split_subject, stable_hash, write_json, write_predictions)


METHODS = ('csp_lda', 'riemann_ts_lr')
RECIPE = {
    'csp_lda': {'components': [4, 6, 8], 'covariance': 'oas', 'log': True,
                'norm_trace': False, 'lda': 'lsqr with automatic shrinkage'},
    'riemann_ts_lr': {'covariance': 'oas', 'reference': 'affine-invariant Riemannian mean',
                      'C': [.01, .1, 1., 10.], 'max_iter': 2000,
                      'tangent_vector': 'upper triangle, off-diagonal multiplied by sqrt(2)'},
    'selection': 'minimum validation log loss; first candidate on ties; no refit on validation',
}


def symmetric_function(matrix, function):
    eigenvalues, vectors = np.linalg.eigh((matrix + matrix.swapaxes(-1, -2)) * .5)
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
        raise ValueError('Covariance must be finite positive definite')
    return (vectors * function(eigenvalues)[..., None, :]) @ vectors.swapaxes(-1, -2)


def covariance_matrices(signals):
    matrices = []
    for trial in signals:
        covariance, _ = oas(trial.T, assume_centered=False)
        scale = max(float(np.trace(covariance) / len(covariance)), 1e-12)
        matrices.append(covariance + np.eye(len(covariance)) * (1e-8 * scale))
    return np.asarray(matrices)


def riemannian_mean(covariances, tolerance=1e-7, max_iterations=200):
    """Karcher mean, gradient steps with backtracking on squared geodesic distance."""
    reference = covariances.mean(0)
    for iteration in range(max_iterations):
        inverse = symmetric_function(reference, lambda values: 1. / np.sqrt(values))
        logs = symmetric_function(inverse @ covariances @ inverse, np.log)
        direction = logs.mean(0)
        if np.linalg.norm(direction, 'fro') < tolerance:
            return reference
        root = symmetric_function(reference, np.sqrt)
        eigenvalues, vectors = np.linalg.eigh(direction)
        cost = np.square(logs).sum((-2, -1)).mean()
        step = 1.
        for _ in range(25):
            candidate = root @ ((vectors * np.exp(step * eigenvalues)) @ vectors.T) @ root
            candidate = (candidate + candidate.T) * .5
            candidate_inverse = symmetric_function(candidate, lambda values: 1. / np.sqrt(values))
            candidate_logs = symmetric_function(candidate_inverse @ covariances @ candidate_inverse, np.log)
            candidate_cost = np.square(candidate_logs).sum((-2, -1)).mean()
            if candidate_cost <= cost - 1e-4 * step * np.square(direction).sum():
                reference = candidate
                break
            step *= .5
        else:
            if np.linalg.norm(direction, 'fro') < 1e-5:
                return reference
            raise RuntimeError('Riemannian mean line search failed to converge')
    raise RuntimeError(f'Riemannian mean did not converge in {max_iterations} iterations')


def tangent_features(covariances, reference):
    inverse = symmetric_function(reference, lambda values: 1. / np.sqrt(values))
    logs = symmetric_function(inverse @ covariances @ inverse, np.log)
    rows, columns = np.triu_indices(reference.shape[0])
    return logs[:, rows, columns] * np.where(rows == columns, 1., np.sqrt(2.))


def fit_baseline(method, signals, labels):
    """Return selected components and validation scores; test is transformed only after selection."""
    trials = []
    best = None
    if method == 'riemann_ts_lr':
        train_cov = covariance_matrices(signals['train'])
        reference = riemannian_mean(train_cov)
        scaler = StandardScaler().fit(tangent_features(train_cov, reference))
        train = scaler.transform(tangent_features(train_cov, reference))
        validation = scaler.transform(tangent_features(covariance_matrices(signals['validation']), reference))
        for regularization in RECIPE[method]['C']:
            classifier = LogisticRegression(C=regularization, solver='lbfgs', max_iter=2000, random_state=0)
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                classifier.fit(train, labels['train'])
            probability = classifier.predict_proba(validation)
            loss = float(log_loss(labels['validation'], probability, labels=classifier.classes_))
            trials.append({'C': regularization, 'validation_loss': loss})
            if best is None or loss < best[0]:
                best = loss, {'reference': reference, 'scaler': scaler, 'classifier': classifier}, trials[-1]
    else:
        for components in RECIPE[method]['components']:
            csp = CSP(n_components=components, reg='oas', log=True, norm_trace=False,
                      cov_est='concat', component_order='mutual_info', rank='full')
            train = csp.fit_transform(signals['train'], labels['train'])
            classifier = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(train, labels['train'])
            probability = classifier.predict_proba(csp.transform(signals['validation']))
            loss = float(log_loss(labels['validation'], probability, labels=classifier.classes_))
            trials.append({'components': components, 'validation_loss': loss})
            if best is None or loss < best[0]:
                best = loss, {'csp': csp, 'classifier': classifier}, trials[-1]
    return best[1], best[2], trials


def predict_baseline(method, fitted, signals):
    if method == 'csp_lda':
        features = fitted['csp'].transform(signals)
    else:
        features = fitted['scaler'].transform(tangent_features(covariance_matrices(signals), fitted['reference']))
    return fitted['classifier'].predict_proba(features)


def run_job(job):
    from handlers import load_bundle, session_lock
    methods = job.get('methods', list(METHODS))
    if not methods or len(set(methods)) != len(methods) or any(method not in METHODS for method in methods):
        raise ValueError('Unsupported or duplicate classical methods in job')
    root = Path(job['output_dir'])
    records, failures = [], []
    with session_lock(root), threadpool_limits(limits=job['threads']):
        for subject in job['subjects']:
            try:
                bundle = load_bundle(job['dataset'], job['data'], subject)
                fingerprint = dataset_fingerprint(bundle)
                indices, split = split_subject(bundle, job['seed'], .2)
                normalization = normalization_for(bundle, indices)
                signals = {name: np.asarray((bundle['x'][index] - np.asarray(normalization['mean'])) /
                                             np.asarray(normalization['scale']), dtype=np.float64)
                           for name, index in indices.items()}
                labels = {name: np.asarray(bundle['y'])[index] for name, index in indices.items()}
            except Exception as error:
                failures.append({'subject': subject, 'error': str(error), 'traceback': traceback.format_exc()})
                write_json(root / 'report' / 'status.json', {'status': 'partial', 'failures': failures})
                continue
            for method in methods:
                report = root / 'report' / 'runs' / bundle['metadata']['subject_id'] / method
                artifact = root / 'artifacts' / bundle['metadata']['subject_id'] / method
                scientific_job = {key: value for key, value in job.items() if key != 'stage'}
                config = {**scientific_job, 'method': method, 'subject_id': bundle['metadata']['subject_id'],
                          'split_id': split['split_id'], 'dataset_fingerprint': fingerprint, 'recipe': RECIPE}
                config['fit_id'] = stable_hash(config)
                try:
                    result_path = report / 'result.json'
                    if result_path.exists():
                        saved = json.loads(result_path.read_text())
                        if saved['fit_id'] != config['fit_id']:
                            raise ValueError('Baseline provenance changed; use a new study directory')
                        if (report / 'predictions.npz').is_file() and (artifact / 'estimator.pkl').is_file():
                            records.append(saved)
                            continue
                    started = time.monotonic()
                    print(f"Classical {job['dataset']}/{config['subject_id']}/{method}/seed_{job['seed']}", flush=True)
                    fitted, selected, candidates = fit_baseline(method, signals, labels)
                    outputs = {}
                    for partition in ('validation', 'test'):
                        probability = predict_baseline(method, fitted, signals[partition])
                        metrics = classification_metrics(labels[partition], probability)
                        metrics['loss'] = float(log_loss(labels[partition], probability))
                        outputs[partition] = metrics, labels[partition], probability
                    artifact.mkdir(parents=True, exist_ok=True)
                    temporary = artifact / 'estimator.pkl.tmp'
                    temporary.write_bytes(pickle.dumps(fitted, protocol=pickle.HIGHEST_PROTOCOL))
                    temporary.replace(artifact / 'estimator.pkl')
                    write_json(report / 'config.json', config)
                    write_json(report / 'split.json', split)
                    write_json(report / 'normalization.json', normalization)
                    write_json(report / 'selection.json', {'selected': selected, 'candidates': candidates})
                    write_predictions(report, bundle, indices, outputs)
                    result = {'status': 'completed', 'method': method, 'subject_id': config['subject_id'],
                              'dataset': job['dataset'], 'seed': job['seed'], 'fit_id': config['fit_id'],
                              'split_id': split['split_id'], 'source_sha256': job['source']['sha256'],
                              'dataset_fingerprint': fingerprint, 'elapsed_seconds': time.monotonic() - started,
                              'validation': outputs['validation'][0], 'test': outputs['test'][0]}
                    write_json(result_path, result)
                    (report / 'failure.json').unlink(missing_ok=True)
                    records.append(result)
                except Exception as error:
                    failure = {'subject': subject, 'method': method, 'error': str(error), 'traceback': traceback.format_exc()}
                    failures.append(failure)
                    write_json(report / 'failure.json', failure)
                    print(str(error), file=sys.stderr, flush=True)
            write_json(root / 'report' / 'status.json', {'status': 'running', 'completed_fits': len(records),
                       'expected_fits': len(job['subjects']) * len(methods), 'failures': failures})
        complete = len(records) == len(job['subjects']) * len(methods) and not failures
        write_json(root / 'report' / 'status.json', {'status': 'complete' if complete else 'partial',
                   'completed_fits': len(records), 'expected_fits': len(job['subjects']) * len(methods), 'failures': failures})
        return 0 if complete else 1


if __name__ == '__main__':
    try:
        raise SystemExit(run_job(json.loads(Path(sys.argv[1]).read_text())))
    except KeyboardInterrupt:
        raise SystemExit(130)
