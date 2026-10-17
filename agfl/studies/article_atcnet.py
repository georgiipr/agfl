"""Matched spatial AGFL/MHA adaptation of published subject-specific ATCNet.

Only the new electrode-attention adapter and, by default, the five classifier
heads are trained. Reused convolutions, TCNs and BatchNorm remain frozen.
Historical checkpoint selection is incomplete: this is exploratory transfer.
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import math
from pathlib import Path
import statistics
import traceback

STUDY_VERSION = 'article-atcnet-pretrained-spatial-v1'
ATTENTIONS = ('agfl', 'mha')
METRICS = ('accuracy', 'f1', 'roc_auc')


def study_configs(data_dir, asset_dir, output_dir, *, subjects=tuple(range(1, 10)),
                  seeds=(0, 1, 2, 3, 4), epochs=100, device='cuda', threads=1,
                  batch_size=16, train_classifier=True):
    from agfl.config import resolve_config
    from agfl.models.atcnet.weights import read_asset, sha256

    subjects, seeds = list(subjects), list(seeds)
    if (not subjects or len(set(subjects)) != len(subjects)
            or any(type(s) is not int or not 1 <= s <= 9 for s in subjects)):
        raise ValueError('subjects must be unique integers 1..9')
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)):
        raise ValueError('seeds must be unique integers in [0,2**32)')
    output = Path(output_dir).expanduser().resolve()
    assets = Path(asset_dir).expanduser().resolve()
    configs = {}
    for subject in subjects:
        asset = assets / f'subject-{subject}.npz'
        digest = sha256(asset)
        read_asset(asset, subject=subject, expected_sha256=digest)
        for attention in ATTENTIONS:
            config = {
                'schema_version': 2, 'model': 'atcnet', 'dataset': 'bci_atcnet',
                'attention': attention, 'model_variant': 'eeg',
                'subject_id': f'A{subject:02d}', 'seeds': seeds,
                'device': device, 'threads': threads, 'deterministic': True,
                'output_dir': str(output), 'split_dir': str(output / 'artifacts' / 'splits'),
                'data': {'data_dir': str(data_dir), 'subject': subject, 'normalization': 'none'},
                'split': {'protocol': 'session', 'validation_within_train': .2},
                'model_options': {
                    'attention_axis': 'electrode', 'pretrained_subject': subject,
                    'pretrained_path': str(asset), 'pretrained_sha256': digest,
                    'train_classifier': train_classifier, 'attention_scale': .05,
                    'attention_chunk_size': 2048, 'attention_dropout': 0.0,
                },
                'attention_options': {'heads': 2},
                'training': {
                    'epochs': epochs, 'batch_size': batch_size, 'optimizer': 'adamw',
                    'learning_rate': 1e-3, 'weight_decay': 1e-4,
                    'loss': 'cross_entropy', 'class_weights': 'none',
                    'scheduler': 'warmup_cosine', 'warmup_epochs': 5,
                    'checkpoint_criterion': 'loss', 'checkpoint_tiebreaker': 'none',
                    'early_stopping_patience': 20, 'early_stopping_min_epochs': 25,
                    'gradient_clip': 1.0, 'ema_decay': 0.0, 'amp': False,
                    'num_workers': 0, 'save_checkpoints': True,
                    'augmentation': {'shift': 0, 'scale': 0.0, 'noise': 0.0,
                                     'recombine_segments': 0, 'recombine_probability': .5},
                },
            }
            if attention == 'agfl':
                config['attention_options'].update(
                    agfl_variant='polynomial', K=2, coefficient_conditioning='static',
                    temporal_bias=False, output_gate=False,
                )
            resolved = resolve_config(config)
            if resolved['training']['ema_decay'] or resolved['data']['normalization'] != 'none':
                raise ValueError('Frozen ATCNet prohibits EMA/BN recalibration and extra normalization')
            configs[subject, attention] = resolved
        reference = configs[subject, 'mha']
        for attention in ATTENTIONS:
            for key in ('data', 'split', 'model_options', 'training', 'seeds', 'subject_id'):
                if configs[subject, attention][key] != reference[key]:
                    raise ValueError(f'ATCNet arms have unmatched {key}')
    return configs


def _valid(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def _check_result(result, subject, attention, seed):
    config = result['config']
    metadata = config.get('resolved_metadata', {})
    modules = result.get('attention_modules', [])
    if (result.get('status') != 'completed' or result.get('dataset') != 'bci_atcnet'
            or result.get('model') != 'atcnet' or result.get('attention') != attention
            or result.get('subject_id') != f'A{subject:02d}' or result.get('seed') != seed
            or result.get('synthetic', False) or result.get('token_axis') != 'electrode'
            or result.get('num_tokens') != 22 or len(modules) != 1
            or modules[0]['token_axis'] != 'electrode' or modules[0]['num_tokens'] != 22
            or metadata.get('subject_id') != f'A{subject:02d}'
            or metadata.get('protocol_version') != 'bci-atcnet-native-all-T-scaler-v1'
            or metadata.get('samples') != 1125 or metadata.get('num_samples') != 576
            or config['model_options']['pretrained_subject'] != subject
            or config['split']['protocol'] != 'session'
            or config['data']['normalization'] != 'none' or config['training']['ema_decay'] != 0
            or not result.get('checkpoint_retained') or result['test']['n_samples'] != 288
            or not all(_valid(result['test'].get(metric)) for metric in METRICS)):
        raise ValueError('ATCNet result violates the declared subject/graph/protocol contract')


def _verify_frozen_result(result):
    """Cluster-only tensor-byte audit of the selected checkpoint, not inference."""
    import numpy as np
    import torch
    from agfl.models.atcnet.weights import read_asset
    from agfl.result_paths import resolve_artifact_run

    config = result['config']
    options = config['model_options']
    tensors, origin = read_asset(options['pretrained_path'],
                                subject=options['pretrained_subject'],
                                expected_sha256=options['pretrained_sha256'])
    directory = resolve_artifact_run(
        Path(config['output_dir']) / 'artifacts' / config['dataset']
        / f"subject_{result['subject_id']}"
        / f"{result['model']}-{result['attention']}-{result['experiment_id']}"
        / f"seed_{result['seed']}"
    )
    saved = torch.load(directory / 'checkpoint.pt', map_location='cpu', weights_only=False)
    if saved['dataset_fingerprint'] != result['dataset_fingerprint'] or saved['split_id'] != result['split_id']:
        raise ValueError('Selected ATCNet checkpoint identity differs from its result')
    checked, trained = [], []
    for name, initial in tensors.items():
        if options['train_classifier'] and '.classifier.' in name:
            trained.append(name)
        else:
            if not np.array_equal(saved['model'][name].numpy(), initial):
                raise ValueError('A reused frozen ATCNet tensor changed: ' + name)
            checked.append(name)
    return {'frozen_backbone_unchanged': True, 'frozen_tensors_verified': len(checked),
            'classifier_tensors_allowed_to_adapt': len(trained),
            'source_h5_sha256': origin['source_sha256'],
            'converted_npz_sha256': options['pretrained_sha256']}


def _csv(path, rows, columns):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader(); writer.writerows(rows)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(stream.getvalue()); temporary.replace(path)


def write_tables(report, records, failures, *, subjects, seeds, status):
    from agfl.storage import write_json
    report = Path(report)
    cells, subject_rows, seed_rows, aggregate = {}, [], [], []
    for record in records:
        subject = int(record['subject_id'][1:])
        key = subject, record['attention'], record['seed']
        if key in cells or subject not in subjects or key[1] not in ATTENTIONS or key[2] not in seeds:
            raise ValueError('Duplicate or unexpected ATCNet result cell')
        _check_result(record, *key)
        cells[key] = record
    for attention in ATTENTIONS:
        completed_subjects = []
        for subject in subjects:
            runs = [cells[subject, attention, seed] for seed in seeds
                    if (subject, attention, seed) in cells]
            complete = len(runs) == len(seeds)
            row = {'subject': f'A{subject:02d}', 'attention': attention,
                   'completed_seeds': len(runs), 'expected_seeds': len(seeds),
                   'status': 'complete' if complete else 'pending'}
            for metric in METRICS:
                values = [run['test'][metric] for run in runs]
                row[f'test_{metric}_mean'] = statistics.mean(values) if complete else None
                row[f'test_{metric}_seed_sd'] = statistics.stdev(values) if complete and len(values) > 1 else None
            subject_rows.append(row)
            if complete: completed_subjects.append(row)
            for run in runs:
                seed_rows.append({'subject': run['subject_id'], 'attention': attention, 'seed': run['seed'],
                                  'split_id': run['split_id'], 'dataset_fingerprint': run['dataset_fingerprint'],
                                  **{f'test_{metric}': run['test'][metric] for metric in METRICS}})
        complete = len(completed_subjects) == len(subjects)
        row = {'model': 'atcnet', 'attention': attention, 'status': 'complete' if complete else 'pending',
               'completed_subjects': len(completed_subjects), 'expected_subjects': len(subjects),
               'seeds_per_subject': len(seeds), 'completed_fits': sum((s,a,k) in cells for s in subjects for a in [attention] for k in seeds)}
        for metric in METRICS:
            values = [r[f'test_{metric}_mean'] for r in completed_subjects]
            row[f'test_{metric}_mean'] = statistics.mean(values) if complete else None
            row[f'test_{metric}_between_subject_sd'] = statistics.stdev(values) if complete and len(values) > 1 else None
        aggregate.append(row)
    _csv(report/'article_atcnet_subject_metrics.csv', subject_rows,
         ['subject','attention','completed_seeds','expected_seeds','status']+
         [f'test_{m}_{v}' for m in METRICS for v in ['mean','seed_sd']])
    _csv(report/'article_atcnet_seed_metrics.csv', seed_rows,
         ['subject','attention','seed','split_id','dataset_fingerprint']+[f'test_{m}' for m in METRICS])
    _csv(report/'article_atcnet_table.csv', aggregate,
         ['model','attention','status','completed_subjects','expected_subjects','seeds_per_subject','completed_fits']+
         [f'test_{m}_{v}' for m in METRICS for v in ['mean','between_subject_sd']])
    lines=['# Pretrained ATCNet spatial-attention comparison','',f'Status: **{status}**.','',
           '| Attention | Complete subjects | Accuracy (%) | Macro F1 | Macro ROC-AUC |',
           '|---|---:|---:|---:|---:|']
    for row in aggregate:
        values=[]
        for metric in METRICS:
            value=row[f'test_{metric}_mean'];sd=row[f'test_{metric}_between_subject_sd']
            if value is None: values.append('Pending');continue
            scale=100 if metric=='accuracy' else 1;digits=2 if metric=='accuracy' else 4
            values.append(f'{value*scale:.{digits}f}'+(f' ± {sd*scale:.{digits}f}' if sd is not None else ''))
        lines.append(f"| {row['attention']} | {row['completed_subjects']}/{len(subjects)} | "+' | '.join(values)+' |')
    lines += ['', 'Metrics average seeds within each subject, then subjects equally. SD is between subject means.',
              'The original temporal MHA is removed. Convolution and TCN weights and BatchNorm stay frozen; '
              'the selected spatial adapter and declared classifier heads adapt. The published 81.10% score '
              'is not assumed to transfer to this altered architecture.',
              'All-T pretraining/scaling overlaps the adaptation validation split, and historical E-based '
              'checkpoint selection cannot be excluded. Results are exploratory, not independent confirmation.', '']
    (report/'article_atcnet_table.md').write_text('\n'.join(lines))
    write_json(report/'article_atcnet_status.json', {'study_version':STUDY_VERSION,'status':status,
               'subjects':list(subjects),'seeds':list(seeds),'attentions':list(ATTENTIONS),
               'expected_fits':len(subjects)*len(seeds)*2,'completed_fits':len(records),'failed_fits':failures})
    return aggregate


def run_study(data_dir, asset_dir, output_dir, *, subjects=tuple(range(1,10)), seeds=(0,1,2,3,4),
              epochs=100, batch_size=16, device='cuda', threads=1, train_classifier=True,
              skip_completed=False):
    import gc
    import torch
    from agfl.engine import run_experiment
    from agfl.reproducibility import provenance
    from agfl.session import session_paths, session_activity
    from agfl.storage import run_directory, write_json
    from agfl.models.atcnet.weights import sha256
    from agfl.studies._identity import ensure_study_identity

    subjects,seeds=list(subjects),list(seeds)
    configs=study_configs(data_dir,asset_dir,output_dir,subjects=subjects,seeds=seeds,epochs=epochs,
                          device=device,threads=threads,batch_size=batch_size,train_classifier=train_classifier)
    session=session_paths(output_dir,create=True)
    records,failures,paired,integrity=[],[],{},[]
    with session_activity(session.root),run_directory(session.artifacts/'_article_atcnet_study'):
        current=provenance()
        ensure_study_identity(session.artifacts/'article_study_identity.json',version=STUDY_VERSION,
                              configs=[configs[key] for key in sorted(configs)],provenance=current)
        write_tables(session.report,records,failures,subjects=subjects,seeds=seeds,status='preflight')
        try:
            if device.startswith('cuda') and not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable in the allocated job')
            write_json(session.report/'article_atcnet_plan.json',{
                'study_version':STUDY_VERSION,'provenance':current,
                'configs':[configs[key] for key in sorted(configs)],
                'expected_fits':len(subjects)*len(seeds)*2,
                'original_temporal_mha_removed':True,'full_backbone_retrained':False,
                'train_classifier':train_classifier,'historical_test_selection_excluded':False,
            })
            for subject in subjects:
                for seed in seeds:
                    for attention in ATTENTIONS:
                        config=copy.deepcopy(configs[subject,attention]);config.update(seeds=[seed],provenance=current)
                        if sha256(config['model_options']['pretrained_path']) != config['model_options']['pretrained_sha256']:
                            raise ValueError('Pretrained asset changed after planning')
                        print(f'EEG fit {len(records)+1}/{len(subjects)*len(seeds)*2}: atcnet/{attention}/A{subject:02d}/seed_{seed}',flush=True)
                        try:
                            result,=run_experiment(config,skip_completed=skip_completed)
                            _check_result(result,subject,attention,seed)
                            identity=(result['dataset_fingerprint'],result['split_id'],result['comparison_id'])
                            if identity != paired.setdefault((subject,seed),identity):
                                raise ValueError('Spatial attention arms have unmatched data/split/policy')
                            audit=_verify_frozen_result(result)
                            integrity.append({'subject':f'A{subject:02d}','attention':attention,'seed':seed,**audit})
                            write_json(session.report/'frozen_backbone_integrity.json',integrity)
                            records.append(result)
                            print(f'EEG held-out E accuracy: {100*result["test"]["accuracy"]:.2f}%',flush=True)
                        except Exception as error:
                            failures.append({'subject':f'A{subject:02d}','attention':attention,'seed':seed,
                                             'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
                            raise
                        finally:
                            write_tables(session.report,records,failures,subjects=subjects,seeds=seeds,
                                         status='failed' if failures else 'running')
                        gc.collect()
                        if torch.cuda.is_available():torch.cuda.empty_cache()
        except BaseException:
            write_tables(session.report,records,failures,subjects=subjects,seeds=seeds,
                         status='failed' if failures else 'interrupted')
            raise
        write_tables(session.report,records,failures,subjects=subjects,seeds=seeds,status='complete')
        print((session.report/'article_atcnet_table.md').read_text(),flush=True)
    return session.report/'article_atcnet_table.csv'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',default='assets/atcnet/recordings')
    parser.add_argument('--asset-dir',default='assets/atcnet')
    parser.add_argument('--output-dir',default='results/article-atcnet-v1')
    parser.add_argument('--subjects',type=int,nargs='+',default=list(range(1,10)))
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4])
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--device',default='cuda');parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--freeze-classifier',action='store_true',help='Train only spatial adapter; default also adapts five classifier heads')
    parser.add_argument('--skip-completed',action='store_true',help='Reuse only exact source/config/data/split matches; default replaces prior fit artifacts')
    args=parser.parse_args(argv)
    run_study(args.data_dir,args.asset_dir,args.output_dir,subjects=args.subjects,seeds=args.seeds,
              epochs=args.epochs,batch_size=args.batch_size,device=args.device,threads=args.threads,
              train_classifier=not args.freeze_classifier,skip_completed=args.skip_completed)


if __name__=='__main__':main()
