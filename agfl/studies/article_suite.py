"""Small sequential article-suite helpers and a report-only download bundle."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil


def ecg_diagnostics(directory, *, device='cuda'):
    """One predeclared paired seed, validation only; do not rank test outcomes."""
    from agfl.result_paths import result_paths, resolve_artifact_run
    from agfl.session import find_session
    from agfl.storage import run_directory
    from agfl.visualization.diagnostics import diagnose_run

    session=find_session(directory)
    if session is None:raise ValueError('Expected the ECG experiment session')
    selected={}
    for path in result_paths(directory):
        result=json.loads(path.read_text())
        if result.get('model')=='conformer' and result.get('seed')==0 and result.get('status')=='completed':
            attention=result.get('attention')
            if attention in ('agfl','mha'):
                if attention in selected:raise ValueError('Duplicate seed-zero ECG diagnostic candidate')
                selected[attention]=(path,result)
    if set(selected)!= {'agfl','mha'}:
        raise ValueError('Both completed seed-zero ECG mechanisms are required for paired diagnostics')
    if len({(r['split_id'],r['dataset_fingerprint'],r['comparison_id']) for _,r in selected.values()})!=1:
        raise ValueError('ECG diagnostic mechanisms do not share patient partitions and settings')
    for attention in ('agfl','mha'):
        path,_=selected[attention]
        run=resolve_artifact_run(path.parent)
        destination=session.report/'diagnostics'/attention/'seed_0'
        with run_directory(run):
            diagnose_run(run,destination,device=device,partition='validation',max_samples=64,embedding='pca')
    return session.report/'diagnostics'


def export_report(directory):
    """Copy compact review material only; checkpoints stay in the two studies."""
    root=Path(directory).expanduser().resolve();report=root/'report';report.mkdir(parents=True,exist_ok=True)
    for domain in ('eeg','ecg'):
        source=root/domain/'report'
        destination=report/domain
        if source.is_dir():
            shutil.copytree(source,destination,dirs_exist_ok=True)
    rows=[]
    for domain,model,name,sd_name in [
        ('eeg','atcnet','article_atcnet_table.csv','between_subject_sd'),
        ('ecg','conformer','article_ecg_table.csv','sd'),
    ]:
        path=root/domain/'report'/name
        found=list(csv.DictReader(path.open())) if path.is_file() else []
        by_attention={r['attention']:r for r in found}
        for attention in ('agfl','mha'):
            entry=by_attention.get(attention,{})
            row={'domain':domain,'model':model,'attention':attention,
                 'status':entry.get('status','pending'),
                 'dispersion':'SD across nine subject means' if domain=='eeg' else 'SD across five patient-holdout seeds'}
            for metric in ('accuracy','f1','roc_auc'):
                row[metric+'_mean']=entry.get('test_'+metric+'_mean','')
                row[metric+'_sd']=entry.get('test_'+metric+'_'+sd_name,'')
            rows.append(row)
    columns=['domain','model','attention','status','accuracy_mean','accuracy_sd','f1_mean','f1_sd','roc_auc_mean','roc_auc_sd','dispersion']
    with (report/'article_accuracy_table.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    lines=['# Article experiment results','','| Domain | Backbone | Attention | Accuracy (%) | Macro F1 | ROC-AUC | Status |',
           '|---|---|---|---:|---:|---:|---|']
    for row in rows:
        cells=[]
        for metric in ('accuracy','f1','roc_auc'):
            value,sd=row[metric+'_mean'],row[metric+'_sd']
            if not value:cells.append('Pending' if row['status']!='complete' else 'Undefined');continue
            scale,digits=(100,2) if metric=='accuracy' else (1,4)
            cells.append(f'{float(value)*scale:.{digits}f}'+(f' ± {float(sd)*scale:.{digits}f}' if sd else ''))
        lines.append('| '+ ' | '.join([row['domain'].upper(),row['model'],row['attention'],*cells,row['status']])+' |')
    stages=root/'stage_status.tsv'
    lines += ['', 'EEG: seeds are averaged within each of all nine subjects, then subjects equally. '
              'SD is between subject means. The pretrained convolution/TCN backbone stays frozen; '
              'spatial attention and classifier heads adapt. Original temporal MHA is removed. '
              'The published 81.10% score is not inherited or treated as a matched comparator.',
              '', 'Pretraining and all-T scaling include T adaptation-validation inputs; historical E-based '
              'checkpoint selection is unknown. This is exploratory transfer.',
              '', 'ECG: fresh 60/20/20 patient-group evaluation using the existing Conformer pipeline. '
              'Headline beat-level scores are averaged over five repeated patient hold-outs, with seed SD. '
              'This is not an exact reproduction of the old 22/22-record ECG article result.',
              '', 'Download this report folder. The sibling eeg/artifacts and ecg/artifacts retain checkpoints on the cluster.', '']
    if stages.is_file():
        shutil.copy2(stages,report/'stage_status.tsv')
        lines += ['## Batch stages','','```text',stages.read_text().rstrip(),'```','']
    (report/'article_accuracy_table.md').write_text('\n'.join(lines))
    manifest={'report_kind':'article-atcnet-and-ecg-v1','rows':rows,
              'eeg_subjects':list(range(1,10)),'seeds':[0,1,2,3,4],
              'no_cross_domain_pooled_mean':True,'checkpoint_files_included':False}
    (report/'article_report.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    # The report should never unexpectedly become a checkpoint download.
    if any(report.rglob('*.pt')) or any(report.rglob('*.h5')):
        raise ValueError('Report export unexpectedly contains a model checkpoint')
    print((report/'article_accuracy_table.md').read_text(),flush=True)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['ecg-diagnostics','export'])
    parser.add_argument('session');parser.add_argument('--device',default='cuda')
    args=parser.parse_args(argv)
    path=ecg_diagnostics(args.session,device=args.device) if args.command=='ecg-diagnostics' else export_report(args.session)
    print(f'Article {args.command}: {path}',flush=True)


if __name__=='__main__':main()
