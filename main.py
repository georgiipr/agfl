"""Command-line entry point; argument parsing does not import training code."""
import argparse
import sys


ATTENTIONS = ('agfl', 'mha', 'performer', 'linformer', 'nystromformer')


def parser():
    result = argparse.ArgumentParser(description='Subject-wise spatial attention comparisons inside MCTGNet.')
    commands = result.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='Train selected subjects/seeds/attentions and export numerical results.')
    run.add_argument('--dataset', required=True, choices=('bci_iv2a', 'openbmi'))
    run.add_argument('--model', choices=('mctgnet',), default='mctgnet')
    run.add_argument('--data-dir', required=True)
    run.add_argument('--output-dir', required=True)
    run.add_argument('--attentions', nargs='+', choices=ATTENTIONS, default=['agfl', 'mha'])
    run.add_argument('--subjects', nargs='+', default=['all'], help='all, IDs, comma lists, or ranges such as 1-15')
    run.add_argument('--cohort', choices=('all', 'article'), default='all', help='all includes every requested subject; article reproduces historical exclusions')
    run.add_argument('--seeds', nargs='+', type=int, default=[0])
    run.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:N')
    run.add_argument('--threads', type=int, default=1)
    run.add_argument('--epochs', type=int, default=300)
    run.add_argument('--batch-size', type=int, default=16)
    run.add_argument('--optimizer', choices=('adamw', 'adam'), default='adamw')
    run.add_argument('--learning-rate', type=float, default=1e-3)
    run.add_argument('--weight-decay', type=float, default=1e-4)
    run.add_argument('--scheduler', choices=('warmup_cosine', 'plateau', 'none'), default='warmup_cosine')
    run.add_argument('--lr-patience', type=int, default=10, help='Validation plateau epochs before reducing learning rate')
    run.add_argument('--lr-factor', type=float, default=.5)
    run.add_argument('--min-learning-rate', type=float, default=1e-5)
    run.add_argument('--warmup-epochs', type=int, default=5)
    run.add_argument('--patience', type=int, default=50, help='Epochs without lower validation loss; zero disables stopping')
    run.add_argument('--min-epochs', type=int, default=25)
    run.add_argument('--validation-fraction', type=float, default=.2)
    run.add_argument('--gradient-clip', type=float, default=1.)
    run.add_argument('--recombine-segments', type=int, default=0, help='Training-only class-consistent augmentation; zero disables')
    run.add_argument('--recombine-probability', type=float, default=.5)
    run.add_argument('--recombine-mode', choices=('minibatch', 'training_pool'), default='minibatch')
    run.add_argument('--recombine-multiplier', type=int, default=2, help='Synthetic trials per real trial in training_pool mode')
    run.add_argument('--crop-start', type=float, default=.5, help='Seconds after imagery cue')
    run.add_argument('--crop-end', type=float, default=4., help='Exclusive end in seconds after cue')
    run.add_argument('--bandpass', nargs=2, type=float, default=[4., 38.], metavar=('LOW', 'HIGH'))
    run.add_argument('--no-filter', action='store_true')
    run.add_argument('--reference', choices=('none', 'average'), default='none')
    run.add_argument('--artifact-policy', choices=('include', 'exclude'), default='include')
    run.add_argument('--openbmi-phases', choices=('both', 'offline'), default='both')
    run.add_argument('--heads', type=int, default=2)
    run.add_argument('--order', type=int, default=2, help='AGFL polynomial order')
    run.add_argument('--top-k', default='scheduled', help='AGFL: scheduled, integer count, or fraction in (0,1]')
    run.add_argument('--graph-mode', choices=('direct', 'projected', 'landmark'), default='direct')
    run.add_argument('--riemann-scope', choices=('none', 'zero', 'all'), default='none')
    run.add_argument('--landmarks', type=int, default=8)
    run.add_argument('--covariance-shrinkage', type=float, default=.1)
    run.add_argument('--covariance-epsilon', type=float, default=1e-4)
    run.add_argument('--spatial-scale', type=float, default=.05)
    run.add_argument('--spatial-chunk-size', type=int, default=512)
    run.add_argument('--exports', nargs='+', choices=('metrics', 'predictions', 'graphs'),
                     default=['metrics', 'predictions'], help='Metrics/predictions always saved; graphs enables inference-only diagnostics')
    run.add_argument('--partition', choices=('validation', 'test'), default='validation', help='Graph export partition')
    run.add_argument('--no-checkpoints', action='store_true')
    run.add_argument('--resume', action='store_true', help='Reuse only exact completed fits; interrupted fits restart')
    run.add_argument('--dry-run', action='store_true', help='Print resolved plan without opening recordings or training')
    study = commands.add_parser('study', help='All subjects, 4–38 Hz: CSP–LDA, combined AGFL and MHA, seeds 0 and 1.')
    study.add_argument('--bci-dir', help='BCI recordings directory; provide one or both dataset paths')
    study.add_argument('--openbmi-dir', help='OpenBMI recordings directory')
    study.add_argument('--output-dir', required=True)
    study.add_argument('--seeds', nargs='+', type=int, default=[0, 1])
    study.add_argument('--device', default='auto')
    study.add_argument('--devices', nargs='+', help='auto chooses up to two visible GPUs; explicit cuda:0 cuda:1 overrides --device')
    study.add_argument('--epochs', type=int, default=300)
    study.add_argument('--batch-size', type=int, default=16)
    study.add_argument('--threads', type=int, default=1)
    study.add_argument('--retries', type=int, default=1, help='Additional attempts per failed queue item per launch')
    study.add_argument('--dry-run', action='store_true')
    modes = study.add_mutually_exclusive_group()
    modes.add_argument('--report-only', action='store_true', help='Rebuild summary tables and SVG figures from saved results')
    modes.add_argument('--diagnostics-only', action='store_true', help='Complete selected-condition checkpoint exports without training')
    for name in ('evaluate', 'export'):
        sub = commands.add_parser(name, help=('Replay selected checkpoints' if name == 'evaluate' else
                                              'Export electrode graphs and fixed-checkpoint AGFL ablation'))
        sub.add_argument('directory', help='Complete experiment folder containing report/ and artifacts/')
        sub.add_argument('--data-dir', help='Override recording location without changing recording identities')
        sub.add_argument('--device', default='auto')
        sub.add_argument('--batch-size', type=int, default=16)
        sub.add_argument('--subjects', nargs='+')
        sub.add_argument('--attentions', nargs='+', choices=ATTENTIONS)
        sub.add_argument('--seeds', nargs='+', type=int)
        sub.add_argument('--partition', choices=('validation', 'test'), default='validation')
        sub.add_argument('--allow-source-change', action='store_true',
                         help='Explicitly allow a changed checkout; predictions/classes must still replay')
    return result


def main():
    arguments = parser().parse_args()
    try:
        if arguments.command == 'study':
            from experiments import run_study
            code = run_study(arguments)
        else:
            from handlers import evaluate_experiment, run_experiment
            code = run_experiment(arguments) if arguments.command == 'run' else evaluate_experiment(arguments)
    except KeyboardInterrupt:
        print('Interrupted; completed fit records remain in report/.', file=sys.stderr)
        code = 130
    except Exception as error:
        print(f'Error: {error}', file=sys.stderr)
        code = 1
    raise SystemExit(code)


if __name__ == '__main__':
    main()
