# AGFL spatial attention in MCTGNet

Compare AGFL, MHA, Performer, Linformer and Nyströmformer on BCI Competition IV-2a or OpenBMI motor imagery. Subjects are trained individually: session 1 supplies training/validation; session 2 is held out. The lowest-validation-loss checkpoint is restored before test evaluation.

The selected layer relates **electrodes before spatial convolution combines them**. Native MCTGNet temporal processing is shared between conditions. This spatial adaptation has its own measured results; published original-model accuracies are not assumed.

## Structure

| File | Responsibility |
|---|---|
| `main.py` | Command-line arguments |
| `handlers.py` | Requested comparisons, output management, summary tables |
| `trainer.py` | Training, checkpoint selection, evaluation, numerical exports |
| `experiments.py` | Persistent study queue, validation-based decisions, summaries and SVG figures |
| `baselines.py` | CSP–LDA and Riemannian tangent-space–logistic-regression baselines |
| `data_bci_iv2a.py`, `data_openbmi.py` | Dataset loading and preprocessing |
| `model_mctgnet.py` | Complete model, spatial insertion and dataset-specific geometry checks |
| `attentions/` | One file per attention; complete AGFL in `agfl.py` |

## Environment and data

Use Python 3.12+ and the dependencies in `requirements.txt`. An existing compatible environment can run `python main.py` directly. For a new environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

- **BCI IV-2a:** download dataset **001-2014** from the [BNCI repository](https://bnci-horizon-2020.eu/database/data-sets). Put original structured `A01T.mat`, `A01E.mat`, …, `A09T.mat`, `A09E.mat` recordings under your data directory. The [original GDF release](https://www.bbci.de/competition/iv/#dataset2a) is also supported with [official class-label files](https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip). Evaluation GDF requires labels; a labels-only MAT file is not a recording.
- **OpenBMI:** download motor-imagery recordings from [GigaDB](https://gigadb.org/dataset/100542): `sess01_subj01_EEG_MI.mat`, `sess02_subj01_EEG_MI.mat`, and corresponding files for subjects 02–54. Flat placement and original `session1/s1/` / `session2/s1/` directories are supported. ERP/SSVEP files are not used.

Defaults: 0.5–4 seconds after the cue, trial-local zero-phase 4–38 Hz filtering, original reference, 250 Hz input with anti-aliased OpenBMI resampling, and channel normalization fitted on training trials only. BCI uses 22 EEG channels/four classes; OpenBMI uses 62/two. OpenBMI uses both phases with genuine `y_dec` labels; if online targets are absent, explicitly use `--openbmi-phases offline` and report that smaller protocol.

## Launch

### Complete unattended study

From the project directory, with the Python environment active and both datasets mounted/readable:

```bash
python -u main.py study \
  --bci-dir ../BCI_IV2a --openbmi-dir ../OpenBMI \
  --devices auto --seeds 0 1 --output-dir results/agfl-three-methods-two-seeds
```

Provide either dataset path to run only that dataset. `--device cuda` uses one GPU;
`--devices cuda:0 cuda:1` runs independent jobs on two GPUs, with one additional
CPU worker for classical methods. Each neural subprocess sees only its assigned
GPU. The study saves checkpoints, predictions, numerical graph diagnostics, CSV
tables and SVG accuracy figures automatically. The process must remain alive
while it works. Per-epoch progress bars are saved under `report/logs/`.

The study includes **all nine BCI subjects and all 54 OpenBMI subjects**. No subjects are removed based on accuracy. Individual `run` commands also default to the full requested cohort. The explicit `--cohort article` option remains available only to reproduce the historical subset; the unattended study does not use it.

The study fixes **4–38 Hz, 0.5–4 seconds and seeds 0 and 1** for both datasets.
It runs only **MCTGNet + combined AGFL, MCTGNet + MHA, and CSP–LDA**.
There are **378 fits: 54 BCI + 324 OpenBMI; 252 neural + 126 classical**.
CSP additionally searches 4/6/8 components using validation log loss.

Combined AGFL uses **landmark graph + zero-order covariance conditioning for BCI**
and **projected graph + zero-order covariance conditioning for OpenBMI**. These
choices are frozen from the preceding validation experiment (8–30 Hz, seed 0,
6 BCI/35 OpenBMI subjects); their provenance is saved in `plan.json`. There is no
new graph-selection sweep. `study --seeds` accepts only `0 1`; custom comparisons
remain available through `run`.

Both neural methods use the same training recipe: AdamW at 0.001, weight decay
0.0001, batch size 16, at most 300 epochs, and early stopping after 50 epochs
without lower validation loss (minimum 25 epochs). Learning rate halves after
11 consecutive epochs without lower validation loss, to a floor of 0.00001.
Every real batch is retained and supplemented with approximately twice as many
class-balanced synthetic trials. Eight segments are sampled from same-class
trials in the **fitting partition**, copying all channels together at each time
offset. Uneven boundaries cover all 875 samples. Gradients accumulate over
microbatches of at most 16 to limit GPU memory; batch normalization is applied
per microbatch. Validation and test trials are never augmentation donors.

The queue then exports validation electrode graphs and fixed-checkpoint order-two
ablations for the neural runs, and creates summary tables and accuracy SVGs.
Test scores never select the graph or checkpoint. Checkpoint selection remains
minimum validation loss. Both seeds are averaged within each subject, then subjects
are weighted equally. Error bars show between-subject sample SD; within-subject
seed SD is also saved.

The same command resumes the queue. Completed jobs are checked against saved file hashes. Completed fits within interrupted jobs are reused and interrupted fits restart. Startup errors stop the queue before declaring readiness. Subsequently, failed jobs receive one additional attempt by default (`--retries`), independent work continues, and unresolved dependencies leave the study partial with exit code 1. Changed source, packages, data or scientific settings require a new output directory. Resuming with one instead of two CUDA workers preserves matching fits and records the new device assignment. `--dry-run` prints the study scope without loading recordings or training. `report/status.json` and `queue.json` contain current progress, failures and decisions; `startup.json` records each worker's first new completed fit and physical GPU UUID.

Download `report/` for analysis. It contains `accuracy_table.csv`, `subject_metrics.csv`, `seed_metrics.csv`, `paired_statistics.csv`, `summary.json`, dataset accuracy SVGs and per-job raw exports. Mean/SD/median/quartiles/IQR use equally weighted subject means after averaging the declared seeds. Error bars are between-subject sample SD. Paired intervals use subjects as units; Holm correction includes all planned AGFL-variant/baseline/metric comparisons within a dataset. `artifacts/` holds checkpoints, source snapshots and queue work directories.

Rebuild the tables and plots from a complete or downloaded study folder:

```bash
python main.py study --output-dir results/agfl-three-methods-two-seeds --report-only
```

Complete missing checkpoint diagnostics separately (the normal study already queues these automatically):

```bash
python main.py study --output-dir results/agfl-three-methods-two-seeds --diagnostics-only --devices auto
```

AGFL additions stay in `attentions/agfl.py`. `--graph-mode direct|projected|landmark` selects graph construction and `--riemann-scope none|zero` selects the covariance conditioning used in this study. The all-orders implementation remains available for replay of older configurations and is not scheduled. The covariance path uses shrinkage-regularized per-electrode feature covariance over the **entire trial**, log-Euclidean coordinates, and bounded learned diagonal gates on each order's `W`. Its matrix-log derivative handles repeated eigenvalues explicitly. Landmark graphs use eight consecutive channel groups, learned queries/keys, positive electrode/group routing and a learned blend with direct routing, followed by sparsification and row normalization. The Nyströmformer baseline retains its pseudoinverse construction. Group memberships and covariance gate summaries accompany graph exports.

Classical recipes are explicit in `baselines.py`: MNE multiclass CSP with OAS, 4/6/8 components and shrinkage LDA; OAS covariance, a training-only affine-invariant reference mean, tangent-space standardization and logistic regression with C in 0.01/0.1/1/10. Candidate choice uses validation log loss and identical training/validation/test trial IDs. These are new matched baseline fits; externally supplied nine-subject aggregate scores are not inserted into the study tables. Existing dependencies supply all required operations.

### Individual comparisons

Run from this checkout in your Python environment. Examples use a CUDA GPU; `--device cpu` selects CPU. No Python edits are needed to select subjects or attentions.

```bash
python main.py run --dataset bci_iv2a --model mctgnet \
  --data-dir ../BCI_IV2a --attentions agfl mha --subjects all \
  --seeds 0 --device cuda --output-dir results/bci-mctgnet
```

```bash
python main.py run --dataset openbmi --model mctgnet \
  --data-dir ../OpenBMI --attentions agfl mha --subjects 1-15 \
  --seeds 0 --device cuda --exports metrics predictions graphs \
  --output-dir results/openbmi-first15
```

Use `--subjects all` for all 54 OpenBMI participants, or a list such as `--subjects 1 4 9`. Every attention: `--attentions agfl mha performer linformer nystromformer`. A smoke run can use `--subjects 1 --seeds 0 --epochs 2` and a separate output folder. `--dry-run` prints the plan without loading recordings/training; `python main.py run --help` lists options.

The common default recipe uses AdamW, learning rate 0.001, weight decay 0.0001, batch size 16, at most 300 epochs, five warmup epochs then cosine decay, and patience 50 after a minimum 25 epochs. Segment recombination is optional. Selection uses validation loss, unlike upstream test-accuracy selection.

Matching fits are **overwritten by default**. `--resume` reuses only completed fits with matching source, package versions, data, splits and settings; interrupted fits restart. Missing graphs use checkpoint inference rather than retraining. Choose a new output folder when changing dataset, attention list, subject cohort or seeds.

## Saved checkpoints

Checkpoints are saved by default. `--no-checkpoints` still scores selected weights in memory but prevents later replay/export. Pass the full experiment directory containing both `report/` and `artifacts/`:

```bash
python main.py evaluate results/bci-mctgnet --device cuda
```

```bash
python main.py export results/bci-mctgnet --device cuda --partition validation
```

Both accept subject/attention/seed subsets and a relocated `--data-dir`. Export verifies predictions, saves electrode routing/propagation measurements and evaluates removing AGFL order two without retraining. These are numerical exports, not plots. Changed source requires `--allow-source-change` and successful probability/predicted-class replay.

## Outputs

- `report/plan.json`, `status.json`: settings, provenance, requested cohort, completion and failures.
- `report/seed_metrics.csv`, `subject_metrics.csv`, `cohort_metrics.csv`: per-fit metrics, seed means/SD within subject, cohort means/between-subject SD.
- `report/paired_statistics.csv`: AGFL-minus-baseline differences, paired-subject bootstrap 95% intervals, two-sided Wilcoxon tests and Holm correction over planned attention/metric comparisons. Unavailable comparisons remain pending.
- `report/runs/<dataset>/mctgnet/<attention>/<subject>/seed_<n>/`: configuration, exact split, fitted normalization, history, `predictions.npz`, `result.json`, and failures when applicable.
- Optional `diagnostics/graphs.npz` and `manifest.json` within that run: routing, class/trial identities, branch/ablation measurements and calculation definitions. Self-edges remain in exports; off-diagonal analysis masks them without renormalization.
- Matching `artifacts/runs/.../checkpoint.pt`: selected weights with their configuration, split and normalization. `artifacts/source/` preserves the public training source.

Copy `report/` for independent analysis without models or recordings. Tables/status update after each fit. Accuracy, macro F1 and ROC-AUC are fractions; multiply accuracy/differences by 100 for percent/percentage points. Multiclass AUC uses macro one-versus-rest. Average seeds within each subject before averaging subjects equally. A 15-subject run is an explicit subset; missing requested fits do not produce a complete cohort score.

Exit codes: **0** all requested work complete; **1** error/partial experiment; **130** interrupted. Inspect `status.json` before using a cohort result.

Reference: [MCTGNet paper](https://doi.org/10.3390/bioengineering12070775), [released implementation](https://github.com/huangt126/MCTGNet). See `model_mctgnet.py` and source notices for the pinned reference and adaptation.
