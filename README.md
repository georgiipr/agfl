# AGFL spatial attention in MCTGNet

Compare AGFL, MHA, Performer, Linformer and Nyströmformer on BCI Competition IV-2a or OpenBMI motor imagery. Subjects are trained individually: session 1 supplies training/validation; session 2 is held out. The lowest-validation-loss checkpoint is restored before test evaluation.

The selected layer relates **electrodes before spatial convolution combines them**. Native MCTGNet temporal processing is shared between conditions. This spatial adaptation has its own measured results; published original-model accuracies are not assumed.

## Structure

| File | Responsibility |
|---|---|
| `main.py` | Command-line arguments |
| `handlers.py` | Requested comparisons, output management, summary tables |
| `trainer.py` | Training, checkpoint selection, evaluation, numerical exports |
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

Defaults: four seconds after the cue, trial-local zero-phase 4–38 Hz filtering, original reference, 250 Hz input with anti-aliased OpenBMI resampling, and channel normalization fitted on training trials only. BCI uses 22 EEG channels/four classes; OpenBMI uses 62/two. OpenBMI uses both phases with genuine `y_dec` labels; if online targets are absent, explicitly use `--openbmi-phases offline` and report that smaller protocol.

## Launch

Run from this checkout in your Python environment. Examples use a CUDA GPU; `--device cpu` selects CPU. No Python edits are needed to select subjects or attentions.

```bash
python main.py run --dataset bci_iv2a --model mctgnet \
  --data-dir ../BCI_IV2a --attentions agfl mha --subjects all \
  --seeds 0 1 2 3 4 --device cuda --output-dir results/bci-mctgnet
```

```bash
python main.py run --dataset openbmi --model mctgnet \
  --data-dir ../OpenBMI --attentions agfl mha --subjects 1-15 \
  --seeds 0 1 2 3 4 --device cuda --exports metrics predictions graphs \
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
