# AGFL research framework

A configurable framework for comparing Adaptive Graph Filter Layer (AGFL)
attention with MHA, Performer, Linformer and Nyströmformer in EEG and ECG
classification. Choose a backbone and an attention mechanism independently;
the selected attention runs inside that backbone.

EEG attention connects electrodes. ECG attention connects time steps or time
patches. BCI Competition IV 2a participants are trained individually.

## Models and attentions

| Selection | Available keys |
|---|---|
| Backbone (`--model`) | `eegnet`, `eegencoder`, `dstseegencoder`, `conformer`, `signal_transformer`, `atcnet` (EEG only) |
| Attention (`--attention`) | `agfl`, `mha`, `performer`, `linformer`, `nystromformer` |
| Dataset | `eeg`, `ecg`, `npz_eeg`, `npz_ecg`, `bci_atcnet` |
| Backbone settings | `model_options` |
| Attention settings | `attention_options` |

MHA is the base attention. The general backbones have separate EEG and ECG variants; the pretrained ATCNet adaptation supports EEG only.

## Environment

Use **Python 3.12 or newer**. Run the commands in this guide from the
repository root. Create and activate a virtual environment, then install the
package and plotting dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
```

For training without figures, `python -m pip install -e .` is sufficient.
The supplied presets use CUDA and require a compatible GPU and CUDA-enabled
PyTorch installation. For CPU execution, add `--set device=cpu` to a training
command and use `--device cpu` for checkpoint diagnostics.

## Download BCI Competition IV 2a

1. Open the [official competition page](https://www.bbci.de/competition/iv/#download),
   review the dataset attribution terms and agree to them.
2. In the [download area](https://bbci.de/competition/iv/download/), choose
   **Data sets 2a → GDF files zipped** (about 420 MB). The archive is
   [`BCICIV_2a_gdf.zip`](https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip).
3. Put the extracted `.gdf` recordings directly in a folder named `ml`
   **beside the AGFL checkout**. From the repository root, replace the archive
   path below with the location of your downloaded file:

```bash
mkdir -p ../ml
unzip -j /path/to/BCICIV_2a_gdf.zip '*.gdf' -d ../ml
```

The `-j` option removes archive subdirectories so the loader can find
`../ml/A01T.gdf` directly. The default EEG experiments need `A01T.gdf` through
`A09T.gdf`; a single-subject run needs only that subject's recording.

For T-to-E session-transfer evaluation, also keep `A01E.gdf` through
`A09E.gdf`. Download **Data sets 2a → labels** from the official
[evaluation-labels page](https://www.bbci.de/competition/iv/results/#labels)
([`true_labels.zip`](https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip))
and extract the evaluation label files into the same `ml` folder:

```bash
unzip -j /path/to/true_labels.zip '*E.mat' -d ../ml
```

These `A01E.mat` through `A09E.mat` files must contain the official `classlabel`
variable. The loader reads signals from GDF recordings and evaluation labels
from these MAT files. T-only experiments do not need the evaluation labels.

### Dataset locations

Commands below run from the repository root. The default relative layout is:

```text
workspace/
  AGFL/
  ml/
    A01T.gdf ... A09T.gdf    required for all-subject T-session experiments
    A01E.gdf ... A09E.gdf    also required for T-to-E evaluation
    A01E.mat ... A09E.mat    official labels for T-to-E evaluation
  mit-bih-arrhythmia-database-1.0.0/
    *.hea, *.dat, *.atr
```

Raw datasets are not distributed with the repository. Set `data.data_dir` to
your own location; paths resolve from the working directory. With this layout,
use `--set data.data_dir=../ml`. If labels are stored separately, also set
`--set data.labels_dir=../official-labels` to their directory.

## Inspect the configuration

```bash
python main.py list
python main.py presets
python main.py plan --preset eeg --model eegnet --attention agfl \
  --set 'data.subjects=[1]'
```

`plan` prints resolved settings without loading recordings or training.
Explicit preset values override defaults, so inspect the resolved configuration
when switching between presets. `--set KEY=VALUE` accepts JSON values; quote
lists and objects to prevent shell expansion.

## Train one model

EEGNet with AGFL on BCI IV 2a:

```bash
python main.py run --preset eeg --model eegnet --attention agfl \
  --set data.data_dir=../ml \
  --output-dir results/eegnet-eeg
```

This trains all nine subjects **separately**, using seeds 0–4: 45 fits. To
train one subject with one seed instead:

```bash
python main.py run --preset eeg --model eegnet --attention agfl --seeds 0 \
  --set data.data_dir=../ml --set 'data.subjects=[1]' \
  --output-dir results/eegnet-subject
```

Change `--model` or `--attention` independently. Use `--set KEY=VALUE` for
other settings, for example `--set training.epochs=100`.

For ECG, place the MIT-BIH Arrhythmia Database `.hea`, `.dat` and `.atr` files
in `../mit-bih-arrhythmia-database-1.0.0`, then launch Conformer with AGFL:

```bash
python main.py run --preset ecg --model conformer --attention agfl \
  --set data.data_dir=../mit-bih-arrhythmia-database-1.0.0 \
  --output-dir results/conformer-ecg
```

ECG splits are grouped by patient. The task maps `N` to class 0 and
`V/A/L/R/F` to class 1; it is not the AAMI five-class benchmark.

## Compare attentions within one model

```bash
python main.py sweep --preset eeg-comparison --model eegnet \
  --set data.data_dir=../ml \
  --output-dir results/eegnet-attentions
```

This compares all five attentions on the selected backbone: nine subjects ×
five seeds × five attentions = 225 fits. Add `--seeds 0` and
`--set 'data.subjects=[1]'` for a smaller comparison. Use `ecg-comparison` for
ECG.

For custom experiments, supply JSON or TOML with `--config experiment.json`.
A single run specifies `model`, `attention`, `dataset`, `data`, `model_options`,
`attention_options`, `training`, `seeds` and `output_dir` as needed. A sweep
contains a `base` object and an `experiments` list of overrides.

## EEG session-transfer evaluation

The default `eeg` preset uses a stratified 60/20/20 split of each participant's
T-session trials. For training/validation on T and held-out testing on E:

```bash
python main.py run --preset eeg-session --model eegnet --attention agfl \
  --set data.data_dir=../ml \
  --output-dir results/eegnet-session
```

This uses the evaluation labels placed beside the GDF files in the download
instructions. If labels are elsewhere, add `--set data.labels_dir=/path/to/labels`.

## Results and plots

Pass a session root to `--output-dir`, for example `results/eegnet-eeg`.
Results are organized as follows:

```text
results/eegnet-eeg/
  report/
    runs/              settings, splits, histories, predictions, metrics
    analysis/          summary tables and result figures
    diagnostics/       signal, embedding and attention figures
  artifacts/           training runs and model checkpoints
```

After training, use the same session path for the following two independent
steps. Replace `results/eegnet-eeg` if you selected another output directory.

**Checkpoint diagnostics:** needs the checkpoints and matching recordings.

```bash
python main.py diagnose-session results/eegnet-eeg \
  --device cuda --partition validation --embedding tsne
```

**Result tables and plots:** reads saved results, histories and predictions.

```bash
python main.py analyze results/eegnet-eeg --plots
```

Open `report/analysis/report.md` for tables and
`report/analysis/figures/index.md` for the PNG/PDF figures. Each completed
checkpoint diagnostic has an `index.md` under `report/diagnostics/`.
Omit `--plots` for tables only. Add `--report` to a training command to run
both reporting steps automatically after training.

## Rerunning an experiment

`run` and `sweep` overwrite matching seed artifacts by default. Interrupted
fits restart from epoch 1; manual deletion is unnecessary. Add
`--skip-completed` to retain completed fits whose recorded identities match.
This does not resume unfinished optimizer states. Use a new output directory
to keep results from different configurations. Regenerate reports after
replacing runs.

## Pretrained spatial ATCNet comparison

The `atcnet` backbone reuses subject-specific weights from
[EEG-ATCNet](https://github.com/Altaheri/EEG-ATCNet/tree/65162fb359ea46a2f62c885a9987247ab491ee7a).
It removes the original temporal MHA branches and inserts the selected spatial
attention before the electrode-spanning convolution. Convolution/TCN weights,
BatchNorm statistics and backbone dropout remain frozen. The new spatial layer
and, by default, the five classifier heads are adapted identically in each arm.
The original pretrained accuracy is not assumed to survive this change.

First prepare the nine converted checkpoint files. Download the upstream run-1
`subject-1.h5` through `subject-9.h5` into a directory of your choice, then use
an existing Python environment with NumPy and h5py for this weight-only export:

```bash
python agfl/models/atcnet/convert_weights.py \
  --source-dir "/path/to/EEG-ATCNet/results/saved models/run-1" \
  --output-dir assets/atcnet
```

The exporter verifies the pinned upstream hashes. Training uses the existing
PyTorch environment and does not require TensorFlow or h5py. If a prepared
`assets/atcnet` bundle was supplied, reuse it directly.

Download/verify the **structured native MAT recordings** using an existing
SSL-enabled Python. Preparation uses only the standard library and can run
independently with Python 3.7 or newer:

```bash
python3 agfl/studies/prepare_article_assets.py --atcnet-dir assets/atcnet
```

Already prepared native recordings in the sibling
`AGFL-inm/assets/published-covariance/recordings` directory are verified and copied
before any download. Use `--reuse-recordings-dir /path/to/native-recordings` for
another location. The other project is left unchanged. If Python HTTPS is
unavailable, existing system `curl` candidates are checked in an isolated library
environment before use. No packages are installed. HTTPS certificate checks and
pinned file checksums are retained. `--offline` verifies prepared files without
SSL or `curl`. Training continues to require the existing Python 3.12+ environment.

These are different from the label-only `AxxE.mat` files used alongside GDF.
Native ATCNet inputs retain all 288 trials per session, use the author's
1125-sample crop and all-T StandardScaler contract, and add no bandpass or
second normalization. Pretraining/scaling overlaps the later T-validation
subset, and historical E-based checkpoint selection is unknown. This is an
exploratory pretrained transfer comparison, not independent confirmation.

Run the cluster admission and paired all-nine-subject experiment in the existing
GPU environment, from this repository root:

```bash
python -m agfl.models.atcnet.preflight --asset-dir assets/atcnet --device cuda --train-classifier
python -m agfl.studies.article_atcnet \
  --asset-dir assets/atcnet --data-dir assets/atcnet/recordings \
  --output-dir results/atcnet-spatial \
  --subjects 1 2 3 4 5 6 7 8 9 --seeds 0 1 2 3 4 --device cuda
```

Generate compact checkpoint diagnostics separately:

```bash
python -m agfl.studies.article_atcnet_report diagnose results/atcnet-spatial --device cuda
```

Generate result plots separately:

```bash
python -m agfl.studies.article_atcnet_report plots results/atcnet-spatial
```

Every headline EEG score averages seeds within each of all nine participants,
then participants equally. Incomplete subjects/seeds remain Pending. Checkpoints
stay in `artifacts/`; downloadable tables and cohort plots are in `report/`.
The experiment reruns matching fits by default. `--skip-completed` reuses only
matching source, environment, configuration, dataset and split identities.
