"""Pinned native BCI IV-2a inputs for exploratory pretrained ATCNet transfer.

This deliberately differs from the filtered GDF ``eeg`` dataset. Native MAT
trial indexing, unfiltered microvolt values, artifact retention and all-T
normalization reproduce the published checkpoint's input contract. The scaler
and pretrained backbone have seen T-session adaptation-validation inputs, so
that validation is not independent of pretraining. Historical E-session use
for checkpoint selection is unknown; results must remain exploratory.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .base import SignalDataset, source_fingerprint
from .registry import register_dataset


CHANNEL_NAMES = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
                 "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
CLASS_NAMES = ["left hand", "right hand", "both feet", "tongue"]
NATIVE_SLICE = (375, 1500)
NORMALIZATION_SHUFFLE_SEED = 42
PROTOCOL_VERSION = "bci-atcnet-native-all-T-scaler-v1"

# Audited structured MAT bytes from the native EEG-ATCNet data distribution.
# Label-only competition MAT files do not satisfy this contract.
RECORDING_SHA256 = {
    "A01T.mat": "054f02e70cf9c4ada1517e9b9864f45407939c1062c6793516585c6f511d0325",
    "A01E.mat": "53d415f39c3d7b0c88b894d7b08d99bcdfe855ede63831d3691af1a45607fb62",
    "A02T.mat": "5ddd5cb520b1692c3ba1363f48d98f58f0e46f3699ee50d749947950fc39db27",
    "A02E.mat": "d63c454005d3a9b41d8440629482e855afc823339bdd0b5721842a7ee9cc7b12",
    "A03T.mat": "7e731ee8b681d5da6ecb11ae1d4e64b1653c7f15aad5d6b7620b25ce53141e80",
    "A03E.mat": "d4229267ec7624fa8bd3af5cbebac17f415f7c722de6cb676748f8cb3b717d97",
    "A04T.mat": "15850d81b95fc88cc8b9589eb9b713d49fa071e28adaf32d675b3eaa30591d6e",
    "A04E.mat": "81916dff2c12997974ba50ffc311da006ea66e525010d010765f0047e771c86a",
    "A05T.mat": "77387d3b669f4ed9a7c1dac4dcba4c2c40c8910bae20fb961bb7cf5a94912950",
    "A05E.mat": "8b357470865610c28b2f1d351beac247a56a856f02b2859d650736eb2ef77808",
    "A06T.mat": "4dc3be1b0d60279134d1220323c73c68cf73799339a7fb224087a3c560a9a7e2",
    "A06E.mat": "bf67a40621b74b6af7a986c2f6edfff7fc2bbbca237aadd07b575893032998d1",
    "A07T.mat": "43b6bbef0be78f0ac2b66cb2d9679091f1f5b7f0a5d4ebef73d2c7cc8e11aa96",
    "A07E.mat": "b9aaec73dcee002fab84ee98e938039a67bf6a3cbf4fc86d5d8df198cfe4c323",
    "A08T.mat": "7a4b3bd602d5bc307d3f4527fca2cf076659e94aca584dd64f6286fd413a82f2",
    "A08E.mat": "0eedbd89790c7d621c8eef68065ddecf80d437bbbcf60321d9253e2305f294f7",
    "A09T.mat": "b28d8a262c779c8cad9cc80ee6aa9c5691cfa6617c03befe490a090347ebd15c",
    "A09E.mat": "5d79649a42df9d51215def8ffbdaf1c3f76c54b88b9bbaae721e8c6fd972cc36",
}


def _integer(value, name):
    scalar = np.asarray(value)
    if scalar.size != 1:
        raise ValueError(f"Native MAT {name} must be one integer scalar")
    try:
        number = float(scalar.reshape(-1)[0])
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Native MAT {name} must be one finite integer scalar") from error
    if not np.isfinite(number) or not number.is_integer():
        raise ValueError(f"Native MAT {name} must be one finite integer scalar")
    return int(number)


def _field(record, name):
    try:
        return record[name]
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Native MAT run is missing usable field {name!r}") from error


def _recording(path, subject_id, session):
    """Read one pinned native file; no GDF offset/filter approximations."""
    source = source_fingerprint(path)
    expected = RECORDING_SHA256[path.name]
    if source["sha256"] != expected:
        raise ValueError(f"Native MAT checksum differs: {path.name}; use the pinned structured MAT source")
    mat = loadmat(path, struct_as_record=True, squeeze_me=False)
    if "data" not in mat:
        raise ValueError(f"{path.name} must contain the native 'data' run structs, not only class labels")
    runs = mat["data"]
    if runs.ndim != 2 or runs.shape[0] != 1:
        raise ValueError(f"{path.name}: native data must be a row of run structs")
    values, labels, trial_ids, run_ids, artifacts, run_metadata = [], [], [], [], [], []
    for run_index in range(runs.size):
        record = runs[0, run_index][0, 0]
        continuous = np.asarray(_field(record, "X"))
        starts = np.asarray(_field(record, "trial")).reshape(-1)
        raw_labels = np.asarray(_field(record, "y")).reshape(-1)
        flags = np.asarray(_field(record, "artifacts")).reshape(-1)
        if continuous.ndim != 2 or continuous.shape[1] < 22:
            raise ValueError(f"{path.name} run {run_index + 1}: at least 22 channels are required")
        if not (len(starts) == len(raw_labels) == len(flags)):
            raise ValueError(f"{path.name} run {run_index + 1}: trial/label/artifact counts differ")
        if _integer(_field(record, "fs"), "sampling rate") != 250:
            raise ValueError(f"{path.name}: the pretrained model requires native 250 Hz inputs")
        run_metadata.append({"run_index_1based": run_index + 1,
                             "continuous_shape": list(continuous.shape), "trial_count": len(starts)})
        for within_run, (stored_start, raw_label, artifact) in enumerate(zip(starts, raw_labels, flags), 1):
            start = _integer(stored_start, "trial start")
            label = _integer(raw_label, "class label")
            flag = _integer(artifact, "artifact flag")
            trial_id = f"{subject_id}:{session}:r{run_index + 1:02d}:t{within_run:03d}"
            if label not in (1, 2, 3, 4):
                raise ValueError(f"{trial_id}: expected a class label in 1..4")
            # Native code slices a 1750-sample outer trial then [375:1500].
            # Stored a_trial is used directly as a Python index, without -1.
            if start < 0 or start + 1750 > len(continuous):
                raise ValueError(f"{trial_id}: incomplete native outer trial window")
            trial = continuous[start + NATIVE_SLICE[0]:start + NATIVE_SLICE[1], :22].T.copy()
            if not np.isfinite(trial).all():
                raise ValueError(f"{trial_id}: nonfinite native input values")
            values.append(trial)
            labels.append(label - 1)
            trial_ids.append(trial_id)
            run_ids.append(f"{subject_id}{session}:r{run_index + 1:02d}")
            artifacts.append(flag != 0)
    if len(values) != 288:
        raise ValueError(f"{path.name}: expected all 288 native trials, found {len(values)}")
    label_array = np.asarray(labels, dtype=np.int64)
    if np.bincount(label_array, minlength=4).tolist() != [72, 72, 72, 72]:
        raise ValueError(f"{path.name}: expected 72 trials for each of the four native classes")
    if source_fingerprint(path) != source:
        raise ValueError(f"Native source changed while being read: {path.name}")
    return (np.stack(values), label_array, trial_ids, run_ids, artifacts,
            {"source": source, "runs": run_metadata})


def _native_normalization(training):
    """Replay the author's shuffle(42) and per-channel StandardScaler exactly."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils import shuffle

    order = shuffle(np.arange(len(training)), random_state=NORMALIZATION_SHUFFLE_SEED)
    mean = np.empty((22, 1125), dtype=np.float64)
    scale = np.empty_like(mean)
    for channel in range(22):
        scaler = StandardScaler().fit(training[order, channel, :])
        mean[channel], scale[channel] = scaler.mean_, scaler.scale_
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Native all-T normalization produced invalid statistics")
    return mean, scale


def _array_sha256(value):
    return hashlib.sha256(np.asarray(value, dtype="<f8").tobytes(order="C")).hexdigest()


@register_dataset("bci_atcnet", "eeg", {
    "data_dir": "assets/atcnet/recordings", "subject": 1, "normalization": "none",
}, "Native all-T-normalized BCI IV-2a MAT inputs for exploratory pretrained ATCNet transfer",
    experiment_defaults={"split": {"protocol": "session", "validation_within_train": 0.2}})
def load_bci_atcnet(config):
    """One subject, 288 native T trials followed by 288 independent-session E trials.

    ``normalization='none'`` disables additional engine normalization. Native
    all-T scaler replay is always performed here and disclosed in metadata.
    E inputs/labels are loaded only for the declared final session evaluation;
    they do not fit the scaler or enter adaptation checkpoint selection.
    """
    subject = config["subject"]
    if type(subject) is not int or not 1 <= subject <= 9:
        raise ValueError("bci_atcnet data.subject must be one integer from 1 to 9")
    if config["normalization"] != "none":
        raise ValueError("bci_atcnet requires normalization='none'; native all-T scaling is owned by the loader")
    subject_id = f"A{subject:02d}"
    root = Path(config["data_dir"]).expanduser().resolve()
    recordings = {session: _recording(root / f"{subject_id}{session}.mat", subject_id, session)
                  for session in ("T", "E")}
    mean, scale = _native_normalization(recordings["T"][0])
    values, labels, ids, sessions, runs, flags = [], [], [], [], [], []
    for session in ("T", "E"):
        x, y, trial_ids, run_ids, artifacts, _ = recordings[session]
        values.append(((x - mean[None, :, :]) / scale[None, :, :]).astype(np.float32))
        labels.append(y)
        ids.extend(trial_ids)
        sessions.extend([session] * len(y))
        runs.extend(run_ids)
        flags.extend(artifacts)
    fit_ids = recordings["T"][2]
    normalizer = {
        "fit_session": "T", "fit_count": len(fit_ids), "fit_trial_ids": fit_ids,
        "fit_trial_ids_sha256": hashlib.sha256("\n".join(fit_ids).encode()).hexdigest(),
        "source_sha256": recordings["T"][5]["source"]["sha256"],
        "shuffle_seed": NORMALIZATION_SHUFFLE_SEED,
        "transform": "per-channel/per-timepoint all-T StandardScaler population-statistics replay",
        "statistics_shape": [22, 1125], "statistics_dtype": "float64",
        "mean_sha256_float64_le_c": _array_sha256(mean),
        "scale_sha256_float64_le_c": _array_sha256(scale),
        "includes_adaptation_validation_inputs": True, "uses_E_inputs_or_labels": False,
    }
    return SignalDataset(np.concatenate(values), np.concatenate(labels),
                         np.full(len(ids), subject_id), ids, {
        "dataset": "bci_atcnet", "modality": "eeg", "num_classes": 4,
        "subject_id": subject_id, "sampling_rate": 250, "channel_names": CHANNEL_NAMES,
        "label_names": CLASS_NAMES, "sample_sessions": sessions, "sample_runs": runs,
        "sample_artifacts": flags, "sources": [recordings[s][5]["source"] for s in ("T", "E")],
        "protocol_version": PROTOCOL_VERSION, "preprocessing": dict(config),
        "native_input_contract": {
            "source_format": "EEG-ATCNet structured MAT data/run structs",
            "units": "microvolts without conversion", "channel_selection": "first 22 source columns",
            "trial_indexing": "stored a_trial used directly as Python start; no +/-1 offset",
            "outer_window_samples": 1750, "slice_from_stored_start": list(NATIVE_SLICE),
            "filtering": "none", "rereference": "none", "resampling": "none",
            "artifact_policy": "include all 288 trials per session, including marked artifacts",
            "native_normalization": normalizer, "additional_engine_normalization": "none",
        },
        "artifact_count_by_session": {s: sum(recordings[s][4]) for s in ("T", "E")},
        "adaptation_protocol": "exploratory published-checkpoint transfer; not independent confirmation",
        "pretraining_disclosures": {
            "backbone_pretraining_saw_all_T_trials": True,
            "all_T_scaler_includes_adaptation_validation_inputs": True,
            "adaptation_validation_independent_of_pretraining": False,
            "historical_checkpoint_E_selection_excluded": False,
            "historical_checkpoint_E_selection_history": "unknown",
            "confirmatory_generalization_claim_supported": False,
        },
    })
