"""BCI Competition IV-2a: cue-aligned, individually loaded subject sessions.

Reads either the native structured AxxT/AxxE MAT recordings or the original GDF
recordings with official classlabel MAT sidecars. This is the new MCTGNet input
protocol; historical ATCNet indexing/scaling remains in the archived pipeline.
"""
from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.signal import butter, resample_poly, sosfiltfilt


CHANNEL_NAMES = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
                 "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]
CLASS_NAMES = ["left_hand", "right_hand", "both_feet", "tongue"]
PROTOCOL_VERSION = "bci-iv2a-mctgnet-cue-v1"


def _settings(options):
    options = dict(options or {})
    start, stop = float(options.get("crop_start", 0.5)), float(options.get("crop_end", 4.0))
    rate = float(options.get("sampling_rate", 250.0))
    if not all(math.isfinite(x) for x in (start, stop, rate)) or not 0 <= start < stop <= 4:
        raise ValueError("Require 0 <= crop_start < crop_end <= 4 seconds after the imagery cue")
    if (rate <= 0 or round((stop - start) * rate) < 1
            or not math.isclose((stop - start) * rate, round((stop - start) * rate), abs_tol=1e-7)):
        raise ValueError("sampling_rate must give a positive whole number of crop samples")
    band = options.get("bandpass", [4.0, 38.0])
    if band is not None:
        if not isinstance(band, (list, tuple)) or len(band) != 2:
            raise ValueError("bandpass must be [low_hz, high_hz] or null")
        band = [float(x) for x in band]
        if not all(math.isfinite(x) for x in band) or not 0 < band[0] < band[1] < rate / 2:
            raise ValueError("bandpass must lie strictly between zero and the target Nyquist frequency")
    reference = options.get("reference", "none")
    policy = options.get("artifact_policy", "include")
    if reference not in {"none", "average"} or policy not in {"include", "exclude"}:
        raise ValueError("reference must be none/average and artifact_policy must be include/exclude")
    return {"crop_start": start, "crop_end": stop, "sampling_rate": rate,
            "bandpass": band, "reference": reference, "artifact_policy": policy,
            "filter_order": 4, "filter_scope": "trial", "filter_phase": "offline_zero_phase",
            "crop_interval": "[start,end)", "normalization": "none_in_loader"}


def _integer(value, name):
    value = np.asarray(value)
    if value.size != 1:
        raise ValueError(f"{name} must be one finite integer")
    try:
        number = float(value.reshape(-1)[0])
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be one finite integer") from error
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{name} must be one finite integer")
    return int(number)


def _field(record, name, default=None):
    if isinstance(record, dict):
        return record.get(name, default)
    if isinstance(record, np.void) and record.dtype.names and name in record.dtype.names:
        return record[name]
    return getattr(record, name, default)


def _source_info(path):
    path = Path(path).resolve()
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Source changed while hashing: {path}")
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": after.st_size,
            "mtime_ns": after.st_mtime_ns}


def _check_source(source):
    stat = Path(source["path"]).stat()
    if (stat.st_size, stat.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
        raise RuntimeError(f"Source changed while loading: {source['path']}")


def _mat_fields(path):
    try:
        return {name for name, _, _ in whosmat(path)}
    except (ValueError, NotImplementedError) as error:
        raise ValueError(f"{path.name}: use the original scipy-readable MAT recording, not a v7.3/HDF5 export") from error


def _one_file(paths, description):
    paths = sorted({Path(path).resolve() for path in paths})
    if len(paths) != 1:
        if not paths:
            raise FileNotFoundError(f"Missing {description}")
        raise ValueError(f"Ambiguous {description}; leave one source copy in data-dir: {paths}")
    return paths[0]


def _prepare_epoch(epoch, source_rate, settings):
    values = np.asarray(epoch, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("EEG epoch must contain finite [electrode,time] values")
    if settings["reference"] == "average":
        values = values - values.mean(axis=0, keepdims=True)
    if settings["bandpass"] is not None:
        if settings["bandpass"][1] >= source_rate / 2:
            raise ValueError("bandpass exceeds the source Nyquist frequency")
        sos = butter(settings["filter_order"], settings["bandpass"], fs=source_rate,
                     btype="bandpass", output="sos")
        values = sosfiltfilt(sos, values, axis=-1)
    if not math.isclose(source_rate, settings["sampling_rate"]):
        ratio = Fraction(settings["sampling_rate"] / source_rate).limit_denominator(100000)
        if not math.isclose(float(ratio), settings["sampling_rate"] / source_rate, rel_tol=1e-9):
            raise ValueError("Cannot represent the requested resampling ratio accurately")
        values = resample_poly(values, ratio.numerator, ratio.denominator, axis=-1)
    expected = round((settings["crop_end"] - settings["crop_start"]) * settings["sampling_rate"])
    if values.shape[-1] != expected or not np.isfinite(values).all():
        raise ValueError("Preprocessing produced the wrong epoch length or nonfinite values; no padding is performed")
    result = values.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("EEG values overflowed the float32 model input format")
    return result


def _valid_gdf_samples(values):
    valid = np.isfinite(values).all(axis=0)
    # BioSig GDF gaps can decode as 100 repeated simultaneous digital minima.
    minima = np.where(np.isfinite(values), values, np.inf).min(axis=1, keepdims=True)
    sentinel = valid & np.all(values == minima, axis=0)
    edges = np.diff(np.r_[False, sentinel, False].astype(np.int8))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if stop - start >= 100:
            valid[start:stop] = False
    return valid


def _load_mat(path, subject, session, settings):
    source = _source_info(path)
    mat = loadmat(path, simplify_cells=True)
    if "data" not in mat:
        raise ValueError(f"{path.name} is a label sidecar, not a structured recording")
    records = mat["data"]
    if isinstance(records, dict):
        records = [records]
    else:
        records = np.asarray(records)
        if records.dtype.kind not in {"O", "V"}:
            raise ValueError(f"{path.name}: expected native run structs with X/trial/y/fs, not a preprocessed data tensor")
        records = records.reshape(-1)
    if any(not (isinstance(record, (dict, np.void)) or hasattr(record, 'trial')) for record in records):
        raise ValueError(f"{path.name}: data must contain native run structs with X/trial/y/fs")
    epochs, labels, runs, sample_ids, excluded, seen_labels = [], [], [], [], [], []
    artifact_count, run_counts, flags_complete = 0, [], True
    for run_index, record in enumerate(records, 1):
        starts = np.asarray(_field(record, "trial", [])).reshape(-1)
        targets = np.asarray(_field(record, "y", [])).reshape(-1)
        original_flags = _field(record, "artifacts")
        if len(starts) and original_flags is None:
            flags_complete = False
            if settings['artifact_policy'] == 'exclude':
                raise ValueError(f'{path.name}, run {run_index}: artifact exclusion requires original expert flags')
        flags = np.asarray(np.zeros(len(starts)) if original_flags is None else original_flags).reshape(-1)
        if not (len(starts) == len(targets) == len(flags)):
            raise ValueError(f"{path.name}, run {run_index}: trial/label/artifact counts disagree")
        if not len(starts):
            continue  # The native distribution includes non-task calibration runs.
        data = np.asarray(_field(record, "X"), dtype=np.float64)
        fs = _integer(_field(record, "fs"), "source sampling rate")
        if fs != 250 or data.ndim != 2 or data.shape[1] not in (22, 25):
            raise ValueError(f"{path.name}, run {run_index}: expected 250 Hz [samples,22/25] native data")
        data = data[:, :22].T
        numeric_starts = [_integer(value, "MATLAB trial onset") for value in starts]
        if any(value < 1 for value in numeric_starts) or any(
                right <= left for left, right in zip(numeric_starts, numeric_starts[1:])):
            raise ValueError(f"{path.name}, run {run_index}: trial onsets must be positive and strictly increasing")
        run_counts.append({"run": run_index, "trials": len(starts)})
        offset = round((2.0 + settings["crop_start"]) * fs)
        samples = round((settings["crop_end"] - settings["crop_start"]) * fs)
        for trial_index, (stored, target, flag) in enumerate(zip(starts, targets, flags), 1):
            onset = _integer(stored, "MATLAB trial onset") - 1
            label, artifact = _integer(target, "class label"), _integer(flag, "artifact flag")
            if label not in (1, 2, 3, 4) or artifact not in (0, 1):
                raise ValueError(f"{path.name}: invalid class/artifact value")
            seen_labels.append(label - 1)
            artifact_count += artifact
            trial_id = f"bci_iv2a:A{subject:02d}:{session}:r{run_index:02d}:t{trial_index:03d}"
            start, stop = onset + offset, onset + offset + samples
            reason = None
            if artifact and settings["artifact_policy"] == "exclude":
                reason = "expert_artifact"
            next_trial = numeric_starts[trial_index] - 1 if trial_index < len(numeric_starts) else data.shape[-1]
            if reason is None and (onset < 0 or start < 0 or stop > min(next_trial, data.shape[-1])):
                reason = "out_of_bounds"
            elif reason is None and not np.isfinite(data[:, start:stop]).all():
                reason = "nonfinite"
            if reason:
                excluded.append({"sample_id": trial_id, "reason": reason})
                continue
            epochs.append(_prepare_epoch(data[:, start:stop], fs, settings))
            labels.append(label - 1)
            runs.append(f"A{subject:02d}:{session}:r{run_index:02d}")
            sample_ids.append(trial_id)
    if np.bincount(seen_labels, minlength=4).tolist() != [72, 72, 72, 72]:
        raise ValueError(f"{path.name}: expected 288 source trials, 72 per class, before exclusions")
    _check_source(source)
    return epochs, labels, runs, sample_ids, [source], {"source_format": "structured_mat",
        "source_trials": len(seen_labels), "expert_artifact_trials": artifact_count if flags_complete else None,
        "artifact_flags_complete": flags_complete,
        "excluded": excluded, "run_counts": run_counts,
        "onset_convention": "MATLAB 1-based trial onset converted to 0-based; cue is trial+2 seconds"}


def _load_gdf(path, label_path, subject, session, settings):
    import mne

    source = _source_info(path)
    sources = [source]
    raw = mne.io.read_raw_gdf(str(path), preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    if fs != 250 or len(raw.ch_names) < 22:
        raise ValueError(f"{path.name}: expected at least 22 EEG channels sampled at 250 Hz")
    values = raw.get_data(picks=list(range(22))) * 1e6  # MNE volts -> microvolts.
    valid = _valid_gdf_samples(values)
    events, event_map = mne.events_from_annotations(raw, verbose="ERROR")
    names = {number: str(name) for name, number in event_map.items()}
    coded = [(int(event[0]) - int(raw.first_samp), names[int(event[2])]) for event in events]
    cues = [(position, code) for position, code in coded if code in {"769", "770", "771", "772", "783"}]
    starts = sorted(position for position, code in coded if code == "768")
    run_starts = sorted({position for position, code in coded if code == "32766"})
    rejected = [position for position, code in coded if code == "1023"]
    if len(cues) != 288:
        raise ValueError(f"{path.name}: expected 288 MI cue events, found {len(cues)}")
    if any(right[0] <= left[0] for left, right in zip(cues, cues[1:])):
        raise ValueError(f"{path.name}: MI cue positions must be strictly increasing")
    official = None
    if any(code == "783" for _, code in cues):
        if label_path is None:
            raise FileNotFoundError(f"{path.name} has unknown cues; provide official {path.stem}.mat classlabel labels")
        label_source = _source_info(label_path)
        sidecar = loadmat(label_path, simplify_cells=True)
        official = np.asarray(sidecar.get("classlabel", [])).reshape(-1)
        if len(official) != len(cues) or not np.isin(official, [1, 2, 3, 4]).all():
            raise ValueError(f"{label_path.name}: classlabel must have 288 labels in 1..4")
        sources.append(label_source)
    epochs, labels, runs, sample_ids, excluded, seen_labels = [], [], [], [], [], []
    artifact_count = 0
    offset = round(settings["crop_start"] * fs)
    samples = round((settings["crop_end"] - settings["crop_start"]) * fs)
    for trial_index, (cue, code) in enumerate(cues, 1):
        label = int(official[trial_index - 1]) - 1 if official is not None else int(code) - 769
        if label not in range(4):
            raise ValueError(f"{path.name}: unresolved trial label")
        if official is not None and code != "783" and label != int(code) - 769:
            raise ValueError(f"{path.name}: known cue and external classlabel disagree")
        seen_labels.append(label)
        trial_pos = bisect_right(starts, cue) - 1
        if trial_pos < 0:
            raise ValueError(f"{path.name}: cue has no preceding trial-start event")
        trial_start = starts[trial_pos]
        trial_end = starts[trial_pos + 1] if trial_pos + 1 < len(starts) else values.shape[-1]
        run_pos = bisect_right(run_starts, cue) - 1
        run_end = run_starts[run_pos + 1] if run_pos + 1 < len(run_starts) else values.shape[-1]
        artifact = any(trial_start <= marker < trial_end for marker in rejected)
        artifact_count += int(artifact)
        start, stop = cue + offset, cue + offset + samples
        trial_id = f"bci_iv2a:A{subject:02d}:{session}:cue{trial_index:03d}:s{cue}"
        reason = None
        if artifact and settings["artifact_policy"] == "exclude":
            reason = "expert_artifact"
        elif start < 0 or stop > min(trial_end, run_end, values.shape[-1]):
            reason = "out_of_bounds"
        elif not valid[start:stop].all():
            reason = "nonfinite_or_gdf_gap"
        if reason:
            excluded.append({"sample_id": trial_id, "reason": reason})
            continue
        epochs.append(_prepare_epoch(values[:, start:stop], fs, settings))
        labels.append(label)
        runs.append(f"A{subject:02d}:{session}:r{run_pos + 1:02d}")
        sample_ids.append(trial_id)
    if np.bincount(seen_labels, minlength=4).tolist() != [72, 72, 72, 72]:
        raise ValueError(f"{path.name}: expected 72 source trials per class before exclusions")
    for item in sources:
        _check_source(item)
    return epochs, labels, runs, sample_ids, sources, {"source_format": "gdf",
        "source_trials": len(cues), "expert_artifact_trials": artifact_count, "excluded": excluded,
        "onset_convention": "MNE zero-based sample of cue event 769/770/771/772/783",
        # The source list retains absolute paths; scientific preprocessing metadata
        # uses a location-independent name so a verified dataset can be relocated.
        "external_label_file": label_path.name if official is not None else None}


def find_subject_files(data_dir, subject):
    """Find only the requested subject; structured MAT takes precedence over GDF."""
    if type(subject) is not int or not 1 <= subject <= 9:
        raise ValueError("BCI IV-2a subject must be an integer in 1..9")
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"BCI IV-2a data directory does not exist: {root}")
    output = {}
    for session in ("T", "E"):
        stem = f"A{subject:02d}{session}"
        mats = sorted({p.resolve() for p in root.rglob(stem + ".mat") if p.is_file()})
        recordings = [path for path in mats if "data" in _mat_fields(path)]
        if recordings:
            output[session] = {"recording": _one_file(recordings, stem + " structured MAT recording"), "labels": None}
        else:
            gdf = _one_file(root.rglob(stem + ".gdf"), stem + ".gdf or structured MAT recording")
            labels = [path for path in mats if "classlabel" in _mat_fields(path)]
            output[session] = {"recording": gdf,
                               "labels": _one_file(labels, stem + " classlabel sidecar") if labels else None}
    return output


def load_subject(data_dir, subject, options=None):
    """Return both sessions without fitted normalization or a validation split."""
    settings = _settings(options)
    files = find_subject_files(data_dir, subject)
    all_x, all_y, all_sessions, all_runs, all_ids, sources, session_metadata = [], [], [], [], [], [], {}
    for number, session in enumerate(("T", "E"), 1):
        paths = files[session]
        path = paths["recording"]
        loaded = (_load_mat(path, subject, session, settings) if path.suffix.lower() == ".mat" else
                  _load_gdf(path, paths["labels"], subject, session, settings))
        epochs, labels, runs, ids, source, meta = loaded
        if not epochs or set(labels) != set(range(4)):
            raise ValueError(f"A{subject:02d}{session}: each session must retain trials from all four classes")
        all_x.extend(epochs)
        all_y.extend(labels)
        all_sessions.extend([number] * len(labels))
        all_runs.extend(runs)
        all_ids.extend(ids)
        sources.extend(source)
        session_metadata[session] = {**meta, "retained_trials": len(labels),
                                     "retained_class_counts": np.bincount(labels, minlength=4).tolist()}
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate BCI IV-2a trial identities")
    return {"x": np.stack(all_x).astype(np.float32, copy=False), "y": np.asarray(all_y, dtype=np.int64),
            "sessions": np.asarray(all_sessions, dtype=np.int64), "runs": np.asarray(all_runs, dtype=str),
            "sample_ids": np.asarray(all_ids, dtype=str), "channel_names": list(CHANNEL_NAMES),
            "class_names": list(CLASS_NAMES), "sampling_rate": settings["sampling_rate"],
            "units": "microvolts", "sources": sources,
            "metadata": {"dataset": "bci_iv2a", "subject": subject, "subject_id": f"A{subject:02d}",
                         "protocol_version": PROTOCOL_VERSION, "preprocessing": settings,
                         "original_reference": "left mastoid", "session_roles": {"1": "T", "2": "E"},
                         "channel_selection": "first 22 EEG channels; EOG excluded",
                         "session_details": session_metadata,
                         "montage": "standard_1020", "source_sampling_rate": 250.0}}
