"""OpenBMI/Lee2019 motor imagery: original MAT structs, two sessions per subject.

The original release has EEG_MI_train and EEG_MI_test phase structs. Both phases
are requested by default, but each must provide genuine y_dec trial targets.
Use openbmi_phases='offline' explicitly for a distribution without online labels.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt


CLASS_NAMES = ["left_hand", "right_hand"]
PROTOCOL_VERSION = "openbmi-mi-mctgnet-cue-v1"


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
    phases = options.get("openbmi_phases", "both")
    if reference not in {"none", "average"} or phases not in {"offline", "both"}:
        raise ValueError("reference must be none/average; openbmi_phases must be offline/both")
    if options.get("artifact_policy", "include") != "include":
        raise ValueError("OpenBMI MI has no BCI-style expert artifact flags; artifact_policy must be include")
    return {"crop_start": start, "crop_end": stop, "sampling_rate": rate,
            "bandpass": band, "reference": reference, "openbmi_phases": phases,
            "artifact_policy": "include", "filter_order": 4, "filter_scope": "trial",
            "filter_phase": "offline_zero_phase", "crop_interval": "[start,end)",
            "resampling": "scipy.signal.resample_poly with anti-alias FIR",
            "normalization": "none_in_loader"}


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


def _text(value):
    while isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode("utf-8").strip()
    if isinstance(value, np.ndarray) and value.dtype.kind in "US":
        return "".join(value.reshape(-1).tolist()).strip()
    return str(value).strip()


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


def _validate_class_definition(record, path):
    definition = _field(record, "class")
    if definition is None:
        # The original paper calls class definitions y_class; some exports use
        # that name for trial strings. Targets always come from y_dec, not here.
        return "documented_original_mapping:right=1,left=2"
    values = np.asarray(definition, dtype=object)
    if values.shape != (2, 2):
        raise ValueError(f"{path.name}: unrecognized OpenBMI class-definition table")
    for pairs in (values, values.T):
        # MATLAB cell tables can store either code/name or name/code, in rows
        # or columns. Validate the same mapping in all four orientations.
        for code_position in (0, 1):
            mapping = {}
            for pair in pairs:
                try:
                    code = _integer(pair[code_position], "class-definition code")
                    name = _text(pair[1 - code_position]).lower()
                    name = name.replace("_", "").replace(" ", "").replace("-", "").replace("hand", "")
                except ValueError:
                    break
                mapping[code] = name
            if mapping == {1: "right", 2: "left"}:
                return "class:right=1,left=2"
    raise ValueError(f"{path.name}: class definitions differ from original OpenBMI right=1,left=2")


def _load_phase(record, path, subject, session, phase, settings):
    fs = _integer(_field(record, "fs"), "source sampling rate")
    if fs != 1000:
        raise ValueError(f"{path.name}/{phase}: expected original 1000 Hz OpenBMI data, found {fs}")
    values = np.asarray(_field(record, "x"), dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"{path.name}/{phase}: x must be [samples,channels]")
    channel_data = _field(record, "chan")
    if channel_data is None:
        raise ValueError(f"{path.name}/{phase}: chan electrode names are required; channel order is never guessed")
    channels = [_text(item) for item in np.asarray(channel_data, dtype=object).reshape(-1)]
    if len(channels) != values.shape[1] or len({c.casefold() for c in channels}) != len(channels):
        raise ValueError(f"{path.name}/{phase}: chan names must uniquely identify every column of x")
    picks = [i for i, name in enumerate(channels) if not name.casefold().startswith("emg")]
    if len(picks) != 62:
        raise ValueError(f"{path.name}/{phase}: expected 62 named EEG channels, excluding EMG")
    channels = [channels[i] for i in picks]
    values = values.T if picks == list(range(values.shape[1])) else values[:, picks].T
    starts = np.asarray(_field(record, "t", [])).reshape(-1)
    targets = np.asarray(_field(record, "y_dec", [])).reshape(-1)
    if len(starts) != 100 or len(targets) != len(starts) or not np.isin(targets, [1, 2]).all():
        raise ValueError(f"{path.name}/{phase}: require 100 cue onsets with genuine y_dec targets in 1..2. "
                         "Classifier predictions are not accepted as targets. If this distribution lacks online "
                         "targets, explicitly select --openbmi-phases offline; no trials are silently relabeled.")
    if [int(np.sum(targets == code)) for code in (1, 2)] != [50, 50]:
        raise ValueError(f"{path.name}/{phase}: expected 50 right and 50 left source trials")
    numeric_starts = [_integer(value, "MATLAB cue onset") for value in starts]
    if any(value < 1 for value in numeric_starts) or any(
            right <= left for left, right in zip(numeric_starts, numeric_starts[1:])):
        raise ValueError(f"{path.name}/{phase}: cue onsets must be positive and strictly increasing")
    mapping = _validate_class_definition(record, path)
    epochs, labels, runs, ids, excluded = [], [], [], [], []
    offset = round(settings["crop_start"] * fs)
    samples = round((settings["crop_end"] - settings["crop_start"]) * fs)
    for trial, (stored, raw_label) in enumerate(zip(starts, targets), 1):
        onset = _integer(stored, "MATLAB cue onset") - 1
        start, stop = onset + offset, onset + offset + samples
        trial_id = f"openbmi:S{subject:02d}:session{session}:{phase}:t{trial:03d}"
        reason = None
        next_cue = numeric_starts[trial] - 1 if trial < len(numeric_starts) else values.shape[-1]
        if onset < 0 or start < 0 or stop > min(next_cue, values.shape[-1]):
            reason = "out_of_bounds"
        elif not np.isfinite(values[:, start:stop]).all():
            reason = "nonfinite"
        if reason:
            excluded.append({"sample_id": trial_id, "reason": reason})
            continue
        epochs.append(_prepare_epoch(values[:, start:stop], fs, settings))
        labels.append(0 if int(raw_label) == 2 else 1)  # zero-based left,right
        runs.append(f"S{subject:02d}:session{session}:{phase}")
        ids.append(trial_id)
    return epochs, labels, runs, ids, channels, {"phase": phase, "source_trials": len(starts),
        "retained_trials": len(labels), "retained_class_counts": np.bincount(labels, minlength=2).tolist(),
        "excluded": excluded, "target_field": "y_dec", "class_definition": mapping,
        "onset_convention": "MATLAB 1-based cue sample converted to 0-based; exclusive crop end"}


def find_subject_files(data_dir, subject):
    """Find canonical original files in a flat or original sessionN/sN tree."""
    if type(subject) is not int or not 1 <= subject <= 54:
        raise ValueError("OpenBMI subject must be an integer in 1..54")
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"OpenBMI data directory does not exist: {root}")
    files = {}
    for session in (1, 2):
        name = f"sess{session:02d}_subj{subject:02d}_EEG_MI.mat"
        matches = {path.resolve() for path in root.rglob(name) if path.is_file()}
        for path in (root / f"session{session}" / f"s{subject}" / "EEG_MI.mat",
                     root / f"session{session}" / f"s{subject:02d}" / "EEG_MI.mat"):
            if path.is_file():
                matches.add(path.resolve())
        if not matches:
            raise FileNotFoundError(f"Missing {name}; keep original MAT filenames under data-dir, "
                                    f"for example session{session}/s{subject}/{name}")
        if len(matches) != 1:
            raise ValueError(f"Ambiguous OpenBMI session {session}, subject {subject}; leave one source: {sorted(matches)}")
        files[session] = matches.pop()
    return files


def load_subject(data_dir, subject, options=None):
    """Return requested labeled phases from both days; normalization stays in trainer."""
    settings = _settings(options)
    files = find_subject_files(data_dir, subject)
    all_x, all_y, all_sessions, all_runs, all_ids, sources = [], [], [], [], [], []
    phase_details, channel_names = [], None
    phases = [("offline", "EEG_MI_train")]
    if settings["openbmi_phases"] == "both":
        phases.append(("online", "EEG_MI_test"))
    for session in (1, 2):
        path = files[session]
        source = _source_info(path)
        try:
            mat = loadmat(path, simplify_cells=True)
        except NotImplementedError as error:
            raise ValueError(f"{path.name}: use the original scipy-readable MAT release, not a v7.3/HDF5 export") from error
        for phase, field in phases:
            if field not in mat:
                raise ValueError(f"{path.name}: missing original {field} struct")
            epochs, labels, runs, ids, names, details = _load_phase(mat[field], path, subject, session, phase, settings)
            if channel_names is None:
                channel_names = names
            elif [s.casefold() for s in names] != [s.casefold() for s in channel_names]:
                raise ValueError(f"{path.name}/{phase}: EEG channel order differs between phases/sessions")
            if not epochs or set(labels) != {0, 1}:
                raise ValueError(f"{path.name}/{phase}: each phase must retain both classes")
            all_x.extend(epochs)
            all_y.extend(labels)
            all_sessions.extend([session] * len(labels))
            all_runs.extend(runs)
            all_ids.extend(ids)
            phase_details.append({"session": session, **details})
        _check_source(source)
        sources.append(source)
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate OpenBMI trial identities")
    return {"x": np.stack(all_x).astype(np.float32, copy=False), "y": np.asarray(all_y, dtype=np.int64),
            "sessions": np.asarray(all_sessions, dtype=np.int64), "runs": np.asarray(all_runs, dtype=str),
            "sample_ids": np.asarray(all_ids, dtype=str), "channel_names": list(channel_names),
            "class_names": list(CLASS_NAMES), "sampling_rate": settings["sampling_rate"],
            "units": "microvolts", "sources": sources,
            "metadata": {"dataset": "openbmi", "subject": subject, "subject_id": f"S{subject:02d}",
                         "protocol_version": PROTOCOL_VERSION, "preprocessing": settings,
                         "original_reference": "nasion", "session_roles": {"1": "training_day", "2": "test_day"},
                         "channel_selection": "62 named EEG channels from x/chan; separate EMG excluded",
                         "phase_details": phase_details, "montage": "standard_1005",
                         "source_sampling_rate": 1000.0, "original_label_mapping": {"1": "right_hand", "2": "left_hand"}}}
