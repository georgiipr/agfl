"""Compact all-nine-subject ATCNet reports; model replay is cluster-only.

``diagnose`` reads validation inputs/checkpoints and emits small graph arrays.
``plots`` uses saved results/predictions/graph arrays only, without inference.
Missing subjects/seeds leave the cohort Pending rather than changing its size.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ARMS = ("agfl", "mha")
SUBJECTS = tuple(range(1, 10))
METRICS = ("accuracy", "f1", "roc_auc")
VERSION = "atcnet-spatial-cohort-diagnostics-v1"


def _json(path):
    return json.loads(Path(path).read_text())


def _hash(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _scope(subjects, seeds):
    if tuple(sorted(subjects)) != SUBJECTS or len(subjects) != 9:
        raise ValueError("Article EEG reports require all nine subjects, exactly 1..9")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Seeds must be unique nonnegative 32-bit integers")


def _records(directory, seeds):
    from agfl.result_paths import result_paths
    from agfl.session import find_session
    directory = Path(directory).expanduser().resolve()
    session = find_session(directory)
    if session is None:
        raise ValueError("Pass an ATCNet session or its portable report directory")
    records = {}
    for path in result_paths(directory):
        result = _json(path)
        if result.get("model") != "atcnet" or result.get("status") != "completed":
            continue
        config = result["config"]
        key = (result.get("attention"), config["data"].get("subject"), result.get("seed"))
        if key[0] not in ARMS or key[1] not in SUBJECTS or key[2] not in seeds:
            raise ValueError(f"Unexpected ATCNet arm/subject/seed in requested session: {key}")
        if key in records:
            raise ValueError(f"Duplicate ATCNet result: {key}")
        if (result.get("dataset") != "bci_atcnet" or result.get("synthetic")
                or result.get("token_axis") != "electrode" or result.get("num_tokens") != 22
                or config.get("subject_id") != f"A{key[1]:02d}"
                or config["data"].get("normalization") != "none"
                or config["training"].get("ema_decay", 0) != 0):
            raise ValueError(f"ATCNet result violates the frozen spatial protocol: {key}")
        records[key] = (path.parent, result)
    for subject in SUBJECTS:
        for seed in seeds:
            pair = [records.get((arm, subject, seed)) for arm in ARMS]
            if all(pair):
                identities = {(item[1]["dataset_fingerprint"], item[1]["split_id"],
                               item[1]["comparison_id"]) for item in pair}
                if len(identities) != 1:
                    raise ValueError(f"Unmatched AGFL/MHA data/protocol for A{subject:02d}/seed_{seed}")
    return session.report, records


def _one_graph(directory, result, device, current):
    import torch
    from agfl.datasets import load_dataset, validate_split
    from agfl.models import get_model_spec
    from agfl.result_paths import resolve_artifact_run
    from agfl.reproducibility import seed_everything
    from agfl.visualization.maps import mixer_map, per_trial_maps

    directory = resolve_artifact_run(directory)
    config, split = _json(directory / "config.json"), _json(directory / "split.json")
    saved = config.get("provenance", {})
    if (not saved.get("source_sha256") or current["source_sha256"] != saved["source_sha256"]
            or current["packages"] != saved.get("packages")):
        raise ValueError("Diagnostic source/packages differ from training; replay in its recorded checkout/environment")
    checkpoint_path = directory / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (config != result["config"] or checkpoint["config"] != config
            or checkpoint["split_id"] != split["split_id"] or split["split_id"] != result["split_id"]
            or checkpoint.get("normalization") is not None):
        raise ValueError("ATCNet checkpoint/config/split/normalization mismatch")
    bundle = load_dataset(config["dataset"], config["data"])
    if not (bundle.fingerprint == config["dataset_fingerprint"] == checkpoint["dataset_fingerprint"]
            == result["dataset_fingerprint"]):
        raise ValueError("ATCNet checkpoint dataset fingerprint mismatch")
    validate_split(bundle, split)
    indices = np.asarray(split["validation"], dtype=int)
    ids = [bundle.sample_ids[i] for i in indices]
    if len(indices) != 56 or np.bincount(bundle.y[indices], minlength=4).tolist() != [14] * 4:
        raise ValueError("Expected all 56 stratified T-session adaptation-validation trials")
    if split["sample_ids"]["validation"] != ids:
        raise ValueError("Validation sample identifiers differ from the loaded recording")
    with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
        if archive["validation_ids"].astype(str).tolist() != ids:
            raise ValueError("Saved validation prediction IDs differ from the split")
        expected = archive["validation_probabilities"].copy()
    seed_everything(config["seeds"][0], config["deterministic"], config.get("threads", 1))
    model = get_model_spec("atcnet").rebuild_saved(config["model_options"], bundle.metadata,
                                                      config["attention"], config["attention_options"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    modules = [m for m in model.modules() if getattr(m, "is_attention", False)]
    if len(modules) != 1 or modules[0].token_axis != "electrode" or modules[0].num_tokens != 22:
        raise ValueError("Expected exactly one 22-electrode spatial mixer")
    captured, probabilities, batch_count, kinds = [], [], 0, set()

    def capture(module, args, output):
        matrix, kind = mixer_map(module, args[0], max_tokens=22)
        if matrix is None or matrix.shape[0] != batch_count * 1125:
            raise ValueError("Electrode graph rows must contain every trial/timepoint")
        reduced = per_trial_maps(matrix, batch_count).detach().cpu().numpy()
        if reduced.shape[0] != batch_count or reduced.shape[-2:] != (22, 22):
            raise ValueError("Graph-to-trial reduction changed the electrode axis")
        captured.append(reduced)
        kinds.add(kind)

    hook = modules[0].register_forward_hook(capture)
    try:
        with torch.no_grad():
            for start in range(0, len(indices), 2):
                batch = indices[start:start + 2]
                batch_count = len(batch)
                logits = model(torch.from_numpy(bundle.x[batch].copy()).to(device))
                probabilities.append(logits.float().softmax(-1).cpu().numpy())
    finally:
        hook.remove()
    actual = np.concatenate(probabilities)
    if not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
        raise ValueError("Checkpoint replay probabilities differ from saved validation predictions")
    trial_maps = np.concatenate(captured)
    if trial_maps.shape[0] != 56 or not np.isfinite(trial_maps).all():
        raise ValueError("Incomplete or nonfinite validation graph capture")
    heads = trial_maps.mean(axis=0, dtype=np.float64)
    manifest = {
        "kind": VERSION, "attention": config["attention"], "subject": config["data"]["subject"],
        "seed": config["seeds"][0], "partition": "validation", "sample_ids": ids,
        "trial_count": 56, "timepoints_per_trial": 1125, "node_labels": bundle.metadata["channel_names"],
        "graph_kind": sorted(kinds), "checkpoint_sha256": _hash(checkpoint_path),
        "result_sha256": _hash(directory / "result.json"), "split_id": split["split_id"],
        "dataset_fingerprint": bundle.fingerprint, "training_provenance": saved,
        "diagnostic_provenance": current, "prediction_max_error": float(np.max(np.abs(actual - expected))),
        "averaging": "timepoints within trial, all 56 trials, then heads; no test inputs used",
        "note": "Routing weights before output projection; AGFL graph A precedes polynomial filtering. Not causal importance.",
    }
    return heads, manifest


def diagnose(directory, *, device="cuda", subjects=SUBJECTS, seeds=(0, 1, 2, 3, 4)):
    import gc
    import torch
    from agfl.reproducibility import provenance
    from agfl.storage import write_json
    _scope(subjects, seeds)
    report, records = _records(directory, seeds)
    destination = report / "diagnostics-compact"
    destination.mkdir(parents=True, exist_ok=True)
    maps = np.full((2, 9, len(seeds), 22, 22), np.nan)
    available = np.zeros((2, 9, len(seeds)), dtype=bool)
    manifests, failures = [], []
    current = provenance()
    for ai, arm in enumerate(ARMS):
        for si, subject in enumerate(SUBJECTS):
            for ki, seed in enumerate(seeds):
                key = arm, subject, seed
                if key not in records:
                    continue
                print(f"Compact EEG graphs: {arm}/A{subject:02d}/seed_{seed}", flush=True)
                stem = destination / arm / f"A{subject:02d}" / f"seed_{seed}"
                try:
                    heads, manifest = _one_graph(*records[key], device, current)
                    _npz(stem.with_suffix(".npz"), mean_per_head=heads, mean=heads.mean(0))
                    write_json(stem.with_suffix(".json"), manifest)
                    maps[ai, si, ki], available[ai, si, ki] = heads.mean(0), True
                    manifests.append(manifest)
                except Exception as error:
                    failures.append({"attention": arm, "subject": subject, "seed": seed,
                                     "error": f"{type(error).__name__}: {error}"})
                finally:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    # A missing seed blanks that subject; a missing subject blanks that arm.
    subject_maps = maps.mean(2)
    cohort = subject_maps.mean(1)
    _npz(destination / "cohort.npz", attention_order=np.asarray(ARMS), subject_order=np.asarray(SUBJECTS),
         seed_order=np.asarray(seeds), per_run_maps=maps, subject_maps=subject_maps,
         cohort_maps=cohort, available=available)
    write_json(destination / "cohort.json", {
        "kind": VERSION, "status": "complete" if available.all() else "pending",
        "subjects": list(SUBJECTS), "seeds": list(seeds), "attentions": list(ARMS),
        "completed_runs": int(available.sum()), "expected_runs": int(available.size),
        "node_labels": manifests[0]["node_labels"] if manifests else [], "runs": manifests,
        "failures": failures, "partition": "validation", "averaging": "equal seeds within subject, then all nine subjects equally",
        "note": "Incomplete cohort arrays remain NaN. No subject/seed is silently omitted.",
    })
    if failures:
        raise RuntimeError(f"{len(failures)} graph replays failed; inspect {destination / 'cohort.json'}")
    return destination


def plots(directory, *, subjects=SUBJECTS, seeds=(0, 1, 2, 3, 4)):
    from agfl.metrics import classification_metrics
    from agfl.storage import write_json
    from agfl.visualization.common import FigureWriter
    _scope(subjects, seeds)
    report, records = _records(directory, seeds)
    writer = FigureWriter(report / "figures")
    values = np.full((2, 9, len(seeds), 3), np.nan)
    confusions = np.full((2, 9, len(seeds), 4, 4), np.nan)
    for (arm, subject, seed), (run, result) in records.items():
        with np.load(run / "predictions.npz", allow_pickle=False) as archive:
            split = _json(run / "split.json")
            if archive["test_ids"].astype(str).tolist() != split["sample_ids"]["test"]:
                raise ValueError("Saved test prediction IDs differ from the split")
            measured = classification_metrics(archive["test_targets"], archive["test_probabilities"])
        ai, si, ki = ARMS.index(arm), subject - 1, list(seeds).index(seed)
        for mi, metric in enumerate(METRICS):
            if not np.isclose(measured[metric], result["test"][metric], rtol=1e-6, atol=1e-8):
                raise ValueError("Saved prediction metrics differ from result.json")
            values[ai, si, ki, mi] = measured[metric]
        counts = np.asarray(measured["confusion_matrix"], dtype=float)
        confusions[ai, si, ki] = counts / counts.sum(1, keepdims=True)
    subject_values, means = values.mean(2), values.mean(2).mean(1)
    rows = []
    for ai, arm in enumerate(ARMS):
        row = {"attention": arm, "subjects_expected": 9, "seeds_expected": len(seeds),
               "completed_runs": int(np.isfinite(values[ai, :, :, 0]).sum()),
               "status": "complete" if np.isfinite(values[ai]).all() else "pending"}
        for mi, metric in enumerate(METRICS):
            row[metric + "_mean"] = float(means[ai, mi]) if np.isfinite(means[ai, mi]) else None
            row[metric + "_subject_sd"] = float(subject_values[ai, :, mi].std(ddof=1)) if np.isfinite(means[ai, mi]) else None
        rows.append(row)
    with (report / "article_atcnet_cohort_table.csv").open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    write_json(report / "article_atcnet_cohort_table.json", {"subjects": list(SUBJECTS), "seeds": list(seeds), "rows": rows})
    lines = ["# ATCNet spatial comparison", "", "| Attention | Completed runs | Accuracy (%) | Macro F1 | Macro ROC-AUC |",
             "|---|---:|---:|---:|---:|"]
    for row in rows:
        entries = []
        for metric in METRICS:
            mean, sd = row[metric + "_mean"], row[metric + "_subject_sd"]
            scale = 100 if metric == "accuracy" else 1
            entries.append("Pending" if mean is None else f"{mean * scale:.3f} ± {sd * scale:.3f}")
        lines.append(f"| {row['attention'].upper()} | {row['completed_runs']}/{9 * len(seeds)} | " + " | ".join(entries) + " |")
    lines += ["", "Each subject is averaged across every declared seed, then all nine subjects are weighted equally. "
              "SD is between subjects, not a confidence interval. Missing fits leave the cohort Pending.", "",
              "Exploratory pretrained transfer: adaptation-validation inputs were seen during pretraining/scaler fitting, "
              "and historical test-selection involvement is unknown. The native ATCNet score is not assumed to carry over.", ""]
    (report / "article_atcnet_cohort_table.md").write_text("\n".join(lines))
    fig, axes = writer.plt.subplots(1, 3, figsize=(11, 3.7), constrained_layout=True)
    for mi, (axis, metric) in enumerate(zip(axes, METRICS)):
        for ai, arm in enumerate(ARMS):
            if np.isfinite(means[ai, mi]):
                axis.bar(ai, means[ai, mi], yerr=subject_values[ai, :, mi].std(ddof=1), capsize=5)
            else:
                axis.text(ai, .08, "Pending", ha="center", rotation=90)
        axis.set(xticks=[0, 1], xticklabels=[a.upper() for a in ARMS], ylim=(0, 1), title=metric)
    writer.save(fig, "cohort_metrics", "All nine subjects equally weighted after seed averaging; bars show between-subject sample SD. Missing cells remain Pending.")
    fig, axes = writer.plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    confusion = confusions.mean(2).mean(1)
    for ai, axis in enumerate(axes):
        if np.isfinite(confusion[ai]).all():
            image = axis.imshow(confusion[ai], vmin=0, vmax=1, cmap="Blues")
            for i in range(4):
                for j in range(4):
                    axis.text(j, i, f"{100 * confusion[ai, i, j]:.1f}", ha="center", va="center")
            fig.colorbar(image, ax=axis, shrink=.8)
        else:
            axis.text(.5, .5, "Pending: incomplete nine-subject cohort", ha="center", transform=axis.transAxes)
        axis.set(title=ARMS[ai].upper(), xlabel="Predicted class", ylabel="True class",
                 xticks=range(4), yticks=range(4), xticklabels=["Left", "Right", "Feet", "Tongue"],
                 yticklabels=["Left", "Right", "Feet", "Tongue"])
    writer.save(fig, "cohort_confusion", "Test confusion rates (%), normalized per run and equally averaged over seeds and all nine subjects.")
    diagnostics = report / "diagnostics-compact"
    # Remove only this command's previous graph exports before completeness is
    # checked, so an interrupted rerun cannot leave an old cohort looking current.
    for stem in ("cohort_electrode_routing", "cohort_source_weights"):
        for extension in ("png", "pdf"):
            (writer.root / (stem + "." + extension)).unlink(missing_ok=True)
    if (diagnostics / "cohort.json").is_file():
        graph_manifest = _json(diagnostics / "cohort.json")
        if graph_manifest["subjects"] != list(SUBJECTS) or graph_manifest["seeds"] != list(seeds):
            raise ValueError("Diagnostic cohort scope differs from requested results")
        for entry in graph_manifest["runs"]:
            key = entry["attention"], entry["subject"], entry["seed"]
            if key not in records or _hash(records[key][0] / "result.json") != entry["result_sha256"]:
                raise ValueError("Saved graph diagnostics are stale relative to result.json")
        with np.load(diagnostics / "cohort.npz", allow_pickle=False) as archive:
            graphs, subject_graphs = archive["cohort_maps"].copy(), archive["subject_maps"].copy()
        if graph_manifest["status"] == "complete" and np.isfinite(graphs).all():
            labels = graph_manifest["node_labels"]
            fig, axes = writer.plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
            maximum = float(graphs.max())
            for ai, axis in enumerate(axes):
                image = axis.imshow(graphs[ai], vmin=0, vmax=maximum, cmap="viridis")
                axis.set(title=ARMS[ai].upper(), xlabel="Source electrode", ylabel="Destination electrode",
                         xticks=range(22), yticks=range(22), xticklabels=labels, yticklabels=labels)
                axis.tick_params(axis="x", rotation=90, labelsize=7)
                axis.tick_params(axis="y", labelsize=7)
            fig.colorbar(image, ax=axes, shrink=.8, label="Mean routing weight")
            writer.save(fig, "cohort_electrode_routing", "Validation routing, shared color scale: all timepoints/trials, heads, seeds, then nine subjects equally. AGFL shows A before graph filtering; neither panel is causal importance.")
            sources = subject_graphs.mean(axis=-2)
            fig, axis = writer.plt.subplots(figsize=(12, 4), constrained_layout=True)
            for ai, arm in enumerate(ARMS):
                axis.errorbar(np.arange(22) + (ai - .5) * .15, sources[ai].mean(0),
                              yerr=sources[ai].std(0, ddof=1), fmt="o", capsize=2, label=arm.upper())
            axis.set(xticks=range(22), xticklabels=labels, ylabel="Mean source-electrode routing weight")
            axis.tick_params(axis="x", rotation=90)
            axis.legend()
            writer.save(fig, "cohort_source_weights", "Mean source routing weight ± between-subject sample SD after equal seed averaging; validation only, all nine subjects.")
        else:
            writer.skip("electrode_routing", "Pending: all nine subjects and every declared seed are required")
    else:
        writer.skip("electrode_routing", "Run article_atcnet_report diagnose on the cluster to create compact validation graphs")
    return writer.finish({"kind": VERSION, "subjects": list(SUBJECTS), "seeds": list(seeds),
                          "metrics_partition": "test", "graph_partition": "validation", "cohort_table": rows,
                          "note": "Exploratory pretrained transfer; historical test-selection provenance is incomplete. No accuracy gain is assumed."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("diagnose", "plots"))
    parser.add_argument("session")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(SUBJECTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args(argv)
    options = {"subjects": args.subjects, "seeds": args.seeds}
    if args.command == "diagnose":
        options["device"] = args.device
    result = (diagnose if args.command == "diagnose" else plots)(args.session, **options)
    print(f"ATCNet {args.command} completed: {result if args.command == 'diagnose' else args.session}", flush=True)


if __name__ == "__main__":
    main()
