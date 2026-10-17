"""Paired MIT-BIH ECG comparison for the article, using the shared pipeline.

Run on the experiment machine, not as a local verification step. This is a
new patient-held-out evaluation; it does not reproduce or overwrite the older
article's two-partition point estimates.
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


STUDY_VERSION = "article-mitdb-patient-heldout-v1"
ATTENTIONS = ("agfl", "mha", "performer", "linformer", "nystromformer")
METRICS = ("accuracy", "f1", "roc_auc")


def study_configs(data_dir, output_dir, *, seeds=(0, 1, 2, 3, 4),
                  attentions=("agfl", "mha"), epochs=50, device="cuda", threads=1):
    """Resolve matched mechanisms without changing any shared defaults."""
    from agfl.config import resolve_config
    from agfl.datasets.ecg import LEGACY_TRAIN_RECORDS, LEGACY_VALIDATION_RECORDS, LABEL_MAP

    seeds, attentions = list(seeds), list(attentions)
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)):
        raise ValueError("seeds must be unique integers in [0, 2**32)")
    if (len(set(attentions)) != len(attentions) or not {"agfl", "mha"} <= set(attentions)
            or set(attentions) - set(ATTENTIONS)):
        raise ValueError("Choose unique supported attentions, including both agfl and mha")
    root = Path(output_dir).expanduser().resolve()
    base = {
        "schema_version": 2, "model": "conformer", "dataset": "ecg", "model_variant": "ecg",
        "device": device, "threads": threads, "deterministic": True,
        "seeds": seeds, "output_dir": str(root),
        "split_dir": str(root / "artifacts" / "splits"),
        "data": {
            "data_dir": str(data_dir),
            "records": sorted(LEGACY_TRAIN_RECORDS + LEGACY_VALIDATION_RECORDS),
            "lead": "MLII", "missing_lead": "skip", "window": 256,
            "lowcut": 0.5, "highcut": 45.0, "normalization": "per_sample",
            "label_map": copy.deepcopy(LABEL_MAP),
        },
        "split": {"protocol": "group", "train": 0.6, "validation": 0.2, "test": 0.2},
        "model_options": {"dim": 64, "depth": 3, "dropout": 0.3,
                          "expansion": 4, "temporal_kernel": 15},
        "training": {
            "epochs": epochs, "batch_size": 64, "optimizer": "adamw",
            "learning_rate": 3e-4, "weight_decay": 1e-3,
            "loss": "focal", "focal_gamma": 1.0, "class_weights": "balanced",
            "scheduler": "warmup_cosine", "warmup_epochs": 10, "min_lr_ratio": 0.0,
            "checkpoint_criterion": "accuracy", "checkpoint_tiebreaker": "none",
            "save_checkpoints": True, "ema_decay": 0.0, "amp": False,
            "early_stopping_patience": 0, "num_workers": 0,
            "augmentation": {"shift": 10, "scale": 0.1, "noise": 0.05,
                             "recombine_segments": 0, "recombine_probability": 0.5},
        },
    }
    configurations = {}
    for attention in attentions:
        config = copy.deepcopy(base)
        config.update(attention=attention, attention_options={"heads": 4})
        if attention == "agfl":
            # Explicit base AGFL: no EEG-specific conditioning or added gates.
            config["attention_options"].update(
                agfl_variant="polynomial", K=2, coefficient_conditioning="static",
                temporal_bias=False, output_gate=False,
            )
        configurations[attention] = resolve_config(config)
    reference = configurations["mha"]
    for config in configurations.values():
        for key in ("data", "split", "model_options", "training", "seeds",
                    "device", "threads", "deterministic"):
            if config[key] != reference[key]:
                raise ValueError(f"ECG mechanisms have unmatched {key}")
        if config["attention_options"]["heads"] != 4:
            raise ValueError("All ECG mechanisms require four heads")
    return configurations


def _finite_rate(value):
    return (type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1)


def _check_result(result, expected_attention, expected_seed):
    """Reject an unrelated, temporal-patch, synthetic or incomplete result."""
    config = result["config"]
    modules = result.get("attention_modules", [])
    metadata = config.get("resolved_metadata", {})
    if (result.get("status") != "completed" or result.get("dataset") != "ecg"
            or result.get("model") != "conformer" or result.get("attention") != expected_attention
            or result.get("seed") != expected_seed or result.get("synthetic", False)
            or result.get("token_axis") != "time" or result.get("num_tokens") != 256
            or len(modules) != 3
            or any(module["token_axis"] != "time" or module["num_tokens"] != 256 for module in modules)
            or not result.get("checkpoint_retained")
            or config["split"]["protocol"] != "group"
            or metadata.get("protocol_version") != "mitdb-binary-v2"
            or metadata.get("channels") != 1 or metadata.get("num_classes") != 2):
        raise ValueError("Completed run violates the declared ECG study protocol")
    if not _finite_rate(result["test"].get("accuracy")):
        raise ValueError("Completed ECG run has no finite held-out accuracy")


def _csv_text(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _write_text(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def write_tables(report_dir, records, failures, *, seeds, attentions, status):
    """Report all attempted arms; incomplete arms remain Pending."""
    from agfl.storage import write_json

    report_dir = Path(report_dir)
    expected = {(attention, seed) for attention in attentions for seed in seeds}
    cells = {}
    for result in records:
        key = result["attention"], result["seed"]
        if key not in expected or key in cells:
            raise ValueError(f"Unexpected or duplicate ECG result: {key}")
        _check_result(result, *key)
        cells[key] = result
    rows, seed_rows, patient_rows = [], [], []
    for attention in attentions:
        runs = [cells[attention, seed] for seed in seeds if (attention, seed) in cells]
        complete = len(runs) == len(seeds)
        row = {"model": "conformer", "attention": attention,
               "completed_seeds": len(runs), "expected_seeds": len(seeds),
               "status": "complete" if complete else "pending"}
        for metric in METRICS:
            values = [run["test"].get(metric) for run in runs]
            usable = complete and all(_finite_rate(value) for value in values)
            row[f"test_{metric}_mean"] = statistics.mean(values) if usable else None
            row[f"test_{metric}_sd"] = statistics.stdev(values) if usable and len(values) > 1 else None
        rows.append(row)
        for run in runs:
            seed_rows.append({"model": "conformer", "attention": attention, "seed": run["seed"],
                              "split_id": run["split_id"], "dataset_fingerprint": run["dataset_fingerprint"],
                              "best_checkpoint_epoch": run["best_checkpoint_epoch"],
                              "test_n_beats": run["test"]["n_samples"],
                              **{f"test_{metric}": run["test"].get(metric) for metric in METRICS}})
            for patient, metrics in run["test_by_subject"].items():
                patient_rows.append({"model": "conformer", "attention": attention,
                                     "seed": run["seed"], "patient_id": patient,
                                     "n_beats": metrics["n_samples"],
                                     **{metric: metrics.get(metric) for metric in METRICS}})
    columns = ["model", "attention", "completed_seeds", "expected_seeds", "status"]
    columns += [f"test_{metric}_{suffix}" for metric in METRICS for suffix in ("mean", "sd")]
    _write_text(report_dir / "article_ecg_table.csv", _csv_text(rows, columns))
    _write_text(report_dir / "article_ecg_seed_metrics.csv", _csv_text(seed_rows, [
        "model", "attention", "seed", "split_id", "dataset_fingerprint", "best_checkpoint_epoch",
        "test_n_beats", *[f"test_{metric}" for metric in METRICS],
    ]))
    _write_text(report_dir / "article_ecg_patient_metrics.csv", _csv_text(patient_rows, [
        "model", "attention", "seed", "patient_id", "n_beats", *METRICS,
    ]))
    lines = ["# ECG article comparison", "", f"Study: `{STUDY_VERSION}`; status: **{status}**.", "",
             "| Model | Attention | Completed seeds | Test accuracy (%) | Macro F1 | ROC-AUC |",
             "|---|---|---:|---:|---:|---:|"]

    def display(row, metric):
        mean, sd = row[f"test_{metric}_mean"], row[f"test_{metric}_sd"]
        if mean is None:
            return "Pending" if row["status"] != "complete" else "Undefined"
        scale, digits = (100, 2) if metric == "accuracy" else (1, 4)
        value = f"{mean * scale:.{digits}f}"
        return value + (f" ± {sd * scale:.{digits}f}" if sd is not None else "")

    for row in rows:
        lines.append(f"| Conformer | {row['attention']} | {row['completed_seeds']}/{len(seeds)} | "
                     + " | ".join(display(row, metric) for metric in METRICS) + " |")
    lines += ["", "Mean ± sample SD across the declared seed-specific patient hold-outs. Each run's "
              "headline metric is computed over held-out beats; patients therefore contribute in proportion "
              "to their beat counts. Per-patient metrics are supplied separately.", "",
              "This is a fresh 60/20/20 patient-group evaluation of the existing ECG pipeline. "
              "The older article's 22/22-record training/validation point estimates are not assumed comparable. "
              "Records 201 and 202 are kept in the same patient group. All mechanisms use the same "
              "preprocessing, patient splits, training policy and validation-only checkpoint selection.", "",
              "Seeds change both initialization and patient partitions. These are repeated hold-outs, "
              "not independent patient cohorts or disjoint cross-validation folds. Do not interpret seed "
              "dispersion as clinical uncertainty or proof of population-level superiority.", ""]
    _write_text(report_dir / "article_ecg_table.md", "\n".join(lines))
    write_json(report_dir / "article_ecg_status.json", {
        "study_version": STUDY_VERSION, "status": status, "expected_fits": len(expected),
        "completed_fits": len(records), "failed_fits": failures,
        "seeds": list(seeds), "attentions": list(attentions),
    })
    return rows


def run_study(data_dir, output_dir, *, seeds=(0, 1, 2, 3, 4),
              attentions=("agfl", "mha"), epochs=50, device="cuda", threads=1,
              skip_completed=False):
    """Train matched mechanisms in sequence, keeping compact reports current."""
    import gc
    import torch
    from agfl.engine import run_experiment
    from agfl.reproducibility import provenance
    from agfl.session import session_paths, session_activity
    from agfl.storage import write_json, run_directory
    from agfl.studies._identity import ensure_study_identity

    configs = study_configs(data_dir, output_dir, seeds=seeds, attentions=attentions,
                            epochs=epochs, device=device, threads=threads)
    seeds, attentions = list(seeds), list(attentions)
    session = session_paths(output_dir, create=True)
    records, failures, paired_data, paired_protocol = [], [], {}, {}
    with session_activity(session.root), run_directory(session.artifacts / "_article_ecg_study"):
        current = provenance()
        ensure_study_identity(session.artifacts / 'article_study_identity.json', version=STUDY_VERSION,
                              configs=configs, provenance=current)
        write_tables(session.report, records, failures, seeds=seeds, attentions=attentions, status="preflight")
        try:
            if device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable inside the allocated job")
            root = Path(data_dir).expanduser().resolve()
            for record in configs["mha"]["data"]["records"]:
                for suffix in (".hea", ".dat", ".atr"):
                    source = root / (record + suffix)
                    if not source.is_file():
                        raise FileNotFoundError(f"Required MIT-BIH source missing: {source}")
            write_json(session.report / "article_ecg_plan.json", {
                "study_version": STUDY_VERSION, "provenance": current,
                "expected_fits": len(seeds) * len(attentions), "configs": configs,
                "checkpoint_selection": "validation_accuracy_only",
                "historical_score_comparable": False,
                "protocol_note": "Fresh 60/20/20 patient-group evaluation; records 201/202 share one group",
            })
            # Pair each seed consecutively so an interrupted job leaves a useful
            # matched subset rather than a complete arm and no comparator.
            for seed in seeds:
                for attention in attentions:
                    config = copy.deepcopy(configs[attention])
                    config.update(seeds=[seed], provenance=current)
                    print(f"ECG fit {len(records) + 1}/{len(seeds) * len(attentions)}: "
                          f"conformer/{attention}/seed_{seed}", flush=True)
                    try:
                        result, = run_experiment(config, skip_completed=skip_completed)
                        _check_result(result, attention, seed)
                        identity = result["dataset_fingerprint"], result["split_id"]
                        if identity != paired_data.setdefault(seed, identity):
                            raise ValueError("ECG mechanisms have different data or patient partitions")
                        if result["comparison_id"] != paired_protocol.setdefault(seed, result["comparison_id"]):
                            raise ValueError("ECG mechanisms have unmatched comparison policies")
                        records.append(result)
                        print(f"ECG held-out test accuracy: {100 * result['test']['accuracy']:.2f}%", flush=True)
                    except Exception as error:
                        failures.append({"attention": attention, "seed": seed,
                                         "type": type(error).__name__, "message": str(error),
                                         "traceback": traceback.format_exc()})
                        write_tables(session.report, records, failures, seeds=seeds,
                                     attentions=attentions, status="failed")
                        raise
                    write_tables(session.report, records, failures, seeds=seeds,
                                 attentions=attentions, status="running")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        except BaseException:
            write_tables(session.report, records, failures, seeds=seeds,
                         attentions=attentions, status="interrupted" if not failures else "failed")
            raise
        write_tables(session.report, records, failures, seeds=seeds,
                     attentions=attentions, status="complete")
        print((session.report / "article_ecg_table.md").read_text(), flush=True)
    return session.report / "article_ecg_table.csv"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="../mit-bih-arrhythmia-database-1.0.0")
    parser.add_argument("--output-dir", default="results/article-ecg-v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--attentions", nargs="+", choices=ATTENTIONS, default=["agfl", "mha"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--skip-completed", action="store_true",
                        help="Reuse only exact source/configuration/data/split matches; default reruns all fits")
    args = parser.parse_args(argv)
    result = run_study(args.data_dir, args.output_dir, seeds=args.seeds, attentions=args.attentions,
                       epochs=args.epochs, device=args.device, threads=args.threads,
                       skip_completed=args.skip_completed)
    print(f"ECG article table: {result}", flush=True)


if __name__ == "__main__":
    main()
