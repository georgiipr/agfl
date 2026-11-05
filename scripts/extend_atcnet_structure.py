"""Cluster-only five-seed extension of the validated ATCNet diagnostics.

The measured replay implementation is deliberately unchanged. This wrapper
records plotting-only plan updates, invokes that implementation for seeds 0..4,
then builds portable graph exports, accuracy tables and figures from saved data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPLAY_SHA256 = "9dac4d527c097a7cd388ab36ca97ed4cbc8c763c7dd70e387a7b2542cb2571a6"
SOURCE_SHA256 = "caff460439f68ffe87f152362f213b4cbe48de4d8d374bc381651b4dc56a5cf8"
SEEDS = [0, 1, 2, 3, 4]
SUBJECTS = list(range(1, 10))
ARMS = ["agfl", "mha"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise ValueError(f"Another diagnostic job is using {path.parent}; do not submit concurrent extensions") from None
    return handle


def prepare_plotting_plan(output, replay, figures):
    """Update only plot provenance, preserving the original plan verbatim.

    Saved numerical cases remain subject to the original replay script's
    checkpoint/config/split/data/package/script/array-hash identity checks.
    No scientific field or existing run manifest is rewritten here.
    """
    if sha256(replay) != REPLAY_SHA256:
        raise ValueError("The replay implementation differs from the validated seed-0 script; upload the original replay file")
    path = output / "report" / "structure_plan.json"
    with lock(output / "artifacts" / "structure.lock"):
        if not path.exists():
            return False
        original_bytes = path.read_bytes()
        plan = json.loads(original_bytes)
        if (plan.get("kind") != "atcnet-structure-replay-v1" or
                plan.get("diagnostic_script_sha256") != REPLAY_SHA256 or
                plan.get("source_sha256") != SOURCE_SHA256):
            raise ValueError("Existing diagnostics belong to a different replay/source version; original outputs are preserved")
        plot_hash = sha256(figures)
        if plan.get("figure_script_sha256") == plot_hash:
            return False
        original_hash = hashlib.sha256(original_bytes).hexdigest()
        archived = output / "artifacts" / "plan-history" / f"structure_plan-{original_hash}.json"
        archived.parent.mkdir(parents=True, exist_ok=True)
        if archived.exists() and archived.read_bytes() != original_bytes:
            raise ValueError("Conflicting archived diagnostic plan")
        archived.write_bytes(original_bytes)
        history_path = output / "report" / "plotting_history.json"
        history = read_json(history_path) if history_path.exists() else {"events": []}
        history["events"].append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "reason": "Plotting-only update; numerical replay and saved run identities are unchanged.",
            "previous_plan_sha256": original_hash, "previous_plan": plan,
            "previous_plan_archive": str(archived.relative_to(output)),
            "previous_figure_script_sha256": plan.get("figure_script_sha256"),
            "figure_script_sha256": plot_hash, "diagnostic_script_sha256": REPLAY_SHA256,
        })
        write_json(history_path, history)
        updated = dict(plan, figure_script_sha256=plot_hash)
        write_json(path, updated)
        print("Recorded plotting update; previous plan archived. Existing numerical records are unchanged.", flush=True)
        return True


def run_stage(command):
    """Forward cancellation to the replay/plot child; let it save its progress."""
    child = subprocess.Popen(command)
    previous = {}

    def forward(signum, frame):
        if child.poll() is None:
            child.send_signal(signum)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, forward)
        return child.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def export_cohort(report):
    """Build the full 90-run compact graph cache from verified saved arrays."""
    import numpy as np
    summary = read_json(report / "structure_summary.json")
    if not (summary["status"] == "complete" and summary["completed_runs"] == summary["expected_runs"] == 90
            and summary["requested_seeds"] == SEEDS and summary["subjects"] == SUBJECTS):
        return None
    maps = np.empty((2, 9, 5, 22, 22), dtype=np.float64)
    manifests = []
    for ai, arm in enumerate(ARMS):
        for si, subject in enumerate(SUBJECTS):
            for ki, seed in enumerate(SEEDS):
                manifest = read_json(report / "runs" / arm / f"A{subject:02d}" / f"seed_{seed}.json")
                path = report / manifest["arrays"]
                if (manifest["status"] != "completed" or manifest["attention"] != arm or
                        manifest["subject"] != subject or manifest["seed"] != seed or
                        sha256(path) != manifest["arrays_sha256"] or
                        manifest["state_before_sha256"] != manifest["state_after_sha256"] or
                        manifest["identity"]["diagnostic_script_sha256"] != REPLAY_SHA256 or
                        manifest["identity"]["source_sha256"] != SOURCE_SHA256):
                    raise ValueError(f"Invalid saved diagnostic identity for {arm}/A{subject:02d}/seed_{seed}")
                with np.load(path, allow_pickle=False) as archive:
                    trial_maps = archive["validation_trial_maps"]
                    if (trial_maps.shape != (56, 2, 22, 22) or not np.isfinite(trial_maps).all() or
                            not np.allclose(trial_maps.sum(-1), 1, atol=1e-5)):
                        raise ValueError("Expected complete finite validation routing maps")
                    # Match the original compact export's reduction order.
                    maps[ai, si, ki] = trial_maps.mean(0, dtype=np.float64).mean(0)
                manifests.append({
                    "attention": arm, "subject": subject, "seed": seed,
                    "checkpoint_sha256": manifest["identity"]["files"]["checkpoint.pt"],
                    "result_sha256": manifest["identity"]["files"]["result.json"],
                    "split_id": manifest["split_id"], "dataset_fingerprint": manifest["dataset_fingerprint"],
                    "prediction_max_error": manifest["prediction_max_errors"]["validation"],
                    "trial_arrays_sha256": manifest["arrays_sha256"],
                })
    destination = report / "diagnostics-compact"
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "cohort.npz.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, attention_order=np.asarray(ARMS), subject_order=np.asarray(SUBJECTS),
                            seed_order=np.asarray(SEEDS), per_run_maps=maps, subject_maps=maps.mean(2),
                            cohort_maps=maps.mean(2).mean(1), available=np.ones((2, 9, 5), dtype=bool))
    temporary.replace(destination / "cohort.npz")
    write_json(destination / "cohort.json", {
        "kind": "atcnet-spatial-cohort-diagnostics-v1", "status": "complete",
        "subjects": SUBJECTS, "seeds": SEEDS, "attentions": ARMS,
        "completed_runs": 90, "expected_runs": 90, "runs": manifests, "failures": [],
        "node_labels": summary["node_labels"], "partition": "validation",
        "averaging": "Time within each trial; trial means per head; heads within run; seeds within subject; nine subjects equally.",
        "source": "Verified trial-level arrays from the five-seed checkpoint diagnostic extension.",
        "note": "Arrays retain original diagonal entries. Routing displays and consistency statistics exclude the diagonal without renormalizing weights.",
    })
    print("Saved portable graph cache: all 90 checkpoint records, nine subjects, five seeds.", flush=True)
    return destination


def export_accuracy(report, source_session):
    import csv
    summary = read_json(report / "structure_summary.json")
    scope = next((s for s in summary["complete_scopes"] if s["seeds"] == SEEDS), None)
    if scope is None:
        return False
    # Read canonical original results already required for checkpoint replay.
    # Do not depend on the continued presence of an old aggregate report table.
    original_paths = []
    for candidate in (source_session / "artifacts", source_session / "report" / "runs", source_session):
        if candidate.is_dir():
            original_paths = sorted(candidate.rglob("result.json"))
            if original_paths:
                break
    originals, references = {}, []
    for path in original_paths:
        result = read_json(path)
        if result.get("model") != "atcnet" or result.get("attention") not in ARMS:
            continue
        arm, subject, seed = result["attention"], result["config"]["data"]["subject"], result["seed"]
        key = arm, subject, seed
        if key in originals or subject not in SUBJECTS or seed not in SEEDS or result["status"] != "completed":
            raise ValueError("Original accuracy records are duplicated or outside the declared scope")
        diagnostic = read_json(report / "runs" / arm / f"A{subject:02d}" / f"seed_{seed}.json")
        result_hash = sha256(path)
        if result_hash != diagnostic["identity"]["files"]["result.json"]:
            raise ValueError("An original accuracy result differs from the verified diagnostic source")
        originals[key] = result["test"]
        references.append({"attention": arm, "subject": subject, "seed": seed,
                           "path": str(path.relative_to(source_session)), "sha256": result_hash})
    if set(originals) != {(a, s, k) for a in ARMS for s in SUBJECTS for k in SEEDS}:
        raise ValueError("Original accuracy comparison must include exactly 90 matched completed records")
    cases = {(r["subject"], r["seed"]): r["metrics"]["test"] for r in scope["run_metrics"]}
    if len(scope["run_metrics"]) != 45 or set(cases) != {(s, k) for s in SUBJECTS for k in SEEDS}:
        raise ValueError("The two-hop ablation does not contain all 45 AGFL checkpoints")
    rows = []
    for arm in ARMS:
        row = {"evaluation": arm, "subjects": 9, "seeds": 5, "checkpoints": 45}
        for metric in ("accuracy", "f1", "roc_auc"):
            subject_values = [statistics.mean(originals[arm, s, k][metric] for k in SEEDS) for s in SUBJECTS]
            row[metric + "_mean"] = statistics.mean(subject_values)
            row[metric + "_subject_sd"] = statistics.stdev(subject_values)
        rows.append(row)
    counterfactual = {"evaluation": "agfl_two_hop_removed_fixed_checkpoint", "subjects": 9, "seeds": 5, "checkpoints": 45}
    for metric in ("accuracy", "f1", "roc_auc"):
        subject_values = [statistics.mean(cases[s, k]["no_two_hop"][metric] for k in SEEDS) for s in SUBJECTS]
        counterfactual[metric + "_mean"] = statistics.mean(subject_values)
        counterfactual[metric + "_subject_sd"] = statistics.stdev(subject_values)
    replay_full = statistics.mean(statistics.mean(cases[s, k]["full"]["accuracy"] for k in SEEDS) for s in SUBJECTS)
    if abs(replay_full - rows[0]["accuracy_mean"]) > 1e-12:
        raise ValueError("Five-seed replay accuracy differs from the original trained AGFL comparison")
    rows.append(counterfactual)
    write_json(report / "article_accuracy.json", {
        "subjects": SUBJECTS, "seeds": SEEDS, "rows": rows,
        "averaging": "Every seed within subject, then all nine subjects equally; SD is between subject means.",
        "reference_source_session": str(source_session), "reference_result_files": references,
        "counterfactual_note": "Only the fitted two-hop branch is removed; no retraining or checkpoint selection. This is not a separately trained one-hop baseline.",
    })
    with (report / "article_accuracy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["ATCNET: ALL NINE SUBJECTS, FIVE SEEDS", "", "Accuracy mean +/- between-subject SD:"]
    lines += [f"{row['evaluation']}: {100*row['accuracy_mean']:.3f}% +/- {100*row['accuracy_subject_sd']:.3f} pp" for row in rows]
    lines += ["", "All 45 checkpoints per attention included. The two-hop removal is a fixed-checkpoint intervention; no training was run.", ""]
    (report / "article_accuracy.txt").write_text("\n".join(lines))
    print("Saved five-seed AGFL/MHA accuracy table and the fixed-checkpoint ablation row.", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-minutes", type=float, default=45)
    args = parser.parse_args()
    if args.max_minutes <= 0:
        parser.error("--max-minutes must be positive")
    args.session = args.session.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.data_dir = args.data_dir.expanduser().resolve()
    if (args.session == args.output_dir or args.session in args.output_dir.parents or
            args.output_dir in args.session.parents):
        raise ValueError("Source training session and diagnostic output must be separate directories")
    replay = Path(__file__).with_name("atcnet_structure_replay.py")
    figures = Path(__file__).with_name("atcnet_structure_figures.py")
    report = args.output_dir / "report"
    with lock(args.output_dir / "artifacts" / "five-seed-workflow.lock"):
        changed = prepare_plotting_plan(args.output_dir, replay, figures)
        start = time.monotonic()
        job = {"subjects": SUBJECTS, "seeds": SEEDS, "expected_checkpoints": 90,
               "status": "running", "wrapper_sha256": sha256(__file__),
               "replay_sha256": sha256(replay), "figure_script_sha256": sha256(figures),
               "plotting_plan_updated": changed, "training": False}
        write_json(report / "five_seed_job.json", job)
        command = [sys.executable, "-u", str(replay), "--session", str(args.session),
                   "--output-dir", str(args.output_dir), "--data-dir", str(args.data_dir),
                   "--seeds", *map(str, SEEDS), "--device", args.device,
                   "--batch-size", "2", "--max-minutes", str(args.max_minutes)]
        print("Five-seed checkpoint diagnostics: completed cases are hash-verified and reused; no training.", flush=True)
        replay_code = 1
        try:
            replay_code = run_stage(command)
            job["replay_exit_code"] = replay_code
            summary_path = report / "structure_summary.json"
            if not summary_path.exists():
                raise ValueError("Replay produced no diagnostic summary; inspect the Slurm log")
            summary = read_json(summary_path)
            complete = (summary["status"] == "complete" and summary["completed_runs"] == summary["expected_runs"] == 90
                        and summary["requested_seeds"] == SEEDS)
            cached = export_cohort(report) if replay_code == 0 and complete else None
            if cached is None:
                candidate = args.session / "report" / "diagnostics-compact"
                if (candidate / "cohort.npz").is_file():
                    cached = candidate
            plot_command = [sys.executable, str(figures), "--details", str(report), "--output-dir", str(report)]
            if cached is not None:
                plot_command += ["--cached-graphs", str(cached)]
            job["plots_exit_code"] = run_stage(plot_command)
            if replay_code != 0 or job["plots_exit_code"] != 0:
                job["status"] = "failed_or_interrupted"
            elif complete:
                export_accuracy(report, args.session)
                job["status"] = "complete"
            else:
                job["status"] = "partial_resume_required"
            job["completed_checkpoints"] = summary["completed_runs"]
        except Exception as error:
            job["status"] = "failed"
            job["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            job["elapsed_seconds"] = time.monotonic() - start
            write_json(report / "five_seed_job.json", job)
            print(f"Five-seed workflow: {job['status']}; report={report}", flush=True)
        if replay_code != 0 or job.get("plots_exit_code", 0) != 0:
            raise SystemExit(replay_code if replay_code > 0 else 1)
        if job["status"] == "partial_resume_required":
            print("Soft budget reached. Submit the same launcher again; verified diagnostic cases will be reused.", flush=True)


if __name__ == "__main__":
    main()
