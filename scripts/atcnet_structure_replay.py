"""Cluster-only ATCNet structure analysis of existing checkpoints, never training.

Captures all validation-trial graphs by true class, the actual learned 0/1/2-hop
branch magnitudes, and a fixed-checkpoint 2-hop-removal intervention on all 288
E-session trials. No optimizer, backward pass, fitting, or model selection.
The historical agfl/ source is unchanged; this script has separate provenance.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

EXPECTED_SOURCE = "caff460439f68ffe87f152362f213b4cbe48de4d8d374bc381651b4dc56a5cf8"
VERSION = "atcnet-structure-replay-v1"
ROOT = Path(__file__).resolve().parents[1]
ARMS = ("agfl", "mha")
SUBJECTS = tuple(range(1, 10))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def write_npz(path, **arrays):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def check_source():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "agfl").rglob("*.py")):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    if digest.hexdigest() != EXPECTED_SOURCE:
        raise ValueError("agfl/ differs from the saved ATCNet implementation. Upload the restored source first; "
                         "do not reinterpret these checkpoints with the later EEGNet study code.")


def state_sha256(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def check_probabilities(actual, expected, partition):
    import numpy as np
    if (actual.shape != expected.shape or not np.isfinite(actual).all() or
            not np.allclose(actual, expected, rtol=1e-4, atol=1e-5) or
            not np.array_equal(actual.argmax(-1), expected.argmax(-1))):
        raise ValueError(f"{partition} checkpoint replay differs from saved predictions; no new report is accepted")
    return float(np.max(np.abs(actual - expected)))


class Capture:
    """Read-only hooks on the unchanged historical modules.

    Projected hop terms are reused from the real forward pass. The ablated
    adapter sums 0 and 1 in their original order, keeps the projection bias,
    then reuses the frozen downstream ATCNet modules. Only A squared for graph
    visualization is computed separately; it never feeds model predictions.
    """
    def __init__(self, model, arm):
        import torch
        self.torch, self.model, self.arm = torch, model, arm
        self.mixer = model.attn_blocks[0]
        if len(model.attn_blocks) != 1 or self.mixer.num_tokens != 22 or self.mixer.token_axis != "electrode":
            raise ValueError("Expected exactly one 22-electrode attention block")
        self.handles = [model.temporal_bn.register_forward_hook(self.stem_hook)]
        self.coefficients = None
        if arm == "agfl":
            options = self.mixer.options
            required = {"K": 2, "agfl_variant": "polynomial", "filter_projection": "separate",
                        "projection": "split_input", "coefficient_conditioning": "static",
                        "coefficient_activation": "identity", "output_gate": False, "temporal_bias": False}
            if any(options.get(key) != value for key, value in required.items()):
                raise ValueError("This diagnostic requires the exact saved static, separate-projection K=2 AGFL")
            self.coefficients = [f._static_coefficients().detach().cpu().numpy().tolist()
                                 for f in self.mixer.filters]
            for head, graph_filter in enumerate(self.mixer.filters):
                for hop, projection in enumerate(graph_filter.W):
                    self.handles.append(projection.register_forward_hook(self.term_hook(head, hop)))
                self.handles.append(graph_filter.register_forward_hook(self.filter_hook(head)))
        self.handles.append(self.mixer.register_forward_hook(self.attention_hook))
        self.reset(0, False)

    def reset(self, batch, graphs):
        self.batch, self.graphs = batch, graphs
        self.terms = {}
        self.temporal = self.full = self.no_two = None
        self.trial_graphs = self.hop_graphs = self.hop_rms = None

    def stem_hook(self, module, args, output):
        self.temporal = output

    def term_hook(self, head, hop):
        def hook(module, args, output):
            coefficient = self.mixer.filters[head]._static_coefficients()[hop]
            self.terms[head, hop] = coefficient * output
        return hook

    def filter_hook(self, head):
        def hook(module, args, output):
            reconstructed = (self.terms[head, 0] + self.terms[head, 1]) + self.terms[head, 2]
            if not self.torch.allclose(reconstructed, output, rtol=1e-5, atol=1e-6):
                raise ValueError("Captured hop terms do not reconstruct the original graph filter")
        return hook

    def attention_hook(self, module, args, output):
        torch = self.torch
        batch, samples, channels, features = self.batch, self.temporal.shape[-1], 22, 16
        if args[0].shape != (batch * samples, channels, features) or samples != 1125:
            raise ValueError("Expected unchunked trial-major B*1125 electrode tokens in eval mode")
        self.full = output
        if self.arm == "agfl":
            heads = module.heads
            head_terms = [torch.cat([self.terms[h, k] for h in range(heads)], dim=-1) for k in range(3)]
            self.no_two = module.proj(torch.cat([
                self.terms[h, 0] + self.terms[h, 1] for h in range(heads)], dim=-1))
            full = module.proj(torch.cat([
                (self.terms[h, 0] + self.terms[h, 1]) + self.terms[h, 2] for h in range(heads)], dim=-1))
            if not torch.allclose(full, output, rtol=1e-5, atol=1e-6):
                raise ValueError("Hop decomposition does not reconstruct the real attention output")
            if self.graphs:
                projected = torch.stack([torch.nn.functional.linear(term, module.proj.weight, bias=None)
                                         for term in head_terms], dim=1)
                projected = projected.reshape(batch, samples, 3, channels, features)
                self.hop_rms = (abs(self.model.attention_scale) * projected.square().mean((1, 3, 4)).sqrt()).cpu().numpy()
                graph = module.last_adj.permute(1, 0, 2, 3)
                squared = graph @ graph
                novel = squared * (graph == 0)
                self.hop_graphs = torch.stack([graph, squared, novel], dim=1).reshape(
                    batch, samples, 3, heads, channels, channels).mean((1, 3)).cpu().numpy()
        elif self.graphs:
            graph = module.last_attn
        if self.graphs:
            self.trial_graphs = graph.reshape(batch, samples, graph.shape[1], channels, channels).mean(1).cpu().numpy()

    def tail(self, mixed):
        """Same frozen tail as EEGModel.forward, with a specified adapter output."""
        torch, model = self.torch, self.model
        F = torch.nn.functional
        temporal = self.temporal
        batch, features, channels, samples = temporal.shape
        residual = mixed.reshape(batch, samples, channels, features).permute(0, 3, 2, 1)
        signal = temporal + model.attention_scale * residual
        signal = F.elu(model.spatial_bn(model.spatial_conv(signal)))
        signal = model.backbone_dropout(F.avg_pool2d(signal, (1, 8)))
        signal = F.elu(model.temporal_bn2(model.temporal_conv2(signal)))
        signal = model.backbone_dropout(F.avg_pool2d(signal, (1, 7))).squeeze(2)
        if signal.shape[-1] != 20:
            raise ValueError("Frozen tail input contract changed")
        features = model.feature_readout(torch.cat([
            window.features(signal[:, :, index:index + 16])
            for index, window in enumerate(model.windows)], dim=1)).reshape(batch, 5, 32)
        logits = [window.classifier(features[:, index]) for index, window in enumerate(model.windows)]
        return torch.stack(logits, dim=0).mean(dim=0)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.reset(0, False)


def identity(directory, script_hash, current, data_dir):
    return dict(kind=VERSION, source_sha256=current["source_sha256"], packages=current["packages"],
                diagnostic_script_sha256=script_hash, data_dir_override=str(data_dir) if data_dir else None,
                files={name: sha256(directory / name) for name in
                       ("checkpoint.pt", "config.json", "split.json", "result.json", "predictions.npz")})


def source_signature(config, directory):
    """Check recording bytes even when resuming previously completed cases."""
    expected = config["resolved_metadata"]["sources"]
    for source in expected:
        path = directory / source["name"]
        if not path.is_file() or sha256(path) != source["sha256"]:
            raise ValueError(f"Native recording absent or changed: {path}")


def one_run(directory, result, args, current, cache):
    import numpy as np
    import torch
    from agfl.datasets import load_dataset, validate_split
    from agfl.metrics import classification_metrics
    from agfl.models import get_model_spec
    from agfl.reproducibility import seed_everything

    config, split = read_json(directory / "config.json"), read_json(directory / "split.json")
    saved = config["provenance"]
    if (saved["source_sha256"] != current["source_sha256"] or saved["packages"] != current["packages"]):
        raise ValueError("Use the exact recorded source and package versions for checkpoint replay")
    checkpoint = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False)
    if (config != result["config"] or checkpoint["config"] != config or
            checkpoint["split_id"] != split["split_id"] or split["split_id"] != result["split_id"] or
            checkpoint.get("normalization") is not None):
        raise ValueError("Saved checkpoint/config/split/normalization mismatch")
    data = dict(config["data"])
    if args.data_dir:
        data["data_dir"] = str(args.data_dir)
    key = (config["data"]["subject"], result["dataset_fingerprint"])
    if key not in cache:
        cache[key] = load_dataset(config["dataset"], data)
    bundle = cache[key]
    if not (bundle.fingerprint == config["dataset_fingerprint"] == result["dataset_fingerprint"]
            == checkpoint["dataset_fingerprint"]):
        raise ValueError("Native recording/scaler fingerprint differs from training")
    validate_split(bundle, split)
    arrays = {}
    with np.load(directory / "predictions.npz", allow_pickle=False) as archive:
        predictions = {k: archive[k].copy() for k in archive.files}
    for partition, size, counts in (("validation", 56, [14] * 4), ("test", 288, [72] * 4)):
        indices = np.asarray(split[partition], dtype=int)
        ids = [bundle.sample_ids[i] for i in indices]
        if (len(indices) != size or np.bincount(bundle.y[indices], minlength=4).tolist() != counts or
                ids != split["sample_ids"][partition] or ids != predictions[partition + "_ids"].astype(str).tolist() or
                not np.array_equal(bundle.y[indices], predictions[partition + "_targets"])):
            raise ValueError(f"{partition} inputs/IDs/labels differ from saved outputs")
        arrays[partition + "_ids"] = np.asarray(ids)
        arrays[partition + "_targets"] = bundle.y[indices].copy()
    seed_everything(config["seeds"][0], config["deterministic"], config.get("threads", 1))
    model = get_model_spec("atcnet").rebuild_saved(config["model_options"], bundle.metadata,
                                                 config["attention"], config["attention_options"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(args.device).eval()
    if model.training or any(m.training for m in model.modules()):
        raise ValueError("Checkpoint replay must keep every module in evaluation mode")
    before = state_sha256(model)
    capture = Capture(model, config["attention"])
    errors, tail_error, measured = {}, {}, {}
    trial_maps, hop_rms, hop_maps = [], [], []
    try:
        with torch.inference_mode():
            for partition in ("validation", "test"):
                # MHA class graphs need V inputs only; its E predictions already exist.
                if partition == "test" and config["attention"] == "mha":
                    continue
                indices = np.asarray(split[partition], dtype=int)
                full_probs, ablated_probs = [], []
                for start in range(0, len(indices), args.batch_size):
                    batch = indices[start:start + args.batch_size]
                    capture.reset(len(batch), partition == "validation")
                    logits = model(torch.from_numpy(bundle.x[batch].copy()).to(args.device))
                    full_probs.append(logits.float().softmax(-1).cpu().numpy())
                    if partition == "validation":
                        trial_maps.append(capture.trial_graphs)
                        if config["attention"] == "agfl":
                            hop_rms.append(capture.hop_rms)
                            hop_maps.append(capture.hop_graphs)
                    if config["attention"] == "agfl":
                        if start == 0:
                            rebuilt = capture.tail(capture.full)
                            if not torch.allclose(rebuilt, logits, rtol=1e-5, atol=1e-6):
                                raise ValueError("External frozen-tail reconstruction differs from the unchanged model")
                            tail_error[partition] = float((rebuilt - logits).abs().max().item())
                        ablated = capture.tail(capture.no_two)
                        ablated_probs.append(ablated.float().softmax(-1).cpu().numpy())
                    if start and start % 64 == 0:
                        print(f"  {partition}: {min(start + args.batch_size, len(indices))}/{len(indices)} trials", flush=True)
                full = np.concatenate(full_probs)
                errors[partition] = check_probabilities(full, predictions[partition + "_probabilities"], partition)
                arrays[partition + "_full_probabilities"] = full
                if config["attention"] == "agfl":
                    ablated = np.concatenate(ablated_probs)
                    arrays[partition + "_no_two_hop_probabilities"] = ablated
                    measured[partition] = dict(full=classification_metrics(bundle.y[indices], full),
                                               no_two_hop=classification_metrics(bundle.y[indices], ablated))
    finally:
        capture.close()
    after = state_sha256(model)
    if before != after:
        raise ValueError("A checkpoint parameter or buffer changed during inference")
    maps = np.concatenate(trial_maps)
    if maps.shape != (56, 2, 22, 22) or not np.isfinite(maps).all() or not np.allclose(maps.sum(-1), 1, atol=1e-5):
        raise ValueError("Incomplete or invalid per-trial validation maps")
    labels = arrays["validation_targets"]
    arrays["validation_trial_maps"] = maps.astype(np.float32)
    arrays["class_maps"] = np.stack([maps[labels == ci].mean(0, dtype=np.float64) for ci in range(4)])
    if config["attention"] == "agfl":
        arrays["hop_rms"] = np.concatenate(hop_rms)
        arrays["trial_hop_maps"] = np.concatenate(hop_maps).astype(np.float32)
        arrays["hop_coefficients"] = np.asarray(capture.coefficients)
    manifest = dict(status="completed", attention=config["attention"], subject=config["data"]["subject"],
                    seed=config["seeds"][0], split_id=split["split_id"], dataset_fingerprint=bundle.fingerprint,
                    node_labels=bundle.metadata["channel_names"], class_names=bundle.metadata["label_names"],
                    graph_partition="validation", ablation_partition="test", graph_trials=56,
                    prediction_max_errors=errors, full_tail_max_errors=tail_error, metrics=measured,
                    state_before_sha256=before, state_after_sha256=after,
                    hop_coefficients=capture.coefficients, training_provenance=saved,
                    diagnostic_provenance=current,
                    intervention="Only AGFL alpha_2 A^2 V W_2 is removed; 0/1-hop branches, projection bias, backbone and classifier stay fixed.",
                    interpretation="Fixed-checkpoint reliance; not a retrained 1-hop comparison. No test-based checkpoint or figure selection.")
    return arrays, manifest


def export_summary(report, seeds, completed, status, elapsed):
    """Partial completion remains explicit; only whole all-nine scopes get figures."""
    import numpy as np
    complete_scopes, pending = [], []
    for seed in seeds:
        for subject in SUBJECTS:
            for arm in ARMS:
                if (arm, subject, seed) not in completed:
                    pending.append(dict(attention=arm, subject=subject, seed=seed))
    scopes = [("seed-0-pilot", [0], "all nine subjects; seed 0 pilot")] if 0 in seeds else []
    if len(seeds) > 1:
        scopes.append(("all-requested-seeds", seeds, f"all nine subjects; {len(seeds)} seeds"))
    if len(seeds) == 1 and seeds != [0]:
        scopes.append((f"seed-{seeds[0]}-pilot", seeds, f"all nine subjects; seed {seeds[0]} pilot"))
    for name, scope_seeds, label in scopes:
        if not all((arm, subject, seed) in completed for seed in scope_seeds for subject in SUBJECTS for arm in ARMS):
            continue
        class_maps = np.empty((2, 9, len(scope_seeds), 4, 22, 22))
        rms = np.empty((9, len(scope_seeds), 3))
        accuracies = np.empty((9, len(scope_seeds), 2))
        hop_maps = np.empty((9, len(scope_seeds), 3, 22, 22))
        run_metrics = []
        for ai, arm in enumerate(ARMS):
            for si, subject in enumerate(SUBJECTS):
                for ki, seed in enumerate(scope_seeds):
                    manifest = completed[arm, subject, seed]
                    with np.load(report / manifest["arrays"], allow_pickle=False) as archive:
                        class_maps[ai, si, ki] = archive["class_maps"].mean(1)
                        if arm == "agfl":
                            trial_rms = archive["hop_rms"]
                            # Normalize within each trial, then average trials, seeds, subjects.
                            denominator = trial_rms.sum(-1, keepdims=True)
                            # A zero polynomial has zero branch magnitudes. Retain
                            # those trials explicitly instead of dropping them.
                            fractions = np.divide(trial_rms, denominator,
                                                  out=np.zeros_like(trial_rms), where=denominator > 0)
                            rms[si, ki] = fractions.mean(0)
                            hop_maps[si, ki] = archive["trial_hop_maps"].mean(0, dtype=np.float64)
                            accuracies[si, ki] = [manifest["metrics"]["test"][mode]["accuracy"]
                                                  for mode in ("full", "no_two_hop")]
                            run_metrics.append(dict(subject=subject, seed=seed, metrics=manifest["metrics"]))
        path = report / "scopes" / f"{name}.npz"
        write_npz(path, class_cohort_maps=class_maps.mean(2).mean(1), class_subject_maps=class_maps.mean(2),
                  hop_rms_fraction_subject=rms.mean(1), ablation_subject_accuracy=accuracies.mean(1),
                  hop_cohort_maps=hop_maps.mean(1).mean(0), hop_subject_maps=hop_maps.mean(1),
                  seeds=np.asarray(scope_seeds), subjects=np.asarray(SUBJECTS))
        subject_acc = accuracies.mean(1)
        metrics = dict(full_accuracy_mean=float(subject_acc[:, 0].mean()),
                       no_two_hop_accuracy_mean=float(subject_acc[:, 1].mean()),
                       full_minus_no_two_hop_pp=float(100 * (subject_acc[:, 0] - subject_acc[:, 1]).mean()),
                       paired_subject_delta_sd_pp=float(100 * (subject_acc[:, 0] - subject_acc[:, 1]).std(ddof=1)))
        scope = dict(name=name, label=label, seeds=scope_seeds, arrays=str(path.relative_to(report)),
                     metrics=metrics, run_metrics=run_metrics)
        write_json(path.with_suffix(".json"), scope)
        complete_scopes.append(scope)
    first = next(iter(completed.values()), None)
    summary = dict(kind=VERSION, status=status, elapsed_seconds=elapsed, subjects=list(SUBJECTS),
                   requested_seeds=seeds, attentions=list(ARMS), completed_runs=len(completed),
                   expected_runs=18 * len(seeds), pending=pending, complete_scopes=complete_scopes,
                   node_labels=first["node_labels"] if first else [], class_names=first["class_names"] if first else [],
                   averaging="Time within trial, trials within true class, heads within each run, seeds within subject, then all nine subjects equally.",
                   zero_hop="Self-feature branch V W_0, not a no-attention model.",
                   multi_hop="The real signed feature branches are measured before averaging. A^2 is also computed before averaging graphs.",
                   fixed_conditions="No training, checkpoint selection, classifier updates or hyperparameter selection.",
                   protocol_note="Original pretrained-transfer/scaler and published-checkpoint provenance are inherited unchanged.")
    write_json(report / "structure_summary.json", summary)
    lines = ["# ATCNet structure diagnostics", "", f"Status: {status}; completed checkpoints: {len(completed)}/{18 * len(seeds)}.", "",
             "No training was run. All original checkpoint files are read-only inputs. "
             "Class maps group validation trials by true class after inference. "
             "The ablation removes only the fitted AGFL two-hop term on every E-session trial, "
             "without changing the other branches, output bias, backbone or classifier.", ""]
    for scope in complete_scopes:
        m = scope["metrics"]
        lines += [f"## {scope['label']}", "", f"Full AGFL: {100*m['full_accuracy_mean']:.3f}%; "
                  f"two-hop removed: {100*m['no_two_hop_accuracy_mean']:.3f}%; "
                  f"paired difference: {m['full_minus_no_two_hop_pp']:+.3f} percentage points.", ""]
    lines += ["Only complete all-nine-subject scopes are plotted. The one-seed pilot is predeclared, "
              "not selected for its score. Missing work remains listed in structure_summary.json.", "",
              "Routing weights are not anatomical or causal connectivity. Hop RMS fractions do not sum to explained variance "
              "because signed branches can cancel. This ablation measures reliance of the fitted checkpoint; "
              "it is not a comparison against an independently trained one-hop model.", ""]
    (report / "README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="Optional moved native MAT directory; all source hashes must still match")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], choices=range(5))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-minutes", type=float, default=100,
                        help="Soft budget: stop between checkpoints; rerun the same command to resume")
    args = parser.parse_args()
    if (args.batch_size < 1 or args.max_minutes <= 0 or len(set(args.seeds)) != len(args.seeds)
            or args.seeds != sorted(args.seeds)):
        parser.error("Use positive batch/time limits and unique sorted seeds")
    check_source()  # Check implementation BEFORE any project import.
    sys.path.insert(0, str(ROOT))
    import torch
    from agfl.reproducibility import provenance
    from agfl.result_paths import resolve_artifact_run
    from agfl.studies.article_atcnet_report import _records

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("The requested CUDA device is unavailable")
    args.session = args.session.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.data_dir:
        args.data_dir = args.data_dir.expanduser().resolve()
    if args.output_dir == args.session or args.session in args.output_dir.parents:
        raise ValueError("Write diagnostics to a separate output session, not the source experiment")
    import fcntl
    lock_path = args.output_dir / "artifacts" / "structure.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = lock_path.open("a+")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError("Another diagnostic job is using this output directory; do not submit it twice") from None
    report = args.output_dir / "report"
    report.mkdir(parents=True, exist_ok=True)
    # The original session contains all five seeds even when only seed 0 is replayed.
    _, records = _records(args.session, tuple(range(5)))
    expected = [(arm, subject, seed) for seed in args.seeds for subject in SUBJECTS for arm in ARMS]
    missing = [key for key in expected if key not in records]
    if missing:
        raise ValueError(f"Original completed runs are missing: {missing}")
    current, script_hash = provenance(), sha256(__file__)
    plot_hash = sha256(Path(__file__).with_name("atcnet_structure_figures.py"))
    plan = dict(kind=VERSION, source_session=str(args.session), seeds=args.seeds, subjects=list(SUBJECTS),
                attentions=list(ARMS), source_sha256=EXPECTED_SOURCE,
                diagnostic_script_sha256=script_hash, figure_script_sha256=plot_hash,
                packages=current["packages"], batch_size=args.batch_size,
                data_dir_override=str(args.data_dir) if args.data_dir else None,
                graph_partition="validation", ablation_partition="test")
    plan_path = report / "structure_plan.json"
    if plan_path.exists():
        old_plan = read_json(plan_path)
        old_seeds = old_plan.pop("seeds")
        comparable_plan = {k: v for k, v in plan.items() if k != "seeds"}
        if old_plan != comparable_plan or not set(old_seeds).issubset(args.seeds):
            raise ValueError("Output already belongs to different code/settings. Use a new output directory; old results are preserved.")
    write_json(plan_path, plan)
    start, completed, cache, verified_sources = time.monotonic(), {}, {}, set()
    status = "complete"
    try:
        for number, key in enumerate(expected, 1):
            arm, subject, seed = key
            directory, result = records[key]
            directory = resolve_artifact_run(directory)
            config = result["config"]
            source_dir = args.data_dir or Path(config["data"]["data_dir"])
            source_key = (subject, str(source_dir))
            if source_key not in verified_sources:
                source_signature(config, source_dir)
                verified_sources.add(source_key)
            signature = identity(directory, script_hash, current, args.data_dir)
            stem = report / "runs" / arm / f"A{subject:02d}" / f"seed_{seed}"
            manifest_path, array_path = stem.with_suffix(".json"), stem.with_suffix(".npz")
            if manifest_path.is_file() and array_path.is_file():
                manifest = read_json(manifest_path)
                if (manifest.get("identity") != signature or manifest.get("status") != "completed" or
                        manifest.get("arrays_sha256") != sha256(array_path)):
                    raise ValueError(f"Saved diagnostic identity/hash changed for {key}; choose a new output directory")
                completed[key] = manifest
                print(f"Verified cached {number}/{len(expected)}: {arm}/A{subject:02d}/seed_{seed}", flush=True)
                continue
            if (time.monotonic() - start) / 60 >= args.max_minutes:
                status = "partial_time_budget"
                break
            print(f"Inference only {number}/{len(expected)}: {arm}/A{subject:02d}/seed_{seed}", flush=True)
            tick = time.monotonic()
            arrays, manifest = one_run(directory, result, args, current, cache)
            write_npz(array_path, **arrays)
            manifest.update(identity=signature, arrays=str(array_path.relative_to(report)),
                            arrays_sha256=sha256(array_path), elapsed_seconds=time.monotonic() - tick)
            write_json(manifest_path, manifest)
            completed[key] = manifest
            export_summary(report, args.seeds, completed, "running", time.monotonic() - start)
            print(f"  Saved; {manifest['elapsed_seconds'] / 60:.1f} min. No parameters/buffers changed.", flush=True)
            del arrays
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except BaseException as error:
        status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
        write_json(report / "failure.json", dict(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()))
        raise
    finally:
        export_summary(report, args.seeds, completed, status, time.monotonic() - start)
        print(f"Report: {report}; status={status}; checkpoints={len(completed)}/{len(expected)}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    def terminate(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}; completed checkpoint diagnostics are retained")
    signal.signal(signal.SIGTERM, terminate)
    main()
