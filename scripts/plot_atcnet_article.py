"""Article figures from a completed ATCNet saved-array report; no model imports.

Only NumPy/SciPy/Matplotlib and MNE's standard electrode montage are used.
No recordings, checkpoints, training, or model inference are loaded or run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
from scipy.stats import spearmanr

ARMS = ("AGFL", "MHA")
COLORS = ("#247b88", "#bb623b")
MASK = ~np.eye(22, dtype=bool)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def masked(matrix):
    values = np.asarray(matrix)
    return np.ma.array(values, mask=np.broadcast_to(~MASK, values.shape))


def save(fig, output, name):
    for extension in ("pdf", "png", "svg"):
        folder = output / extension
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{name}.{extension}", dpi=400,
                    facecolor="white", bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


def matrix_axes(ax, values, labels, title, *, norm, cmap="viridis", ticks=True):
    image = ax.imshow(masked(values), cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(title, fontsize=10, pad=8)
    ax.set_xticks(range(22), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(22), labels, fontsize=6)
    if not ticks:
        ax.tick_params(labelleft=False)
    ax.tick_params(length=2, width=.5, pad=2)
    ax.set_xlabel("Source electrode", fontsize=8)
    return image


def scalp_axes(ax, values, xy, labels, title, norm, *, signed=False):
    ax.add_patch(Circle((0, 0), 1, ec="#8796a2", fc="#fafcfd", lw=.9))
    ax.plot([-.09, 0, .09], [1, 1.10, 1], color="#8796a2", lw=.9)
    for sign in (-1, 1):
        ax.plot(sign*np.array([1, 1.07, 1.04, 1]), [.16, .10, -.10, -.17],
                color="#8796a2", lw=.9)
    rows, columns = np.where(MASK)
    weights = values[rows, columns]
    chosen = np.argsort(np.abs(weights), kind="stable")[-22:]
    cmap = plt.get_cmap("RdBu_r" if signed else "viridis")
    bound = max(abs(norm.vmin), abs(norm.vmax), 1e-12)
    for index in chosen:
        dest, src, weight = rows[index], columns[index], weights[index]
        ax.add_patch(FancyArrowPatch(
            xy[src], xy[dest], arrowstyle="-|>", mutation_scale=6,
            shrinkA=6, shrinkB=6, connectionstyle="arc3,rad=.17",
            lw=.45+1.65*abs(weight)/bound, color=cmap(norm(weight)), alpha=.85, zorder=2))
    ax.scatter(xy[:, 0], xy[:, 1], s=40, fc="white", ec="#384b5c", lw=.7, zorder=3)
    for label, (x, y) in zip(labels, xy):
        ax.text(x, y+.055, label, ha="center", va="bottom", fontsize=6.2,
                zorder=4, bbox=dict(fc="white", ec="none", pad=.1, alpha=.85))
    ax.set(xlim=(-1.13, 1.13), ylim=(-1.09, 1.16), aspect="equal")
    ax.set_title(title, fontsize=10, pad=7)
    ax.axis("off")


def accuracy_stability(rows, consistency, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), layout="constrained")
    ax = axes[0]
    means = np.array([row["accuracy_mean"] for row in rows[:2]])*100
    sds = np.array([row["accuracy_subject_sd"] for row in rows[:2]])*100
    ax.bar(range(2), means, color=COLORS, width=.52, alpha=.92)
    ax.errorbar(range(2), means, yerr=sds, fmt="none", ecolor="#263746", capsize=4, lw=1)
    for x, mean, sd in zip(range(2), means, sds):
        ax.text(x, mean+sd+2, f"{mean:.2f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set(xticks=range(2), xticklabels=ARMS, ylim=(0, 100), ylabel="Test accuracy (%)",
           title="a  Classification accuracy")
    ax.text(.5, .96, f"AGFL - MHA: {means[0]-means[1]:+.3f} percentage points",
            transform=ax.transAxes, ha="center", fontsize=7.5)
    ax = axes[1]
    for si in range(9):
        ax.plot([0, 1], consistency[:, si], c="#c5cdd3", lw=.8, zorder=1)
    for ai in range(2):
        ax.scatter(np.full(9, ai), consistency[ai], s=19, c=COLORS[ai], zorder=3)
        mean, sd = consistency[ai].mean(), consistency[ai].std(ddof=1)
        ax.errorbar(ai+.18, mean, yerr=sd, color=COLORS[ai], marker="D", markersize=5,
                    capsize=3, lw=1.4, zorder=4)
        ax.text(ai+.08, -.16, f"{mean:.3f} +/- {sd:.3f}", ha="center", fontsize=7.6)
    ax.set(xticks=range(2), xticklabels=ARMS, xlim=(-.4, 1.52), ylim=(-.21, 1.08),
           yticks=np.arange(0, 1.01, .2), ylabel="Off-diagonal Spearman correlation",
           title="b  Routing consistency")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.14)
        ax.set_axisbelow(True)
    save(fig, output, "01_accuracy_and_routing_consistency")


def routing_figures(cohort, labels, xy, output):
    norm = Normalize(0, float(cohort[:, MASK].max()))
    delta = cohort[0]-cohort[1]
    bound = float(np.abs(delta[MASK]).max())
    delta_norm = TwoSlopeNorm(0, -bound, bound)
    titles = ["a  AGFL: direct graph A", "b  MHA: attention weights", "c  AGFL minus MHA"]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.45), layout="constrained")
    for ai, ax in enumerate(axes):
        image = matrix_axes(ax, cohort[ai] if ai<2 else delta, labels, titles[ai],
                            norm=norm if ai<2 else delta_norm, cmap="viridis" if ai<2 else "RdBu_r")
        if ai == 0:
            ax.set_ylabel("Destination electrode", fontsize=8)
        fig.colorbar(image, ax=ax, fraction=.046, pad=.025, shrink=.82,
                     label="Routing weight" if ai<2 else "Weight difference")
    save(fig, output, "02_cohort_routing_heatmaps")
    fig, axes = plt.subplots(1, 3, figsize=(9.1, 3.4), layout="constrained")
    for ai, ax in enumerate(axes):
        scalp_axes(ax, cohort[ai] if ai<2 else delta, xy, labels, titles[ai],
                   norm if ai<2 else delta_norm, signed=ai==2)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=axes[:2],
                 orientation="horizontal", fraction=.045, pad=.035, shrink=.75,
                 label="Off-diagonal routing weight")
    fig.colorbar(plt.cm.ScalarMappable(norm=delta_norm, cmap="RdBu_r"), ax=axes[2],
                 orientation="horizontal", fraction=.045, pad=.035, shrink=.80,
                 ticks=[-bound, 0, bound], format="%.2f", label="AGFL - MHA")
    save(fig, output, "03_cohort_routing_scalp")


def class_figures(class_maps, class_names, labels, xy, output):
    contrasts = class_maps-class_maps.mean(1, keepdims=True)
    bound = float(np.abs(contrasts[:, :, MASK]).max())
    norm = TwoSlopeNorm(0, -bound, bound)
    for scalp in (False, True):
        fig, axes = plt.subplots(2, 4, figsize=(12.2, 6.6 if not scalp else 6.0),
                                 layout="constrained")
        for ai in range(2):
            for ci, name in enumerate(class_names):
                ax = axes[ai, ci]
                title = f"{ARMS[ai]}: {name}"
                if scalp:
                    scalp_axes(ax, contrasts[ai, ci], xy, labels, title, norm, signed=True)
                else:
                    matrix_axes(ax, contrasts[ai, ci], labels, title, norm=norm, cmap="RdBu_r")
                    if ci == 0:
                        ax.set_ylabel("Destination electrode", fontsize=8)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), ax=axes,
                     fraction=.025, pad=.02, shrink=.80,
                     label="Class routing minus all-class routing")
        save(fig, output, "05_class_specific_scalp" if scalp else "04_class_specific_heatmaps")


def multi_hop_figures(scope, labels, output):
    maps = scope["hop_cohort_maps"]
    norm = Normalize(0, float(maps[:2, MASK].max()))
    novel_norm = Normalize(0, float(maps[2, MASK].max()))
    titles = ["a  Direct routing A", "b  Two-hop routing A squared", "c  Two-hop paths where A = 0"]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.45), layout="constrained")
    for hi, ax in enumerate(axes):
        image = matrix_axes(ax, maps[hi], labels, titles[hi], norm=norm if hi<2 else novel_norm)
        if hi == 0:
            ax.set_ylabel("Destination electrode", fontsize=8)
        fig.colorbar(image, ax=ax, fraction=.046, pad=.025, shrink=.82,
                     label="Routing weight" if hi<2 else "New-path mass (separate scale)")
    save(fig, output, "06_direct_and_multi_hop_routing")
    fractions = scope["hop_rms_fraction_subject"]
    accuracy = 100*scope["ablation_subject_accuracy"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
    ax = axes[0]
    for row in fractions:
        ax.plot(range(3), 100*row, color="#c5cdd3", lw=.8, zorder=1)
    means, sds = 100*fractions.mean(0), 100*fractions.std(0, ddof=1)
    ax.errorbar(range(3), means, yerr=sds, color=COLORS[0], marker="o", capsize=4, lw=1.7)
    for x, mean, sd in zip(range(3), means, sds):
        ax.text(x, mean+sd+2.5, f"{mean:.1f}%", ha="center", fontsize=8.5)
    ax.set(xticks=range(3), xticklabels=["0-hop", "1-hop", "2-hop"], xlim=(-.3, 2.3), ylim=(0, 60),
           ylabel="Share of summed branch RMS (%)", title="a  Fitted branch magnitude")
    ax = axes[1]
    for row in accuracy:
        ax.plot([0, 1], row, color="#bcc8cf", lw=.9, zorder=1)
        ax.scatter([0, 1], row, c=[COLORS[0], "#846aa8"], s=18, zorder=2)
    means = accuracy.mean(0)
    ax.scatter([0, 1], means, marker="D", s=60, c=[COLORS[0], "#846aa8"],
               ec="white", lw=.6, zorder=4)
    ax.set(xticks=[0, 1], xticklabels=[f"Full AGFL\n{means[0]:.2f}%", f"2-hop removed\n{means[1]:.2f}%"],
           xlim=(-.3, 1.3), ylim=(60, 92), ylabel="Test accuracy (%)", title="b  Fixed-checkpoint ablation")
    ax.text(.5, .96, f"Mean change: {means[1]-means[0]:+.2f} percentage points",
            transform=ax.transAxes, va="top", ha="center", fontsize=7.8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.14)
    save(fig, output, "07_multi_hop_magnitude_and_ablation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.report.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if source == output or source in output.parents:
        raise ValueError("Use a separate figure destination to preserve the source report")
    summary = load_json(source/"structure_summary.json")
    job = load_json(source/"five_seed_job.json")
    compact = load_npz(source/"diagnostics-compact/cohort.npz")
    scope = load_npz(source/"scopes/all-requested-seeds.npz")
    accuracy = load_json(source/"article_accuracy.json")
    if (summary["status"] != "complete" or summary["completed_runs"] != 90 or
            summary["subjects"] != list(range(1, 10)) or summary["requested_seeds"] != list(range(5)) or
            job["status"] != "complete" or job["training"] or job["plots_exit_code"]):
        raise ValueError("A complete nine-subject, five-seed inference-only report is required")
    maps = compact["per_run_maps"]
    if (compact["attention_order"].astype(str).tolist() != ["agfl", "mha"] or
            compact["subject_order"].tolist() != list(range(1, 10)) or
            compact["seed_order"].tolist() != list(range(5)) or
            maps.shape != (2, 9, 5, 22, 22) or not compact["available"].all() or
            not np.isfinite(maps).all() or (maps < 0).any() or
            not np.allclose(maps.sum(-1), 1, atol=1e-5)):
        raise ValueError("Invalid or incomplete cached routing arrays")
    if scope["seeds"].tolist() != list(range(5)) or scope["subjects"].tolist() != list(range(1, 10)):
        raise ValueError("The detailed scope is not the full five-seed cohort")
    rows = accuracy["rows"]
    if [row["evaluation"] for row in rows] != ["agfl", "mha", "agfl_two_hop_removed_fixed_checkpoint"]:
        raise ValueError("Unexpected accuracy table ordering")
    files = []
    run_means = np.zeros((2, 9, 5, 22, 22))
    run_classes = np.zeros((2, 9, 5, 4, 22, 22))
    run_accuracy = np.zeros((9, 5, 2))
    seen = set()
    for path in sorted((source/"runs").rglob("*.json")):
        record = load_json(path)
        key = record["attention"], record["subject"], record["seed"]
        if key in seen or key[0] not in ("agfl", "mha") or key[1] not in range(1, 10) or key[2] not in range(5):
            raise ValueError("Duplicate or unexpected saved checkpoint")
        seen.add(key)
        if record["state_before_sha256"] != record["state_after_sha256"]:
            raise ValueError("A replay changed its checkpoint state")
        if any(v != 0 for v in record["prediction_max_errors"].values()):
            raise ValueError("The report contains a non-exact saved-prediction replay")
        array_path = source/record["arrays"]
        if digest(array_path) != record["arrays_sha256"]:
            raise ValueError("A diagnostic array checksum does not match")
        arrays = load_npz(array_path)
        ai, si, seed = (0 if key[0] == "agfl" else 1), key[1]-1, key[2]
        run_means[ai, si, seed] = arrays["validation_trial_maps"].mean(0, dtype=np.float64).mean(0)
        run_classes[ai, si, seed] = arrays["class_maps"].mean(1)
        if ai == 0:
            for mi, mode in enumerate(("full", "no_two_hop")):
                probabilities = arrays[f"test_{mode}_probabilities"]
                run_accuracy[si, seed, mi] = (probabilities.argmax(-1) == arrays["test_targets"]).mean()
        files.append(dict(path=str(path.relative_to(source)), sha256=digest(path),
                          array_path=record["arrays"], array_sha256=record["arrays_sha256"]))
    if len(seen) != 90 or not np.allclose(run_means, maps, rtol=1e-12, atol=1e-12):
        raise ValueError("The compact routing export differs from the individual saved cases")
    if not np.allclose(run_classes.mean(2).mean(1), scope["class_cohort_maps"]):
        raise ValueError("Class maps differ from the individual saved cases")
    if not np.allclose(run_accuracy.mean(1), scope["ablation_subject_accuracy"]):
        raise ValueError("Ablation means differ from the individual saved probabilities")
    for mi, ri in ((0, 0), (1, 2)):
        per_subject = run_accuracy[:, :, mi].mean(1)
        if not np.isclose(per_subject.mean(), rows[ri]["accuracy_mean"], atol=1e-12):
            raise ValueError("Accuracy table differs from saved AGFL probabilities")
    consistency = np.array([
        [np.mean([spearmanr(maps[ai, si, i][MASK], maps[ai, si, j][MASK]).statistic
                  for i, j in combinations(range(5), 2)]) for si in range(9)]
        for ai in range(2)])
    if not np.isfinite(consistency).all():
        raise ValueError("Undefined seed consistency")
    from mne.channels import make_standard_montage
    labels = summary["node_labels"]
    montage = make_standard_montage("standard_1020").get_positions()["ch_pos"]
    xyz = np.array([montage[label] for label in labels])
    radial = np.linalg.norm(xyz[:, :2], axis=1)
    # Azimuthal equidistant projection avoids collapsing lateral electrodes
    # with similar x/y but different scalp height onto almost identical points.
    polar = np.arctan2(radial, xyz[:, 2])
    xy = xyz[:, :2] * np.divide(polar, radial, out=np.zeros_like(radial), where=radial>0)[:, None]
    xy /= np.linalg.norm(xy, axis=1).max()/.89
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 10, "axes.labelsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "axes.linewidth": .7, "savefig.dpi": 400})
    accuracy_stability(rows, consistency, output)
    routing_figures(maps.mean(2).mean(1), labels, xy, output)
    class_figures(scope["class_cohort_maps"], summary["class_names"], labels, xy, output)
    multi_hop_figures(scope, labels, output)
    captions = [
        "ATCNET ARTICLE FIGURES: NINE SUBJECTS, FIVE SEEDS", "",
        "All figures summarize A01-A09 and seeds 0-4. No subject or seed is omitted.",
        "The model is pretrained ATCNet with a spatial attention adapter, not its native temporal-attention configuration.",
        "Each subject is trained separately in the source study. Only downloaded arrays are used here.",
        "Means average five seeds within subject, then nine subjects equally. SD is between subject means.",
        "Graph summaries use 56 adaptation-validation trials per run (14 per class); accuracy uses 288 E-session trials per subject.",
        "Routing plots mask every diagonal entry without renormalizing the remaining weights. No source-electrode ranking is computed.", "",
        "01 Accuracy and routing consistency. Left: full AGFL and MHA mean test accuracy with between-subject SD; the accuracy axis starts at zero.",
        "Right: each paired set of small dots is one subject's mean Spearman correlation over all ten seed pairs, using all 462 directed off-diagonal weights.",
        "Diamonds and error bars give the nine-subject mean and SD. Seed changes affect validation membership as well as model fitting.", "",
        "02 Cohort routing heatmaps. AGFL direct graph A and MHA attention weights share a sequential color scale; their signed difference uses a symmetric scale.",
        "Rows receive information from columns. AGFL A precedes its signed polynomial feature filter; these plots do not compare complete feature transformations.", "",
        "03 Cohort scalp routing. The strongest 22 directed off-diagonal edges are displayed per panel; the difference panel uses the strongest absolute differences.",
        "Arrows point from source to destination; reciprocal edges curve to opposite sides. Both methods have the same displayed edge count.",
        "Standard 10-20 coordinates are shown using an azimuthal equidistant projection; the scalp diagrams are schematic.",
        "Routing weights are learned model interactions, not anatomical or causal brain connectivity.", "",
        "04 Class-specific heatmaps. Each true class mean is shown after subtracting that method's all-class mean. All eight panels share one signed color scale.",
        "Class grouping is performed after inference and does not update model parameters. Differences are descriptive, not a new inferential significance test.", "",
        "05 Class-specific scalp routing. The 22 largest absolute off-diagonal class deviations are displayed per panel, with the same signed scale as figure 04.",
        "Red indicates stronger routing than the method's all-class mean; blue indicates weaker routing. All four classes are retained.", "",
        "06 Direct and multi-hop routing. A squared is computed at each original time point before averaging; it is never obtained by squaring a cohort-average graph.",
        "The first two panels share a color scale. The last panel is mean(A squared * indicator(A = 0)), with a separate explicitly labeled scale.",
        "Only off-diagonal endpoints are displayed; path weights do not include signed branch coefficients or feature projections.", "",
        "07 Branch magnitude and fixed-checkpoint ablation. Left: branch RMS after fitted coefficients, feature projections and output projection, excluding output bias.",
        "RMS is normalized within each validation trial and then averaged across trials, seeds and subjects. Shares describe magnitude, not variance explained.",
        "Thin lines show nine subject means; bold points and bars show their mean and SD. Branch magnitudes describe complete branches, including the zero-hop self-feature branch.",
        "Right: only the two-hop branch is removed; zero/one-hop branches, output bias, backbone and classifier are unchanged. No retraining or checkpoint selection is performed.",
        "This intervention measures reliance of the fitted model and is not a separately trained one-hop baseline.", "",
        "FORMATS", "pdf/: vector figures for article/Overleaf. png/: 400 dpi previews. svg/: editable vector figures.",
        "PROVENANCE", "Original pretrained-checkpoint/transfer and scaler provenance is inherited unchanged; see the source report.",
        "figure_manifest.json records the inputs and script hashes. summary_values.csv contains the plotted cohort numbers.",
    ]
    (output/"CAPTIONS_AND_METHODS.txt").write_text("\n".join(captions)+"\n")
    values = []
    for ai, row in enumerate(rows):
        values.append(dict(metric="test_accuracy", method=row["evaluation"], mean=row["accuracy_mean"],
                           between_subject_sd=row["accuracy_subject_sd"], unit="fraction"))
        if ai<2:
            values.append(dict(metric="offdiagonal_seed_spearman", method=row["evaluation"],
                               mean=float(consistency[ai].mean()), between_subject_sd=float(consistency[ai].std(ddof=1)), unit="correlation"))
    fractions = scope["hop_rms_fraction_subject"]
    for hi in range(3):
        values.append(dict(metric="branch_rms_share", method=f"agfl_{hi}_hop", mean=float(fractions[:, hi].mean()),
                           between_subject_sd=float(fractions[:, hi].std(ddof=1)), unit="fraction"))
    with (output/"summary_values.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    figure_files = sorted(path for extension in ("pdf", "png", "svg") for path in (output/extension).glob(f"*.{extension}"))
    manifest = dict(subjects=list(range(1,10)), seeds=list(range(5)), checkpoints=90,
                    script_sha256=digest(__file__), source_report=str(source),
                    training=False, inference=False, offdiagonal_routing_only=True,
                    inputs=files, source_files=[dict(path=name, sha256=digest(source/name)) for name in
                        ["article_accuracy.json", "structure_summary.json", "five_seed_job.json",
                         "scopes/all-requested-seeds.npz", "diagnostics-compact/cohort.npz"]],
                    outputs=[dict(path=str(path.relative_to(output)), sha256=digest(path)) for path in figure_files])
    (output/"figure_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(f"Saved {len(figure_files)} figure files (7 PDF, 7 PNG, 7 SVG) to {output}")


if __name__ == "__main__":
    main()
