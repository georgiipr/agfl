"""Standalone plots of saved ATCNet graph arrays; no AGFL import or inference.

Input is either the original diagnostics-compact directory or the report made
by atcnet_structure_replay.py. Existing NumPy/SciPy/Matplotlib/MNE suffice.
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

ARMS = ("agfl", "mha")
COLORS = ("#247b88", "#bb623b")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def off_diagonal(matrix):
    """Mask self-edges for display; retain the original off-diagonal weights."""
    values = np.asarray(matrix)
    mask = np.broadcast_to(np.eye(values.shape[-1], dtype=bool), values.shape)
    return np.ma.array(values, mask=mask)


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=220, facecolor="white")
    plt.close(fig)


def retire_obsolete_figure(output):
    """Keep the previous self-routing figure outside the active report."""
    for suffix in ("png", "pdf"):
        path = output / "figures" / f"routing_structure.{suffix}"
        if path.is_file():
            archive = output.parent / "artifacts" / "retired-figures"
            archive.mkdir(parents=True, exist_ok=True)
            target = archive / f"routing_structure-{sha256(path)[:12]}.{suffix}"
            if target.exists():
                if sha256(target) != sha256(path):
                    raise ValueError("An archived figure has a conflicting checksum")
                path.unlink()
            else:
                path.replace(target)


def positions(labels):
    # Library-supplied standard montage; no project/data/model imports.
    from mne.channels import make_standard_montage
    lookup = make_standard_montage("standard_1020").get_positions()["ch_pos"]
    xyz = np.asarray([lookup[name] for name in labels])
    xy = xyz[:, :2].copy()
    xy /= np.linalg.norm(xy, axis=1).max() / .89
    return xy


def scalp(ax, matrix, labels, *, norm, signed=False, edges=22, title=""):
    xy = positions(labels)
    ax.add_patch(Circle((0, 0), 1, ec="#8e99a4", fc="#f8fafc", lw=1))
    ax.plot([-.09, 0, .09], [.998, 1.1, .998], color="#8e99a4", lw=1)
    ax.plot([-1, -1.07, -1.04, -.99], [.16, .1, -.1, -.17], color="#8e99a4", lw=1)
    ax.plot([1, 1.07, 1.04, .99], [.16, .1, -.1, -.17], color="#8e99a4", lw=1)
    rows, cols = np.where(~np.eye(len(labels), dtype=bool))
    values = matrix[rows, cols]
    chosen = np.argsort(np.abs(values), kind="stable")[-edges:]
    cmap = plt.get_cmap("RdBu_r" if signed else "viridis")
    for ix in chosen:
        destination, source, value = rows[ix], cols[ix], values[ix]
        bend = .16 if destination > source else -.16
        width = .6 + 2.4 * abs(float(value)) / max(abs(norm.vmin), abs(norm.vmax), 1e-12)
        ax.add_patch(FancyArrowPatch(xy[source], xy[destination],
                     arrowstyle="-|>", mutation_scale=7, shrinkA=8, shrinkB=8,
                     connectionstyle=f"arc3,rad={bend}", color=cmap(norm(value)),
                     linewidth=width, alpha=.8, zorder=2))
    ax.scatter(*xy.T, s=100, fc="white", ec="#384b5c", lw=.8, zorder=3)
    for label, (x, y) in zip(labels, xy):
        ax.text(x, y + .062, label, ha="center", va="bottom", fontsize=7.5,
                zorder=4, bbox=dict(fc="white", ec="none", pad=.2, alpha=.8))
    ax.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.2), aspect="equal", title=title)
    ax.axis("off")


def heatmaps(cohort, labels, directory):
    difference = cohort[0] - cohort[1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))
    vmax = float(off_diagonal(cohort).max())
    limit = max(float(np.abs(off_diagonal(difference)).max()), 1e-12)
    for index, ax in enumerate(axes):
        matrix = cohort[index] if index < 2 else difference
        image = ax.imshow(off_diagonal(matrix), cmap="viridis" if index < 2 else "RdBu_r",
                          vmin=0 if index < 2 else -limit, vmax=vmax if index < 2 else limit)
        ax.set(title=("AGFL: graph A", "MHA: attention weights", "AGFL minus MHA")[index],
               xlabel="Source electrode", ylabel="Destination electrode" if index == 0 else "")
        ax.set_xticks(range(22), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(22), labels, fontsize=7)
        fig.colorbar(image, ax=ax, shrink=.65, pad=.025, label="Mean routing weight" if index < 2 else "Weight difference")
    fig.suptitle("ATCNet off-diagonal electrode routing: nine subjects, five seeds", fontsize=15, y=.985)
    fig.subplots_adjust(left=.045, right=.97, bottom=.22, top=.87, wspace=.3)
    fig.text(.5, .055, "Validation trials; equal seed means within each subject, then equal subject means. Self-edges are masked; other weights are unchanged.\n"
             "Rows receive information from columns. AGFL A is before its polynomial filter; these are routing maps, not brain connectivity.",
             ha="center", fontsize=9, color="#455767")
    save(fig, directory, "cohort_routing_heatmaps")


def scalp_comparison(cohort, labels, directory):
    mask = ~np.eye(22, dtype=bool)
    norm = Normalize(0, float(cohort[:, mask].max()))
    difference = cohort[0] - cohort[1]
    bound = max(float(np.abs(difference[mask]).max()), 1e-12)
    delta_norm = TwoSlopeNorm(0, -bound, bound)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.6))
    for index in range(3):
        scalp(axes[index], cohort[index] if index < 2 else difference, labels,
              norm=norm if index < 2 else delta_norm, signed=index == 2,
              title=("AGFL: graph A", "MHA", "AGFL minus MHA")[index])
    fig.subplots_adjust(left=.02, right=.98, top=.88, bottom=.25, wspace=.1)
    cax = fig.add_axes([.12, .18, .42, .024])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax,
                 orientation="horizontal", label="Mean off-diagonal routing weight")
    cax = fig.add_axes([.73, .18, .2, .024])
    fig.colorbar(plt.cm.ScalarMappable(norm=delta_norm, cmap="RdBu_r"), cax=cax,
                 orientation="horizontal", ticks=[-bound, 0, bound], format="%.2f",
                 label="Routing-weight difference")
    fig.suptitle("Cohort routing on the electrode layout", fontsize=15, y=.99)
    fig.text(.5, .035, "22 strongest off-diagonal directed edges per panel (by absolute difference on the right). Arrows: source to destination.\n"
             "Display threshold is identical in edge count, not learned sparsity. Standard 10-20 positions; schematic, not anatomical connectivity.",
             ha="center", fontsize=8.5, color="#455767")
    save(fig, directory, "cohort_routing_scalp")


def seed_consistency(maps, subjects, seeds, directory):
    mask = ~np.eye(22, dtype=bool)
    values = np.empty((2, len(subjects)))
    pair_rows = []
    for ai, arm in enumerate(ARMS):
        for si, subject in enumerate(subjects):
            correlations = []
            for i, j in combinations(range(len(seeds)), 2):
                first, second = maps[ai, si, i], maps[ai, si, j]
                correlation = float(spearmanr(first[mask], second[mask]).statistic)
                if not np.isfinite(correlation):
                    raise ValueError("A seed comparison has undefined correlation")
                correlations.append(correlation)
                pair_rows.append(dict(attention=arm, subject=int(subject), seed_1=int(seeds[i]),
                                      seed_2=int(seeds[j]), map_spearman=correlation))
            values[ai, si] = np.mean(correlations)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for si in range(len(subjects)):
        ax.plot([si - .13, si + .13], values[:, si], color="#b8c4ce", lw=1, zorder=1)
    means = values.mean(1)
    for ai in range(2):
        ax.scatter(np.arange(len(subjects)) + (-.13 if ai == 0 else .13), values[ai],
                   s=45, c=COLORS[ai], zorder=3,
                   label=f"{ARMS[ai].upper()}: cohort mean {means[ai]:.3f}")
        ax.axhline(means[ai], color=COLORS[ai], lw=1, ls="--", alpha=.6)
    ax.set(xticks=range(len(subjects)), xticklabels=[f"A{s:02d}" for s in subjects],
           xlim=(-.6, len(subjects)-.4), ylim=(-.1, 1.08), ylabel="Pairwise seed Spearman correlation",
           xlabel="Subject", title="22 electrodes; all 462 directed off-diagonal entries")
    ax.tick_params(axis="x", labelsize=9)
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.axhline(0, color="#a8b4bc", lw=.7)
    ax.grid(axis="y", alpha=.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Off-diagonal routing consistency across seeds", fontsize=15, y=.98)
    fig.subplots_adjust(left=.10, right=.97, top=.83, bottom=.24)
    fig.text(.5, .045, f"Each dot: one subject's mean over all {len(seeds) * (len(seeds)-1)//2} seed pairs. Dashed lines: equal-weight cohort mean.\n"
             "Seeds also change the validation subset. This measures combined fit/partition consistency, not initialization alone.",
             ha="center", fontsize=9, color="#455767")
    save(fig, directory, "seed_consistency")
    with (directory.parent / "seed_pair_statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)
    return values


def detailed_figures(report, output):
    """Plot only complete nine-subject scopes exported by the replay utility."""
    report = Path(report)
    metadata = json.loads((report / "structure_summary.json").read_text())
    outputs = []
    labels = metadata["node_labels"]
    classes = metadata["class_names"]
    for scope in metadata["complete_scopes"]:
        with np.load(report / scope["arrays"], allow_pickle=False) as archive:
            class_maps = archive["class_cohort_maps"]
            fractions = archive["hop_rms_fraction_subject"]
            test_accuracy = archive["ablation_subject_accuracy"]
            hop_maps = archive["hop_cohort_maps"]
        tag = scope["name"]
        folder = output / tag
        cohort = class_maps.mean(1)
        # Class deviations remove the common routing background, with one shared scale.
        differences = class_maps - cohort[:, None]
        limit = max(float(np.abs(off_diagonal(differences)).max()), 1e-12)
        norm = TwoSlopeNorm(0, -limit, limit)
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        for ai in range(2):
            for ci in range(4):
                scalp(axes[ai, ci], differences[ai, ci], labels, norm=norm,
                      signed=True, title=f"{ARMS[ai].upper()}: {classes[ci]}")
        fig.subplots_adjust(left=.02, right=.91, top=.88, bottom=.14, hspace=.12, wspace=.02)
        cax = fig.add_axes([.93, .24, .012, .45])
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), cax=cax,
                     label="Class minus all-class routing weight")
        fig.suptitle(f"Class-specific electrode routing ({scope['label']})", fontsize=15)
        fig.text(.5, .035, "Validation labels group trials after inference; no model fitting. 22 strongest signed class deviations per panel.\n"
                 "Equal seeds within subject, then all nine subjects. Shared color scale; source-to-destination arrows. Descriptive, not anatomical connectivity.",
                 ha="center", fontsize=8.5)
        save(fig, folder, "class_specific_scalp")
        fig, axes = plt.subplots(2, 4, figsize=(15, 8.4))
        for ai in range(2):
            for ci in range(4):
                ax = axes[ai, ci]
                image = ax.imshow(off_diagonal(differences[ai, ci]), cmap="RdBu_r", norm=norm)
                ax.set(title=f"{ARMS[ai].upper()}: {classes[ci]}", xlabel="Source", ylabel="Destination")
                ax.set_xticks(range(22), labels, rotation=90, fontsize=5)
                ax.set_yticks(range(22), labels, fontsize=5)
        fig.subplots_adjust(left=.045, right=.875, top=.89, bottom=.16, wspace=.36, hspace=.48)
        cax = fig.add_axes([.9, .25, .012, .5])
        fig.colorbar(image, cax=cax, label="Class minus all-class routing weight")
        fig.suptitle(f"Class-specific routing contrast ({scope['label']})", fontsize=15)
        fig.text(.5, .035, "All four classes and all nine subjects included; each class has 14 validation trials per run.\n"
                 "Self-edges are masked; off-diagonal weights are unchanged and unthresholded. Exact class means and contrasts are retained as arrays.", ha="center", fontsize=9)
        save(fig, folder, "class_specific_heatmaps")
        # These are means of trial/time/head-level A^k, never powers of a cohort mean.
        fig, axes = plt.subplots(1, 3, figsize=(14, 5.6))
        vmax = float(off_diagonal(hop_maps[:2]).max())
        for hi, ax in enumerate(axes):
            image = ax.imshow(off_diagonal(hop_maps[hi]), vmin=0,
                              vmax=vmax if hi < 2 else max(float(off_diagonal(hop_maps[hi]).max()), 1e-12), cmap="viridis")
            ax.set(title=("Direct routing A", "Two-step routing A squared", "Two-step paths absent from direct A")[hi],
                   xlabel="Source", ylabel="Destination" if hi == 0 else "")
            ax.set_xticks(range(22), labels, rotation=90, fontsize=6)
            ax.set_yticks(range(22), labels, fontsize=6)
            fig.colorbar(image, ax=ax, shrink=.65, pad=.02,
                         label="New-edge mass (own scale)" if hi == 2 else "Mean routing weight")
        fig.suptitle(f"AGFL direct and multi-hop routing ({scope['label']})", fontsize=15)
        fig.subplots_adjust(left=.04, right=.98, top=.85, bottom=.22, wspace=.32)
        fig.text(.5, .04, "A squared is computed before averaging. Right: mean of (A squared) times the per-timepoint indicator A = 0; its color scale is separate.\n"
                 "Only off-diagonal endpoints are displayed. Routing mass does not include signed coefficients or feature projections.",
                 ha="center", fontsize=9)
        save(fig, folder, "direct_multihop_routing")
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
        ax = axes[0]
        for si in range(9):
            ax.plot(range(3), fractions[si], color="#b7c5cc", lw=1, alpha=.7)
        ax.errorbar(range(3), fractions.mean(0), yerr=fractions.std(0, ddof=1),
                    color=COLORS[0], marker="o", capsize=4, lw=2)
        ax.set(xticks=range(3), xticklabels=["0-hop: self", "1-hop: direct", "2-hop"],
               ylabel="Fraction of summed branch RMS", ylim=(0, 1.04), title="Observed branch magnitude")
        ax = axes[1]
        for si in range(9):
            ax.plot([0, 1], 100 * test_accuracy[si], color="#bac5cd", lw=.9, zorder=1)
            ax.scatter([0, 1], 100 * test_accuracy[si], c=[COLORS[0], "#846aa8"], s=24, zorder=2)
        means = test_accuracy.mean(0) * 100
        ax.scatter([0, 1], means, marker="D", s=100, c=[COLORS[0], "#846aa8"], ec="white", zorder=3)
        ax.set(xticks=[0, 1], xticklabels=[f"Full AGFL\n{means[0]:.2f}%", f"2-hop term removed\n{means[1]:.2f}%"],
               ylabel="E-session accuracy (%)", xlim=(-.35, 1.35), title="Fixed-checkpoint intervention")
        for ax in axes:
            ax.grid(axis="y", alpha=.15)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"AGFL multi-hop use and contribution ({scope['label']})", fontsize=15)
        fig.subplots_adjust(left=.08, right=.98, top=.84, bottom=.25, wspace=.32)
        fig.text(.5, .035, "Left: thin lines are nine subject means; bold line and bars are the mean and between-subject SD.\n"
                 "Validation-trial RMS includes per-hop feature and output projections, excluding output bias; fractions do not imply variance explained.\n"
                 "Right: only the learned 2-hop term is removed; 0/1-hop terms, output bias and classifier remain fixed. No retraining or test-based selection.\n"
                 "Ablation measures reliance of this fitted model, not the best performance achievable by a separately trained 1-hop model.",
                 ha="center", fontsize=8.5)
        save(fig, folder, "multihop_contribution_ablation")
        outputs.append(tag)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-graphs", type=Path)
    parser.add_argument("--details", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.cached_graphs and not args.details:
        parser.error("Provide --cached-graphs and/or --details")
    output = args.output_dir.expanduser().resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    retire_obsolete_figure(output)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "axes.titlepad": 10})
    if args.cached_graphs:
        source = args.cached_graphs
        manifest = json.loads((source / "cohort.json").read_text())
        with np.load(source / "cohort.npz", allow_pickle=False) as archive:
            maps = archive["per_run_maps"].copy()
            subjects, seeds = archive["subject_order"].copy(), archive["seed_order"].copy()
            available = archive["available"].copy()
            arms = archive["attention_order"].astype(str).tolist()
        if (manifest["status"] != "complete" or arms != list(ARMS) or
                subjects.tolist() != list(range(1, 10)) or seeds.tolist() != list(range(5)) or
                maps.shape != (2, 9, 5, 22, 22) or not available.all() or not np.isfinite(maps).all()):
            raise ValueError("Cached figures require the complete declared 9-subject, 5-seed cohort")
        if (maps < 0).any() or not np.allclose(maps.sum(-1), 1, atol=1e-5):
            raise ValueError("Saved routing maps are not row probabilities")
        if len(manifest["runs"]) != 90 or manifest.get("failures"):
            raise ValueError("Saved graph manifest is incomplete")
        labels = manifest["node_labels"]
        cohort = maps.mean(2).mean(1)
        heatmaps(cohort, labels, figures)
        scalp_comparison(cohort, labels, figures)
        consistency = seed_consistency(maps, subjects, seeds, figures)
        summary = dict(status="complete", subjects=subjects.tolist(), seeds=seeds.tolist(),
                       graph_runs=90, partition=manifest["partition"], node_labels=labels,
                       source_manifest_sha256=sha256(source / "cohort.json"),
                       source_arrays_sha256=sha256(source / "cohort.npz"),
                       averaging="Equal seeds within subject, then all nine subjects equally.",
                       analysis_scope="Routing-map displays and consistency statistics use only off-diagonal entries; original weights are not renormalized.",
                       consistency_definition="Spearman correlation of all 462 directed off-diagonal weights for each seed pair; mean over 10 pairs within subject, then over nine subjects.",
                       caveats=["Routing maps are not anatomical or causal connectivity.",
                                "Graph A is before the learned AGFL polynomial filter.",
                                "Validation membership changes with seed; consistency includes partition variation.",
                                "Head identities are averaged within each run; heads are not aligned between fits."],
                       runs=[{k: r[k] for k in ("attention", "subject", "seed", "checkpoint_sha256",
                              "result_sha256", "split_id", "dataset_fingerprint", "prediction_max_error")}
                             for r in manifest["runs"]], metrics={})
        for ai, arm in enumerate(ARMS):
            summary["metrics"][arm] = dict(
                map_seed_spearman_mean=float(consistency[ai].mean()),
                map_seed_spearman_subject_sd=float(consistency[ai].std(ddof=1)))
        write_json(output / "cached_graph_summary.json", summary)
    if args.details:
        completed = detailed_figures(args.details, figures)
        print("Complete replay scopes plotted:", completed or "none yet (see structure_summary.json)")
    print("Saved figures:", figures)


if __name__ == "__main__":
    main()
