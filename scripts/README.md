# Saved-checkpoint ATCNet structure diagnostics

These utilities analyze the existing pretrained ATCNet spatial AGFL/MHA comparison. They do not train a model or change the `agfl/` implementation. Use the existing Python environment; no additional packages are required.

`atcnet_structure_figures.py` reads saved graph arrays using NumPy, SciPy, Matplotlib and the MNE standard electrode montage. It does not import the project or PyTorch. Given the completed original compact graph export:

```bash
python scripts/atcnet_structure_figures.py \
  --cached-graphs RESULTS/report/diagnostics-compact \
  --output-dir ANALYSIS/report
```

It produces paired cohort heatmaps, a signed AGFL-minus-MHA map, scalp routing diagrams and off-diagonal seed-consistency statistics. Routing-map displays mask the diagonal without renormalizing the remaining weights. Cached cohort figures require the complete nine-subject, five-seed export. Source files remain unchanged.

`atcnet_structure_replay.py` requires the original checkpoints and native structured MAT recordings. Run it on the experiment machine, with a GPU, from the historical ATCNet checkout and recorded environment:

```bash
python scripts/atcnet_structure_replay.py \
  --session RESULTS \
  --output-dir ANALYSIS \
  --data-dir assets/atcnet/recordings \
  --seeds 0 --device cuda --max-minutes 100
```

The default is a predeclared seed-0 pilot over **all nine subjects**, for both AGFL and MHA. It captures all 56 adaptation-validation trials per checkpoint, including all four classes, and evaluates a two-hop-removal intervention on all 288 E-session trials for each AGFL checkpoint. No parameters, running statistics or classifiers are updated. All replayed original probabilities must match saved predictions. The unchanged source, package versions, dataset bytes, split IDs, checkpoint, and parameter/buffer checksums are checked and recorded.

Reissuing the same command resumes hash-verified diagnostic records; it never starts training. A time budget stops between checkpoints and lists unfinished work. All-nine-subject figures are emitted only for complete scopes; missing subjects are never omitted from a cohort. Changes to source, numerical replay code, package versions or substantive settings require a new output directory.

## Extend the completed pilot to all five seeds

Use the extension wrapper to retain the validated pilot and handle plotting-only updates without invalidating its saved numerical records:

```bash
python scripts/extend_atcnet_structure.py \
  --session RESULTS \
  --output-dir ANALYSIS \
  --data-dir assets/atcnet/recordings \
  --device cuda --max-minutes 45
```

The scope is fixed to all nine subjects, seeds 0-4, and AGFL/MHA: 90 checkpoint records. The completed pilot supplies 18 of these. The wrapper preserves the original replay script byte for byte, archives the previous plan, records a plotting-only provenance update if needed, and delegates every existing-case verification and new inference to that validated script. Checkpoint, configuration, split, data, package and numerical-code checks remain unchanged. The original run manifests are never rewritten by the wrapper. Only unfinished diagnostic cases require inference.

On completion, all figures are generated automatically. The report includes a portable `diagnostics-compact/` graph cache, the complete five-seed class/multi-hop figures, and `article_accuracy.json`, `.csv` and `.txt`. The accuracy table includes the original AGFL/MHA comparison and a separately labelled fixed-checkpoint two-hop-removal row. Seeds are averaged within subject before all nine subjects are averaged; SD is between subject means. The seed-0 pilot remains separately labelled. Plotting failures make the workflow fail visibly instead of reporting a successful job without figures.

If the time budget is reached, rerun the same wrapper command. It verifies and reuses completed records. Plot-only updates are recorded in `plotting_history.json`, with the previous plan preserved in `artifacts/plan-history/`. No training is invoked, and no packages are installed.

Plot the checkpoint diagnostics separately, without inference:

```bash
python scripts/atcnet_structure_figures.py \
  --cached-graphs ANALYSIS/report/diagnostics-compact \
  --details ANALYSIS/report \
  --output-dir ANALYSIS/report
```

Outputs are PNG/PDF figures and small arrays in `ANALYSIS/report/`. Per-trial validation graphs, labels and IDs are retained for later analysis, so many future figures will not require checkpoint replay. Full and ablated predictions and metrics are retained as well. Original experiment outputs are read-only inputs.

## What is measured

Each graph row receives information from its column electrodes. Let `A_h` be the learned routing graph of head `h`, `V_h` its input features after electrode-position encoding and adapter LayerNorm, and `W_h,k` its per-hop linear-layer weight matrix. The restored K=2 polynomial filter is

```text
U_h = alpha_h,0 V_h W_h,0^T
    + alpha_h,1 A_h V_h W_h,1^T
    + alpha_h,2 A_h^2 V_h W_h,2^T

adapter output = concat_h(U_h) W_out^T + b_out
adapted features = original features + 0.05 * adapter output
```

The superscript `T` is a matrix transpose, matching PyTorch's linear-layer convention. Heads are obtained by splitting the feature axis; the saved AGFL configuration does not learn separate Q/K/V projections. Graph powers operate along electrodes. `A_h^2` represents two-step weighted walks and can include revisiting the same electrode. It is computed **before** averaging over time, trials, heads, seeds and subjects: the square of a cohort mean would not measure the same quantity. A separate map reports two-step mass on edges with exactly zero direct weight at that time point.

Hop magnitudes include the real learned signed coefficients, per-hop feature projections and bias-free output projection. RMS is measured within each validation trial and scaled by the adapter residual scale. Each RMS is divided by the sum of the three RMS values before averaging. A zero polynomial is retained as zero branch fractions. Fractions measure relative output magnitude, not variance explained or causal importance; signed branches can reinforce or cancel.

The intervention removes **only** `alpha_h,2 A_h^2 V_h W_h,2^T`. The 0-hop and 1-hop branches, output bias, residual scale, backbone and classifier remain fixed. Zero-hop is AGFL's self-feature branch, not a no-attention experimental arm. Full and ablated predictions are evaluated on exactly the same E-session trials. The result measures reliance of the existing fitted checkpoint on its two-hop term; it is not an estimate of the accuracy a separately trained one-hop model could attain. No checkpoint, hyperparameter or displayed subject is selected using the intervention score.

Class graphs use true validation labels **after** inference. Each class contributes 14 trials per run. Class-minus-all-class contrasts share one color scale across methods/classes. Heads are averaged within each fit before comparing independently trained fits. Seeds are averaged within subject and all nine subjects receive equal weight. Consistency is defined as Spearman correlation over all 462 directed off-diagonal routing weights, averaged over the ten seed pairs within a subject and then over all nine subjects. Seeds change validation membership as well as model initialization.

The graph-analysis scope is inter-electrode routing: diagonal entries are masked in cohort, class and multi-hop routing heatmaps and omitted from scalp diagrams. The original graph arrays retain every entry for provenance, and no graph is renormalized for display. The separate 0/1/2-hop contribution and two-hop-removal intervention retain the actual full polynomial computation.

The routing maps describe the model's internal mixing weights. They are not anatomical connections, biological causation, or an explanation of individual predictions. The original pretrained-transfer and scaler provenance is inherited unchanged. The one-seed pilot is labelled separately from a five-seed cohort, and favorable and unfavorable effects are retained.

## Verification boundary

The original seed-0 pilot completed on the experiment machine with all 18 checkpoint records, exact recorded prediction matches and unchanged model-state checksums. The five-seed extension wrapper is statically checked locally; the remaining checkpoint inference and its numerical checks still require the experiment machine. No training or checkpoint inference is performed locally.
