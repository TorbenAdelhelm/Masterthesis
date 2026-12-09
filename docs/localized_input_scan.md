# Localized input perturbation scan

The regional dashboard now separates **Output distribution**, **Input
relationships** and **Model experiments**. The localized scan is under
**Model experiments**. Preparing a plan and viewing results never starts
LGCNN inference in the dashboard server.

## Workflow

1. Select a configuration, draw an output region or use the full output, and
   analyze it. Its reference temperature, intensity and native ROI define the
   quantities used throughout the scan.
2. Open **Model experiments**. Search the projected output region, add a
   characteristic-covariance-length halo, search the full input domain, or
   reuse a custom input rectangle from paired comparison.
3. Choose 4×4 or 8×8 patches and a pilot budget (16 common residual draws by
   default). **Prepare scan plan** verifies the input law, native geometry
   and evaluation count. Download the plan JSON.
4. Execute on the Linux machine with the matching completed study and frozen
   model assets. Transfer the small scan output folder back.
5. Select **scan_result.json** and its PNGs in the dashboard. Inspect the
   response heatmap, select a patch, and compare localized input examples,
   output mean changes, SD and cellwise exceedance probabilities. JSON alone
   provides the complete numerical ranking and scalar samples.
6. Export a 2×2 refinement of a selected completed-scan patch, or expand the
   search. Preparation of the next plan does not relabel the previous loaded
   result: its completed grid/budget remain visible.

Use a coarse full-domain or upstream check alongside a search concentrated
near the output region. Covariance length measures input structure; it is
not a cutoff for downstream thermal influence.

To vary the input variance within selected patches, use the [paired variance experiment](patch_variance.md) with the same exported plan.

## Sampling law

Let Y = log10(K/m²) conditional on the existing exact readings D have known
mean m_D and covariance C_D. For each patch B,

    Y_B = b + W_B delta,   delta ~ Normal(0,C_D),   K_B = 10**Y_B.

The first fixed background b is m_D. Optional additional backgrounds are
independent full posterior draws, fixed throughout their respective scans.
W_B is diagonal, zero outside B, and a separable raised-cosine transition
inside its edges (default 15% along each axis). The first and last native
cells on patch edges have zero perturbation. A hard boundary is available
explicitly as a diagnostic sensitivity choice.

The resulting log field is a possibly degenerate Gaussian with mean b and
covariance W_B C_D W_B. It is a controlled *different input law*, not a
conditional draw given that the entire exterior was observed. Existing exact
readings are preserved, and conversion retains positive native float32 K.
The conditional mean in physical K is not used: 10**m_D is the lognormal
conditional median.

Scores describe the LGCNN response to localized available uncertainty around
the chosen backgrounds. They depend on residual amplitude, patch area,
taper and background, and are not standardized derivatives, causal physical
attributions or additive shares of full-ensemble variance. Multiple backgrounds
help expose reference dependence and interactions; a small fixed background
set does not establish a population-wide ranking.

## Computation and scores

One native conditional residual is generated per Monte Carlo index and reused
across every patch/background. Identical residual indices provide common
random numbers when comparing locations. Seeds depend on case and draw,
not grid order, so matching cases/seeds can also support refinement and
taper comparisons. The algorithm generates a full residual once and then
applies patch windows; it does not perform a new full FFT for every patch.

The LGCNN receives a full native input for every prediction. Only the current
patch is changed and restored, and no native stochastic ensembles are saved.
The first background/reference prediction is evaluated once. For P patches,
M common draws and H fixed backgrounds, the evaluation budget is

    H * (1 + M*P).

Defaults give 257 evaluations for 4×4 and 1025 for 8×8. Additional fixed
backgrounds require H−1 additional unique posterior fields as well as the
corresponding model evaluations. Thus localization reduces generation work
and storage; it does not avoid full LGCNN inference.

The primary score is

    RMS_B = sqrt(mean_background,draw,cell_in_ROI
                 [T_B(cell) - T_background(cell)]²).

Every selected native output cell contributes. This measures both systematic
temperature changes and stochastic variation. Per-patch samples are also
saved for regional mean/minimum/maximum excess, area/fraction above intensity,
integrated excess, and within-field spatial variance/SD. The dashboard can
rank by the chosen regional QoI's RMS change, SD or exceedance probability
without running the model again. Ranking columns change with that choice;
temperature-RMS intervals and stability are labelled explicitly.

Output SD maps are sqrt(mean_background Var_draw(T | fixed background)).
They do not pool between-background mean differences. Mean-change maps
subtract the matching prediction in each background before averaging. The
first displayed input/output pair uses background 0 and residual draw 0.
Exceedance maps follow the selected temperature reference and intensity.
Per-draw regional-mean references are recomputed on the exact selected mask.

Maps use explicitly saved display indices (96 per axis by default); native
QoI/RMS reductions do not use those previews. A common scale per physical
quantity supports patch comparisons. Signed change maps are centred on zero.

Two hundred bootstrap resamples of entire residual indices give pointwise
95% RMS intervals and top-five selection frequencies. Paired patch/background
responses remain together. Backgrounds are treated as fixed, and adaptive
search/multiple comparisons are not corrected. Zero-response patches are
excluded from top-five stability counts. Small pilots do not support precise
rare-event risk estimates.

## Linux command

```bash
python -m subsurface_uq.experiments.localized_scan \
  --study-dir run_output/reference_study/RUN_4 \
  --plan localized-scan-c06.json \
  --output-dir run_output/localized_scans/RUN_4/c06_grid4 \
  --model-config configs/frozen_temperature.by_reference.auto.example.yaml \
  --model-asset-root . \
  --execute
```

Use the actual Linux study/asset paths and updated repository code. Without
`--execute`, the command validates and prepares the plan without loading model
assets. `--resume --execute` resumes the same partial output directory.
A completed scan cannot be overwritten.

The runner verifies checkpoint/code/prepared-input hashes and physical context
against the original frozen LGCNN, allowing asset relocation. The selected
device uses the existing model configuration workflow. Native references and
checkpoint files are checked before reuse; changes to model, runtime or scan
engine reject resume.

Checkpoints commit only after all patch/background evaluations of a common
draw finish. An interrupted partial draw is replayed, so actual wall-clock
evaluations can exceed the completed dataset's declared evaluation count.
Two alternating checkpoint files retain the last committed state safely.
Run one writer per output directory.

Outputs include scalar samples/rankings, provenance, a checksum ledger,
PNG maps, compressed display-grid statistics and a few native reference
predictions. No full permeability or stochastic temperature ensembles are
retained. Original study files remain read-only. Local result imports are
displayed as supplied, with case/region/reference consistency checks.

## Dashboard review

The main workflow now has three task groups instead of a single row mixing
output distributions, input associations and new experiments. Input links
retain ranking and paired-quantile subviews. The region editor folds into an
editable scope summary in the input/experiment views, preserving its open
state during edits. Existing output quantities, variances, joint cluster
events, raw exports and advanced original-study views remain available.

Selecting a configuration now synchronizes the shared case context. Selecting
the prior preserves the actual observation-layout choice for later comparison.
Original preset analyses explicitly point back to regional analysis. A stray
navigation number was removed and responsive scan/table layouts were added.

Analytical tests cover influence localization, known readings, paired draw
reuse, background-dependent variance, resume/integrity, the execution CLI and
server plan export. The real RUN_4 Gaussian/128 case produces a valid 257-call
plan with projected input rows 966–1566 and columns 1006–1526 for the example
output ROI rows 200–800/columns 240–760. Full LGCNN scans have not been run as
part of this implementation.

## Dashboard verification, 16 November 2026

Live browser inspection now covers area/measure/results, variance and SD maps,
connected regions, shared-region comparison setup, input screening, localized
plan preparation, the field library and methods. Compact layouts were checked
as well. A connected-area result can select its bounding rectangle for a fresh
analysis, and a screened input patch can directly initialize a localized scan.
The setup shows the model-evaluation budget before plan preparation.

For RUN_4 Gaussian/128, a full-domain rule Var(T) > 0.04 °C² (SD > 0.2 °C),
4-neighbour connectivity and at least 20 cells produced six eligible clusters.
The largest contains 16,776 cells (0.4194 km²). Its bounding rectangle covers
output rows [186,578), columns [186,260), 0.7252 km², including non-cluster cells.
Across all 500 fields its mean-warming quantity has SD about 0.0646 °C.
The leading 8×8 input-screening patch is p01-03 (R² 0.133; held-out R² 0.126).
This is an exploratory association, not a demonstrated causal effect.
A matching 8×8, 16-draw, one-background plan was prepared and exported without
executing predictions. Use a coarse full-domain check alongside focused scans.

A separately existing native LGCNN pilot is available locally at
`run_output/localized_scans/RUN_4_c06_B1_native_20261116`: 2×2 patches,
eight common draws and one background, 33 predictions. It concerns the different
1 km² demonstration output region used in the presentation, not the high-SD
rectangle above. It is a small response diagnostic, not a measurement-benefit
or rare-event study. Top-five frequencies are hidden for scans with five or
fewer patches because that display cannot meaningfully distinguish their ranks.
