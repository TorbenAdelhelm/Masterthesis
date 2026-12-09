# Output-targeted input regions

The **Spatial uncertainty analysis → Input influence** tab connects an output
selection to candidate regions in the full permeability domain. This is a
prospective information analysis under one declared conditional input law.
It does not recover historical observation locations or establish physical
causation. Kernels, reference RUNs and observation counts remain separate.

The [paired-quantile extension](paired_input_output_quantiles.md) adds custom
input-region selection, actual paired sample maps, neighbouring-group SD/risk
views and conditional experiments across retained aggregate-SD levels. Those
enriched pilots also save analytical input and estimated conditional output
SD maps for import back into the dashboard.

## Dashboard workflow

1. Choose a configuration and draw an output region, or use the entire output.
2. Choose the temperature reference and intensity, then **Analyze selected
   region**. Select a regional quantity such as the area above +0.1 °C.
3. Open **Input influence**. Target either **variance of selected Q** or
   **average pointwise variance at output probes**. Choose a patch grid and
   **Screen input regions**.
4. Inspect the full input-domain heatmap, output-region outline and ranking.
   Click a patch or a ranking row to inspect it. The map includes upstream
   input areas outside the central output crop.
5. Export a conditional pilot plan for the top three patches, or only the
   highlighted patch. Run the pilot separately with the frozen model assets.
   Load `confirmation_result.json` back into this tab to see estimated
   uncertainty reductions and Monte Carlo intervals.

The existing input-domain measurement planner still targets *input variance*.
It is a different objective from the output-targeted screening and pilot.

## What is screened

For each saved draw i and input patch B, define

    Z_B,i = mean of Y_i(s) for s in S_B,
    Y = log10(K / m²).

S_B contains the native cells actually sampled by the numerical input preview
inside B. The preview coordinates reproduce the original linspace-and-truncate
thumbnail convention. This is an average of sampled log-permeabilities, not a
native-cell integral, arithmetic mean of K or one borehole reading. The grid
defaults to 8 × 8 and can be changed to 4, 12 or 16 per axis.

All input preview files and prediction records are verified against source
checksums. Every draw's preview hash and sample index must match its prediction
record. All complete paired draws in the selected case are used. A missing or
incomplete paired ensemble produces an explicit error rather than an estimate
from the eight retained native inputs.

For a scalar QoI Q, the score is Pearson correlation squared:

    R²_B = Cov(Z_B,Q)² / [Var(Z_B) Var(Q)].

For a vector T_G of at most 64 deterministic output probe cells in the selected
region, the score is

    R²_B = sum_g Cov(Z_B,T_g)² /
           [Var(Z_B) sum_g Var(T_g)].

The second target is mean pointwise variance on the *listed probes*, not
Var(mean regional temperature). The full native-region mean cell variance is
also shown to assess this approximation. Reference subtraction follows the
output analysis, including per-draw regional centring when selected. The
conditional pilot keeps exactly the same probe sites and reference definition.

The table also reports five-fold held-out linear prediction R² against each
fold's training-mean predictor. It can be negative. Eighty complete-draw
bootstrap resamples give marginal 95% score intervals, rank ranges and the
frequency of selection among the top five. Entire spatial fields remain
paired in all resampling operations.

These are exploratory associations. Spatially correlated patches share
information, scores are not additive variance shares, and small linear scores
do not exclude nonlinear effects. Rank stability is not a causal probability.
The same ensemble selected and ranked the candidates; these intervals do not
correct for searching regions, quantities or configurations.

## Conditional confirmation

For each candidate *separately*, a hypothetical reading is

    z_B = mean(Y(S_B)) + epsilon,
    epsilon ~ Normal(0, tau²), independent of Y.

This describes one aggregate reading from several locations. Costs and the
number of boreholes needed to obtain it are not modelled. A future point
measurement would require a point-observation design, not a claim that this
patch score belongs to its centre cell.

Let m_D, C_D be the current Gaussian mean and covariance conditional on the
existing exact synthetic readings D. For weights w_j = 1 / |S_B|,

    mu_B = w' m_D(S_B)
    v_B  = w' C_D(S_B,S_B) w + tau²
    c_B(x) = C_D(x,S_B) w.

Draw outer future readings z_b ~ Normal(mu_B,v_B). For each, independently
generate fresh complete conditional input draws Y_D and simulated noise e,
then use the exact Gaussian update

    Y_D,z(x) = Y_D(x) + c_B(x)/v_B * [z_b - w'Y_D(S_B) - e].

This updates the whole spatial field while preserving existing exact
observations. It does not freeze an arbitrary patch or independently perturb
cells. Convert the result to positive float32 K and propagate through the
fixed LGCNN with the matching RUN pressure/source layout.
Conditioning acts on the latent Gaussian log field; saved previews and model
inputs retain the original float32 rounding. No Gaussian temperature-output
assumption is required.

The pilot estimates

    U_0 = Var(Q | D)
    U_B = E_z[Var(Q | D,z_B)]
    relative reduction = 1 - U_B / U_0.

For the probe-vector target, replace Var(Q) with mean_g Var(T_g). The default
64 baseline draws and 8 outer readings × 16 inner draws are a *pilot*, not a
high-precision design recommendation. Three candidates require 448 model
evaluations. Baseline and conditional evaluations use fresh independent
draws, independent of the screening ensemble. Negative estimated reductions
are retained. Whole baseline draws and nested reading groups/inner draws are
bootstrapped for approximate pilot intervals; these are Monte Carlo intervals,
not uncertainty in the physical model or simultaneous design-search intervals.
Increase budgets before making close ranking decisions.

Fixed ensemble-region references remain fixed at the value in the exported
plan, rather than being re-estimated for every hypothetical future reading.
Per-draw regional references are recomputed over the exact selected mask.

## Linux command

Transfer the exported plan to the Linux repository. The original completed
study and previously configured LGCNN assets must be accessible there.

```bash
python -m subsurface_uq.experiments.goal_oriented_conditioning \
  --study-dir run_output/reference_study/RUN_4 \
  --plan conditioning-plan-c06.json \
  --output-dir run_output/conditional_pilots/RUN_4/c06_area_01 \
  --model-config configs/frozen_temperature.by_reference.auto.example.yaml \
  --model-asset-root . \
  --execute
```

Use your actual study/plan paths and Linux model configuration. RUN selection
comes from the verified plan. Checkpoint, upstream-code and prepared-input
hashes must match the original study, allowing paths to be relocated. Physical
and streamline settings must also match; the current device and numerics are
recorded. Device selection uses the existing model configuration workflow.

Without `--execute`, the command validates the plan and records it without
loading the LGCNN or generating fields. The subsequent execution may reuse
that matching preparation directory. A completed output directory cannot be
overwritten. Edit the plan's `budget` to increase sample counts or set a
nonnegative `noise_sd_log10`, retaining the same target and candidate sites.
Different noise assumptions are different information scenarios.

Only the plan, reduced results, model/sampler provenance and checksums are
saved. No new full permeability or temperature ensembles are retained.
The dashboard can read a transferred result using its local file picker;
it rejects mismatched source case, region, reference, target or candidate
sites and requires the runner's matching-model verification status. Imported
local results are displayed as supplied, with provenance available in JSON.

## Resources and validation

Screening uses the all-draw numerical previews, a small target matrix and
bounded output-region scans. At most 64 output probes are read for the
pointwise target. One server worker runs at a time, and the derived cache
uses the existing size budget and integrity checks. No LGCNN evaluations
start from a dashboard action. Changed engine code, target, region, input
hashes or screening controls invalidate relevant caches.

On the saved RUN_4 Gaussian/128-observation case (500 draws), a region with
rows 200–800 and columns 240–760 gave a leading patch R² of 0.054 for area
above +0.1 °C; held-out R² was 0.050. Its top-five selection frequency was
100%, but this is still only modest linear explanatory power. Screening took
about 0.4 seconds after native regional analysis; the output-probe target took
about 0.2 seconds. These are local example timings, not general benchmarks.

The new numerical tests check exact conditional covariance and means against
Gaussian formulas, preservation of previous exact observations, noisy
aggregate readings, end-to-end output variance reduction with an analytical
surrogate, paired-draw integrity, dependence/shared information, cache
integrity, source preservation and asset relocation checks. Full LGCNN
conditional pilots have not been executed as part of this dashboard change.

Related context: [dependent-input sensitivity](https://arxiv.org/abs/1707.01334)
and [goal-oriented experimental design](https://arxiv.org/abs/2411.07532).
The equations and implemented screening definitions above specify this
workflow directly; the screening map is not a Shapley decomposition.
