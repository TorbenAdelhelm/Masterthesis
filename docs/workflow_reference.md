# Experiment and command reference

Run commands from the repository root. See the [quick start](../README.md) for the
PFLOTRAN runner and the 5080 paired study. This reference covers the earlier
conditional-field experiments, samplers, diagnostics and data preparation.
Dataset paths under `data/` refer to external inputs.

## Reference fields and conditional sampling

Use [`--reference-id RUN_N`](reference_selection.md) to select one source
profile **and its matching pressure/material/heat-pump inputs**. Results are
stored below the selected RUN ID. The audited complete native DaRUS cases are
RUN_0, RUN_2, RUN_3 and RUN_4; the published ZIP also contains an input-only
RUN_1. New matched-reference presets/catalog are separate from historical
three-map/fixed-RUN_2 studies.

The [borehole-only field study](workbook_study.md) reads measured workbook coordinates and conductivities directly. It selects study areas from the well locations, estimates spatial continuity from well pairs and generates conditional permeability fields. Temperature patch sensitivity accepts an independently specified pressure and heat-pump scenario. Historical RUN membership requires independently documented geographic grid geometry.

For the **Gaussian/Matérn/exponential × 64/128/256 observations ×
500 draws**, use [the compact production workflow](compact_kernel_study.md)
and `configs/controlled_field.kernels.compact.500.yaml`. It retains every native
temperature output, eight native permeability inputs per case and previews of
all samples, targeting about 30–35 GB per reference. It provides native selected
sample views, verified input regeneration and `--stage resume`.
Use `--stage all` for a fresh run; `plan` creates metadata only.
The earlier full-archive preset remains available for historical reproduction.
The compact presets automatically use CUDA when a real GPU convolution check
succeeds, otherwise CPU. Run `subsurface-uq-check-device --json` to check the
Linux environment before starting; the selected device is recorded in results.

For completed studies, the [temperature QoI analysis browser](study_browser.md)
adds distributions, paired contrasts, joint QoI behaviour, receptor and joint
risks, Monte Carlo precision diagnostics and native statistical-map previews.
The joint/spatial view adds explicit receptor–area criteria, threshold–area
risk heatmaps and event-conditioned temperature/precision maps from retained
native draws. Numerical reductions are cached for subsequent viewer rebuilds.
It exports a new viewer and CSV data without changing the frozen results or
calling the LGCNN again.

For interactive spatial questions, start the
[analysis browser](study_browser.md#interactive-spatial-analysis):
`python -m subsurface_uq.visualization.study_server --study-dir run_output/linux_import/RUN_4 --port 8766`.
Open the address printed by the server. Draw a region on the mean field, choose
a reference temperature, quantity and event limit, then inspect its distribution,
variance and exceedance probability. Connected clusters distinguish cellwise
criteria from simultaneous all-cell events. Full-domain input moments and a
prospective measurement planner are also available. The separate configuration
comparison retains the guided **Region → Configurations → Analysis** workflow.
Definitions, detailed statistics and exports remain available on demand.

The **Input influence** tab now screens full-domain input patches for
associations with the selected output QoI or pointwise variance, using all
verified paired draws and bootstrap ranking stability. Export a
[conditional pilot](output_targeted_input_influence.md) to test expected
output-variance reduction with fresh fixed-LGCNN evaluations, then inspect its
results in the dashboard. Association scores are exploratory and do not
identify causal contributions or historical measurement sites.

Switch to [Paired quantile comparison](paired_input_output_quantiles.md)
to inspect matched input/output draws at 0.50/0.75/0.99 regional input-statistic
quantiles, compare group SD and exceedance maps, or select a custom/full input
region. Separate retained-SD-level pilots export proper conditional experiments
and spatial uncertainty products without saving new full ensembles.

The **Model experiments** task group adds a
[localized input scan](localized_input_scan.md): prepare a 4×4/8×8 raster,
reuse common conditional Gaussian residuals across patches, run the frozen
model separately, and inspect response rankings and spatial effects. The
default 4×4/16-draw plan needs 257 model evaluations. Native fields outside
each tapered patch stay fixed; this is a controlled diagnostic law rather
than an additive decomposition of the original uncertainty.

The [borehole location workflow](borehole_locations.md) maps documented Munich workbook readings into every available RUN footprint. Each RUN has a table of matched records and a separate conditioning CSV of eligible measured values.

The [covariance orientation experiment](covariance_orientation.md) compares isotropic, flow-aligned and transverse correlations at fixed prior moments. It scores spatially withheld boreholes and propagates all-well conditional fields through the frozen temperature model.

The [patch variance experiment](patch_variance.md) compares paired uncertainty levels on selected input patches and fits the native temperature variance response. It exports centered variance, mean shifts and registered reference streamline overlays.

This repository contains the thesis-specific forward uncertainty-quantification
(UQ) framework around deterministic groundwater heat-plume surrogate models.
The current scientific baseline focuses on uncertainty in the permeability
field while pressure and heat-pump locations are held fixed.

The main [controlled conditional-field benchmark](controlled_field_benchmark.md)
draws independent hidden permeability truths from a declared log-Gaussian law,
reveals nested exact synthetic boreholes, and propagates conditional fields
through the frozen LGCNN. Ranks, coverage, CRPS and measurement-density summaries
are evaluated across independent hidden truths. The earlier laws are
[documented structural profiles derived from RUN 1/2/3](structural_profiles.md),
with fitted log means, total heterogeneity and anisotropic correlation scales.
They describe synthetic processed-map structures; geological probabilities
remain unspecified. Those historical configurations are
`configs/controlled_field.profiles.pilot.yaml` and
`configs/controlled_field.profiles.main.yaml`.
The [completed profile-sensitivity pilot](structural_profile_results.md)
contains 204 actual LGCNN evaluations, independent audits and retained MC
checks. Profile choice materially changes absolute temperature uncertainty;
32 balanced readings reduce estimated temperature variance by 22–29% in this
reduced experiment. The larger 7728-evaluation profile matrix is planned and
densely validated; its LGCNN propagation has not run.
The [complete spatial density study](conditional_density_visual_results.md)
adds eight actual input/output pairs at each of 32/64/128/256/512 observations
for one RUN 2 structural truth. It provides every field, signed reference-error
maps, ensemble deviations, shared/detail scales and native arrays, with an
offline gallery and per-count PNG atlases.
The earlier [82-evaluation illustrative pilot](controlled_field_results.md)
and its larger matrix remain historical execution evidence.

The [RUN-based withheld reconstruction challenge](measurement_density_results.md)
is the separate realism test. Its failed assessment remains evidence about the
tested reconstruction model, independent of controlled benchmark results.
The [real-measurement model assessment](measurement_model_validation.md)
separately tests conductivity predictions with frozen spatial blocks and buffers.
The current regional fit fails its declared coverage/usefulness checks; an
exploratory diagnostic suggests modest interpolation gains close to observations.
This does not yet validate a geological 5 m input law for the LGCNN.
The [reference-centered lognormal scenario family](reference_field_uncertainty.md)
and earlier measurement-kriging workflows remain available as historical
comparisons with unchanged command defaults for reproducibility.

The [permeability input previews](reference_field_previews.md) export selected
generated fields beside their fixed reference, with PNG agreement maps and optional
native arrays; completed-pilot inputs are verified against their model-query hashes.

The [training-support and generation workflow](geostatistical_generation_workflow.md)
reports descriptive field statistics and reference-relative spatial diagnostics.
Global histogram targets are optional diagnostic assumptions, enabled explicitly;
they do not change the generated fields or filter samples.

The [reference-field validation report](reference_field_diagnostics.md)
checks all supplied fields against their fixed reference and the actual retained
residual law. It exports distribution, correlation and spectral PNGs, empirical
realization envelopes, native-cell moment/covariance checks and a review report.

The [reduced native-grid pilot](reference_pilot.md) prepares actual RUN arrays
and a fixed real-K setup before the full scenario matrix is attempted.

The [kernel comparison study](reference_kernel_study.md) prepares 27 separate
RUN/kernel/range assumptions, resumes input diagnostics and compares an explicit
shortlist with nominal outputs from the frozen LGCNN. Gaussian, Matérn-3/2 and
exponential kernels share declared effective ranges; none is treated as calibrated truth.

The [matched fitted-kernel selection](matched_kernel_selection.md) compares
GSTools-fitted radial laws on the native grid, checks numerical covariance
accuracy, and screens every kernel family through the fixed LGCNN context.

The [conditional reference generator](reference_conditioning.md) draws
synthetic observation locations under explicit spatial priors, conditions the
native Gaussian field, and separates fixed-design uncertainty from variation
across location designs. Real borehole-to-RUN georeferencing is not inferred.

The [conditional temperature/density study](conditioning_temperature.md)
propagates nested measurement budgets through the frozen LGCNN with direct FFT
Monte Carlo. It reports per-design temperature uncertainty, initial exceedance/
severity/area metrics and paired density comparisons. Start with the reduced
72-field pilot; references remain separate and no RQ5 information-value ranking
or training-support certificate is implied.

The [native permeability-deviation study](conditioning_deviation.md) compares
reference error and differences between samples at 0/1/4/16/32 measurements,
with paired full-resolution draws, exact GP expectations and shared-scale PNGs.

The [covariance-only reconstruction benchmark](covariance_reconstruction.md)
selects synthetic sites without inspecting reference values or the full mean.
Ordinary kriging estimates an unknown mean from revealed readings and reports
stochastic error versus count, separately from uncertainty around its prediction.

The [RUN realism measurement-density workflow](measurement_density.md) can propagate
native sparse reconstructions through the frozen LGCNN. Its validation configuration
reserves spatial test blocks, selects a covariance from the smallest revealed
reading set, and checks uncertainty against withheld reconstruction error before
propagation. It compares nested counts and repeated broad/clustered layouts.
The original full-reference-informed configuration remains a labelled benchmark.
The [completed withheld assessment](measurement_density_results.md) meets
its exploratory adequacy checks in 15 of 54 cases and therefore defers temperature
propagation from these selected laws.

The implementation is designed around interchangeable components:

```text
PermeabilitySampler
        -> TemperatureSurrogate
        -> MonteCarloRunner
        -> TemperatureAccumulator(s)
             |- field statistics
             |- exceedance probabilities
             `- future QoIs
```

The original `Heat-Plume-Prediction` release25 implementation remains the
external deterministic reference, and `VampireMan` / the PFLOTRAN generation
repository remain external data-generation references. Scientific data, model
checkpoints and generated outputs are intentionally not committed.

## Documentation

The mathematical definition of the current pipeline is documented in
[`docs/methodology.md`](methodology.md), including the LGCNN composition,
Monte Carlo estimators, streaming Welford statistics, exceedance probabilities,
the historical Perlin transformation, release25 normalization and output
alignment.

Runtime/data details are in
[`docs/release25_darus.md`](release25_darus.md), the synthetic Perlin
baseline is documented in
[`docs/release25_perlin_uq.md`](release25_perlin_uq.md), and calibration/
generation of realistic conditioned permeability fields is documented in
[`docs/realistic_permeability_generator.md`](realistic_permeability_generator.md).

## Installation

Core package:

```bash
python -m pip install -e .
```

For the realistic DaRUS/geostatistical permeability workflow:

```bash
python -m pip install -e ".[geostat]"
```

The historical Perlin baseline is optional and uses the legacy C-extension
package `noise`:

```bash
python -m pip install -e ".[perlin]"
```

Keeping `noise` out of the core/geostat dependencies is intentional. On
Windows, especially with newer Python versions, `noise` may otherwise require
a locally configured MSVC + Windows SDK toolchain (for headers such as
`io.h`). The DaRUS calibration, KL/GRF, GSTools and radial-exponential
workflows do not require `noise`.

For the complete Linux CI test environment:

```bash
python -m pip install -e ".[test,perlin]"
python -m pytest
```

## Deterministic release25 integration

The real pretrained LGCNN execution path is

```text
physical p,k,i
      -> pretrained CNN1 / Step 1
      -> physical vx,vy
      -> original release25 Step-2 streamline solver
      -> [i,vx,vy,s,k,s_outer]
      -> pretrained CNN3 / Step 3
      -> physical temperature
```

A deterministic smoke run is:

```bash
python -m subsurface_uq.experiments.release25_empirical \
  --release25-repo external/release25-repo/Heat-Plume-Prediction \
  --cnn1-dir models/LGCNN_step1_randomK \
  --cnn2-dir models/LGCNN_step3_randomK \
  --prepared-pki-dir data/prepared_pki \
  --fixed-run-id RUN_1 \
  --device cpu \
  --output run_output/release25_single.npz
```

`--cnn2-dir` is retained as a backwards-compatible CLI name. It denotes the
**second CNN in the LGCNN, i.e. Step 3 / CNN3**.

For a one-sample deterministic diagnostic, the experiment automatically uses
`ddof=0`. For a real Monte Carlo ensemble the default is `ddof=1`; the code does
not report a one-sample sample variance as zero because that estimator is
undefined for `N=1, ddof=1`.

## Empirical Monte Carlo baseline

Existing permeability fields can be propagated while pressure and heat-pump
locations stay fixed to one prepared run:

```bash
python -m subsurface_uq.experiments.release25_empirical \
  --release25-repo external/release25-repo/Heat-Plume-Prediction \
  --cnn1-dir models/LGCNN_step1_randomK \
  --cnn2-dir models/LGCNN_step3_randomK \
  --prepared-pki-dir data/prepared_pki \
  --fixed-run-id RUN_1 \
  --permeability-run-ids RUN_1,RUN_2,RUN_4 \
  --device cpu \
  --output run_output/release25_empirical_mc.npz
```

Alternatively, `--ensemble-file` accepts an `[N,H,W]` permeability array/tensor
stored as `.npy`, `.npz`, `.pt`, or `.pth`.

## Historical Perlin forward UQ

`Release25PerlinPermeabilitySampler` reproduces the historical `perlin_v2`
spatial formula used for the released random-permeability data. For raw Perlin
field `P(x)`,

$$
U(x)=\frac{P(x)-\min P}{\max P-\min P},
$$

and the permeability is generated in base-10 logarithmic space,

$$
K(x)=10^{\log_{10}k_{\min}
+U(x)(\log_{10}k_{\max}-\log_{10}k_{\min})}.
$$

The released synthetic defaults are a `2560 x 2560` grid, `(18,18)` Perlin
frequency and permeability range
`1.0193679918450561e-11 ... 5.09683995922528e-09 m^2`.

A five-sample end-to-end smoke run is:

```bash
python -m subsurface_uq.experiments.legacy.release25_perlin \
  --release25-repo external/release25-repo/Heat-Plume-Prediction \
  --cnn1-dir models/LGCNN_step1_randomK \
  --cnn2-dir models/LGCNN_step3_randomK \
  --prepared-pki-dir data/prepared_pki \
  --fixed-run-id RUN_1 \
  --n-samples 5 \
  --seed 2907 \
  --device cpu \
  --output run_output/release25_perlin_mc_5.npz \
  --plots-dir run_output/release25_perlin_mc_5_plots
```

The exact initial groundwater temperature in the historical synthetic PFLOTRAN
setup is **10.6 °C** and the injection temperature is `15.6 °C`. Therefore the
Perlin baseline defines

$$
\Delta T = T-10.6\ ^\circ\mathrm C
$$

and by default accumulates the empirical spatial probabilities

$$
\widehat P_\tau(x)=\frac1N\sum_{m=1}^N
\mathbf 1[\Delta T^{(m)}(x)\ge\tau]
$$

for `tau=0.1 °C` and `1.0 °C`. Background and thresholds are configurable.
These statistics are accumulated online; `--store-all` is only needed if the
individual temperature realizations are required.

## Perlin PCE proof of concept

The coordinate-aware PCE experiment uses the same release25 asset paths as the
Perlin Monte Carlo command. It fits on a Latin-hypercube design and validates
against a separate expensive LGCNN ensemble:

```bash
python -m subsurface_uq.experiments.legacy.release25_perlin_pce \
  --release25-repo external/release25-repo/Heat-Plume-Prediction \
  --cnn1-dir models/LGCNN_step1_randomK \
  --cnn2-dir models/LGCNN_step3_randomK \
  --prepared-pki-dir data/prepared_pki \
  --fixed-run-id RUN_1 \
  --degree 4 \
  --n-train 60 \
  --n-validation 100 \
  --train-seed 2907 \
  --validation-seed 2908 \
  --device cpu \
  --output run_output/release25_perlin_pce_d4_n60.npz
```

The output contains the training and validation coordinates and QoIs, PCE
coefficients, held-out predictions, diagnostics and reproducibility metadata.
See [`docs/perlin_pce_proof_of_concept.md`](perlin_pce_proof_of_concept.md)
for the mathematical definition and the important Perlin-offset smoothness
caveat.

## Realistic conditioned permeability fields

Real permeability ensembles can be used to calibrate log10-permeability
covariance parameters before drawing synthetic boreholes and conditional fields.
The workflow compares separable Matérn-3/2, separable exponential, and radial
anisotropic exponential covariance models. The first two reuse the explicit KL
coordinate path; the radial model uses GSTools conditioned random fields for
scalable Monte Carlo generation.

```bash
python -m subsurface_uq.experiments.legacy.realistic_permeability calibrate \
  --fields data/real_k.npy \
  --cell-size-m 5 \
  --spatial-stride 4 \
  --output run_output/realistic_k/calibration.yaml
```

See `docs/realistic_permeability_generator.md` for the held-out synthetic
borehole experiment and the distinction between separable and radial
exponential covariance. The recommended pre-RQ2 inspection is the
`evaluate` subcommand, which performs leave-one-out calibration and compares
all three covariance candidates with the same exact full-covariance simple
kriging posterior (no KL truncation and no Monte Carlo sampling), then writes
variogram fits, fitted length scales, and held-out conditional reconstructions.

## Exact geospatial mapping for real LGCNN domains

Before evaluating measurement-conditioned stochastic fields on the release25
5 m grid, infer the projected Munich origin and raw-array orientation of the
chosen DaRUS real-permeability run:

```bash
python -m subsurface_uq.experiments.legacy.realistic_permeability georeference-domain \
  --raw-dataset data/dataset_100hp_giant_real_fixP0_0025 \
  --run RUN_1 \
  --reference-grid "C:/path/to/3D_K_Field_Munich_K_P10_P50_P90.csv" \
  --reference-column K_P50 \
  --reference-z-mode top \
  --require-validated \
  --plots-dir run_output/realistic_k/georeference_plots \
  --output run_output/realistic_k/georeference_RUN_1.yaml
```

The matcher tests PFLOTRAN-array axis/flip conventions, searches the 100 m
reference model in log space, refines the crop at 5 m resolution and writes an
explicit cell-centre/domain-edge manifest. See
`docs/realistic_permeability_generator.md` for validation thresholds and
alternative vertical reference-surface modes.

## Multi-run georeference sweep

When a single Munich-reference match is weak, run the predefined nine-way
diagnostic sweep instead of lowering the thresholds:

```bash
python -m subsurface_uq.experiments.legacy.realistic_permeability georeference-sweep \
  --raw-dataset data/dataset_100hp_giant_real_fixP0_0025 \
  --runs RUN_1 RUN_2 RUN_3 \
  --reference-grid "C:/path/to/3D_K_Field_Munich_K_P10_P50_P90.csv" \
  --output-dir run_output/realistic_k/georeference_sweep
```

It evaluates `K_P10/K_P50/K_P90 x top/bottom/log_geomean`, writes one
comparison CSV, and explicitly reports whether any reference representation is
individually valid for every run and cross-run consistent in orientation and
unit shift. See `docs/realistic_permeability_generator.md` for the decision
rule.

## Legacy measurement-conditioned comparison workflow

This comparison path keeps its original command defaults for reproducibility.
The primary input architecture is the reference-centered scenario family linked
above; fitting reference texture does not identify its residual uncertainty law.

The measurement permeability workflow distinguishes the **three complete
real-permeability fields used to train the frozen LGCNN** from the much larger
set of overlapping patches that the CNN actually saw during optimization.
The real-permeability **training data** are published as
[DaRUS-5065](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-5065).
The separate DaRUS-5082 dataset contains the pretrained real-`k` LGCNN model
artifacts. DaRUS-5065 contains the raw 4+1 PFLOTRAN simulations; the publication
documents that three of the four standard 12.8 km fields were used for training
and one for validation.
For both real-`k` LGCNN steps the selected cutout hyperparameters are
`box_length=1280` cells and `skip_per_dir=8` cells.

The three complete training fields are **not** a pooled geological prior.
Their overlapping cutouts are also not treated as tens of thousands of
independent geological realizations. In this legacy workflow, the real Munich
measurements define the geostatistical mean/covariance model; DaRUS-5065 is used
to test whether those generated inputs remain inside the spatial/statistical
support seen by the frozen LGCNN.

Calibrate the DaRUS-5065 training-field support descriptors on exactly the three
training runs:

```bash
python -m subsurface_uq.experiments.legacy.realistic_permeability calibrate \
  --fields data/dataset_100hp_giant_real_fixP0_0025 \
  --runs <TRAIN_RUN_A> <TRAIN_RUN_B> <TRAIN_RUN_C> \
  --cell-size-m 5 \
  --spatial-stride 4 \
  --output run_output/realistic_k/training_calibration.yaml
```

The exact three `RUN_*` names must come from the pretrained-model metadata /
training command. They are intentionally not inferred from directory order.

First run `measurement-evaluate` so the real Munich observations define
directional variograms, structured variance, nugget and covariance length scales.
Then generate the conditional field ensemble:

```bash
python -m subsurface_uq.experiments.legacy.realistic_permeability new-domain-generate \
  --measurements "C:/path/to/kf_werte_190201.xlsx" \
  --reference-grid "C:/path/to/3D_K_Field_Munich_K_P10_P50_P90.csv" \
  --training-fields data/dataset_100hp_giant_real_fixP0_0025 \
  --training-runs <TRAIN_RUN_A> <TRAIN_RUN_B> <TRAIN_RUN_C> \
  --training-calibration run_output/realistic_k/training_calibration.yaml \
  --measurement-calibration run_output/realistic_k/measurements/measurement_calibration.yaml \
  --training-info-yaml <PATH_TO_DARUS_5082_INFO_YAML> \
  --input-law measurement-kriging \
  --energy-threshold 0.95 \
  --n-samples 8 \
  --output-dir run_output/realistic_k/new_domain
```

When `--model` is omitted, the best Matérn-3/2 or exponential candidate by
measurement spatial-block-CV RMSE is used. A CLI model choice is only needed for
an explicit sensitivity comparison.

Patch support is evaluated at the published `1280 x 1280` / skip-8 geometry.
For tractability, a deterministic subset of that highly correlated patch
population is used to compute log-permeability marginal, gradient and local
correlation descriptors for both training and generated fields. Full-field
statistics remain secondary diagnostics.

This comparison law uses measurement-derived simple kriging represented in a
finite KL basis. The measurement workflow estimates the mean, structured
variance, nugget and directional correlation lengths in `log10(K_h)`; conversion
to intrinsic permeability adds a constant log shift and therefore leaves the
covariance structure unchanged. The legacy comparison map is

```text
real Munich measurements
  -> measurement variogram + spatial block CV
  -> log10(k) Gaussian/KL prior
  -> continuous-point conditioning on the same measurements
  -> eta ~ N(0,I)
  -> conditional log10(k) field
  -> K
```

Thus MC, randomized QMC and Hermite PCE still use explicit iid Gaussian
coordinates. DaRUS-5065 fields are used as **surrogate-support/fidelity
references**, not to override the site-specific measurement covariance. The
previous `normal-score-copula` and `legacy-lognormal` laws remain available as
explicit training-derived sensitivity alternatives.

The output `stochastic_input_model.yaml` remains the reusable stochastic-law
artifact. It now stores both the primary patch-support reference and the
secondary full-field reference, together with the optional release25
normalization metadata. Point RQ1 at it with `grf.input_model`; do not duplicate
the GRF parameters manually.

When `--save-samples` is enabled (the default), every realization keeps a
lossless float32 `.npy` file and two visual products. The simple field PNG uses a shared robust `log10(K [m^2])` scale spanning the
envelope of the training q01--q99 and measurement q01--q99 ranges.
Each `samples/comparisons/sample_XXXX_measurement_overlay.png` overlays the
original measured intrinsic-permeability values directly on the generated
raster using **exactly the same log10(k) color scale**. The companion
`sample_XXXX_comparison.png` shows the generated realization, the
measurement-derived kriging reference, the closest DaRUS-5065 training field and
the generated-minus-reference residual. The generator also reports conditioning
errors at the measurements plus marginal Wasserstein/quantile errors and
directional variogram mismatch against the training ensemble.

## Real Munich measurement calibration

The preferred realistic-permeability calibration path can now use the actual
Munich hydraulic-conductivity measurements together with the active XY footprint
of the 3-D reference field. The workflow keeps the original continuous
measurement coordinates, fits directional irregular-point variograms in
`log10(K_h)` with a fitted nugget and pair-count weighting, compares
covariance families with spatial block cross-validation, runs an upper-tail
robustness check, and conditions the selected model on all accepted real
observations.

```bash
python -m subsurface_uq.experiments.legacy.realistic_permeability measurement-evaluate \
  --measurements "data/Messdaten/kf-Werte München/kf_werte_190201.xlsx" \
  --reference-grid "data/Messdaten/kf-Werte München/kf-Werte-3D Modell/3D_K_Field_Munich_K_P10_P50_P90.csv" \
  --output-dir run_output/realistic_k/measurements
```

See `docs/realistic_permeability_generator.md` for the exact filtering,
spatial-CV metrics, hydraulic-conductivity/intrinsic-permeability distinction,
and the follow-up `measurement-condition` command.

## Monte Carlo statistics and extensible QoIs

For propagated temperature fields `T^(m)(x)`, the core computes

$$
\hat\mu_T(x)=\frac1N\sum_{m=1}^N T^{(m)}(x)
$$

and

$$
\hat\sigma_T^2(x)=\frac1{N-d}\sum_{m=1}^N
(T^{(m)}(x)-\hat\mu_T(x))^2,
$$

where `d` is `ddof`. Mean, variance, standard deviation and extrema are updated
with a streaming batch-merge form of Welford's algorithm.

Additional quantities of interest use the `TemperatureAccumulator` interface.
An accumulator receives temperature batches through `update(...)` and returns
its final result through `finalize()`. This keeps future monitoring-point,
plume-length, plume-area or other QoIs out of the propagation core.

## Monte Carlo/UQ visualization

A Perlin run with `--plots-dir` creates physical-space maps of:

- mean temperature;
- standard deviation;
- sample range `max-min`;
- mean temperature with standard-deviation contours;
- mean `Delta T`;
- one exceedance-probability map per threshold.

Existing MC archives can be plotted without rerunning the surrogate:

```bash
python -m subsurface_uq.visualization.cli \
  --input run_output/release25_perlin_mc_5.npz \
  --output-dir run_output/release25_perlin_mc_5_plots
```

For older archives that do not store a background temperature, use
`--background-temperature 10.6` for the historical synthetic dataset.

## Deterministic diagnostics and temperature validation

The empirical release25 runner can additionally create velocity, streamline and
temperature diagnostic plots with `--plots-dir`.

A physical prediction can be compared against a prepared reference-temperature
label with:

```bash
python -m subsurface_uq.validation.cli \
  --prediction run_output/release25_single.npz \
  --reference-dir data/prepared_pki_temperature \
  --run-id RUN_1 \
  --output run_output/release25_RUN_1_validation.npz \
  --plots-dir run_output/release25_RUN_1_plots
```

The validation layer reverse-normalizes the reference, center-crops the larger
reference to the valid-convolution prediction shape when requested, and reports
MAE, MSE, RMSE, maximum absolute error, bias and spatial error diagnostics.
Optional overlays regenerate the release25 central streamline feature and
heat-pump locations.

## Reproducibility

New Monte Carlo results use a versioned NPZ schema and write the same run
metadata to a neighboring `.metadata.json` sidecar. Release25 experiment runs
record, where available, the realized sample count, variance `ddof`, sampler
parameters, fixed run, Git SHAs, SHA-256 hashes of the two model checkpoints,
Python/platform and dependency versions, release25 settings, and historical
Perlin generator provenance.

The historical Perlin formula is tested against an independent transcription of
the original generator. The historical generator itself did not effectively use
the DaRUS `seed_id` because its NumPy seeding line was commented out; the thesis
sampler makes the seed explicit for reproducible *new* UQ experiments and does
not claim bitwise recovery of the original training fields.

## Validation of the original baseline

CI uses lightweight fixtures and tests sampler behavior, batch-invariant Monte
Carlo statistics, custom accumulator extensibility, historical Perlin formula,
result metadata, UQ plotting, release25 normalization/model reconstruction,
three-stage adapter execution and temperature validation utilities.

The actual released DaRUS models/data have also been exercised locally with a
real deterministic RUN_1 prediction and prepared reference comparison. This is
not yet the stronger claim of numerical equivalence to a separately executed
original release25 runtime; that remains a distinct validation step.


## Diagnostics from saved ensembles

The [saved-ensemble diagnostics](ensemble_diagnostics.md) add nonlinear
RBF-HSIC input-region screening and split-calibrated simultaneous spatial
temperature bands, including held-out whole-field coverage and excursion
envelopes. The portable HTML report uses existing paired samples and makes no
LGCNN calls. It keeps raw temperature, output spread, association and coverage
distinct, and reports when a full-grid band is too wide to be useful.

## Quantile-forest interval model

The [quantile-forest workflow](quantile_forest_uq.md) fits a quantile regression
forest from coarse permeability patch means to one regional temperature quantity
of a saved ensemble and checks its prediction intervals on held-out draws with
the accuracy plot and G statistic. It makes no LGCNN calls.

## Historical temperature recovery

The [historical field-matching study](gradual_field_matching.md) traces borehole-conditioned fields toward the corresponding RUN map and measures which permeability differences still reproduce the archived temperature within a chosen tolerance.

The [paired LGCNN comparison](random_k_checkpoint_comparison.md) uses DaRUS-5082 (real permeability) and DaRUS-5080 (synthetic permeability). Both receive the same pressure, permeability and heat-pump mask and use the same numerical streamline solver. Their network sizes and output footprints differ. The comparison scores their common physical cells.

The [model and data audit](model_data_consistency.md) records the checkpoint and PFLOTRAN checks, including past experiments.

## Output-field approximation and rare-event sampling

The [held-out output-law and importance-sampling benchmark](output_representation_and_rare_events.md) provides reusable commands, scientific figures and scope limits. The regional Gaussian approximation is evaluated against held-out native fields. A separate native LGCNN importance-sampling runner preserves the full conditional input law and retains scalar results only. Its local figures currently use an exact Gaussian reference; the native tail pilot remains unexecuted.
