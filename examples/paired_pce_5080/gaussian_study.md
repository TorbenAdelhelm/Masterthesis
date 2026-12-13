# Gaussian permeability scenarios for frozen LGCNN 5080

Quantify the response to uncertain permeability at the registered two-pump site.
The pressure, injection cells, prediction time (27.5 years) and both network
checkpoints stay fixed. This command runs inference only. It needs no PFLOTRAN
installation, existing KL predictions, Perlin extension or latent-model fit.

Keep the original `study.json` and raw `draws/` chunks for the optional
[stage-wise replay](stage_uq.md). It verifies paired inputs and temperatures
while measuring velocity, streamline and temperature uncertainty.

## Linux

Run from the repository root with the existing Python 3.10+ environment active.
The dependencies are those in `pyproject.toml` plus h5py for the shared site helpers.
On a fresh environment install the CUDA-enabled build of PyTorch appropriate to
the machine first, then `python -m pip install -e . h5py`.

The private assets are ignored by Git. If they already reside under the repository
root, omit `--asset-root`. Otherwise, place the separate input archive beside the
repository README and extract it once.

~~~bash
python -m zipfile -e Gaussian_5080_assets.zip run_output/gaussian-assets
~~~

First run the short end-to-end check. Use a fresh destination for different settings.

~~~bash
python -u examples/paired_pce_5080/gaussian_study.py \
  --asset-root run_output/gaussian-assets --device auto \
  --lengths-m 250 --directions isotropic --draws 10 \
  --out run_output/gaussian-smoke
~~~

The full command evaluates 7 lengths × 3 orientations × 1,000 draws.
Allow about 10 GB of free disk space for the default sweep and several GB of RAM.
Runtime depends on both CPU and GPU speed.

~~~bash
python -u examples/paired_pce_5080/gaussian_study.py \
  --asset-root run_output/gaussian-assets --device auto \
  --draws 1000 --out run_output/gaussian_5080
~~~

- `auto` tries an actual float32 convolution on the first visible CUDA device.
  If that test fails, the runner prints the reason and uses CPU. Use `--device cuda`
  to require CUDA, `--device cuda:1` for the second visible GPU, or `--device cpu`.
  Both CNNs use the selected device. The streamline solver, sampling and statistics
  run on CPU. An inference failure stops the study and preserves completed chunks.
- Repeating the same command resumes the run. Ten draws form one atomic chunk.
  Use one process per output directory. Changing the settings, recorded device,
  inference code or asset hashes requires a separate directory. A case and index
  have stable random streams across subset runs. Default seed is 508013.
- Change `--directions isotropic along across`, `--lengths-m 100 250 500`,
  `--ratio 3`, `--threads 4`, `--seed` or `--draws` as needed. For 2,000 draws,
  allow roughly twice the storage. The precise historical length is 6337.862918938007 m.

### Extending the domain

Use a larger grid when estimating plume extent. Keep the 5 m spacing, the
upstream margin, the 55 observations and both pump locations fixed. Extra rows
extend downstream. Extra columns extend equally on each side. The original
80 × 64 pump window stays at the same physical location.

| Input rows × columns | Temperature rows × columns | Downstream reach from pump 2 | Paired fields for 21,000 draws¹ |
|---|---|---|---|
| 576 × 544 (default) | 243 × 211 | 550 m | 8.6 GB |
| 1088 × 800 | 755 × 467 | 3,110 m | 59.2 GB |
| 1344 × 800 | 1011 × 467 | 4,390 m | 79.3 GB |

¹ Decimal GB for the two float32 arrays before compression. Allow additional
space for maps, reports and temporary files. Reach is measured to the last
output cell centre. The runner accepts multiples of 32 within the registered
pressure map (576–1568 rows and 544–2560 columns).

For a paired comparison, generate the same permeability realization on the
largest grid for each draw and take aligned crops for inference. Use identical
sampling dimensions, seeds, cases, assets and software for all three runs.
The same seed alone is insufficient because changing the sampling grid changes
the covariance factorization. Run each size in a separate output directory.

~~~bash
for shape in "576 544" "1088 800" "1344 800"; do
  read -r rows cols <<< "$shape"
  python -u examples/paired_pce_5080/gaussian_study.py \
    --asset-root run_output/gaussian-assets --device auto \
    --shape "$rows" "$cols" --sample-shape 1344 800 \
    --lengths-m 250 --directions isotropic --draws 128 \
    --out "run_output/extent-${rows}x${cols}" || break
done
~~~

For a single grid, omit `--sample-shape` to sample directly on the input grid.
The selected sampling grid must contain the entire input. Use fresh destinations
when switching from an earlier code version. Resume old jobs with their original code.

Compare `full_area_mean_m2`, `full_edge_probability` and the common-window
statistics in each `comparison.csv`. The output on the overlap can change when
streamlines see a longer domain. Low edge contact alone does not establish
convergence. Use the raw draw directories on the same machine to quantify both
effects. The smaller grid comes first.

~~~bash
python examples/paired_pce_5080/compare_domains.py \
  run_output/extent-1088x800 run_output/extent-1344x800 > run_output/paired-areas.csv
~~~

The comparison checks study settings, draw indices, sampling hashes, log weights
and the shared permeability values. It reports the weighted mean area change
(larger minus smaller), its paired Monte Carlo standard error and two terms
that sum to the change. `outside_m2` counts newly covered area above the threshold.
`overlap_change_m2` measures the signed difference on the original output footprint.
Temperature RMSE is given for both the overlap and the 80 × 64 pump window.

### Input comparison without running 5080

~~~bash
python -u examples/paired_pce_5080/gaussian_study.py \
  --asset-root run_output/gaussian-assets --screen-only --draws 128
~~~

This evaluates just the pump window of the same conditional draws. It writes
`run_output/gaussian_screen/screen.csv` with 19 descriptors per case. The reference
is 1,280 nonoverlapping 80 × 64 patches of the archived **Perlin RUN_1** input.
It is a spatial reference from one field. Patches can be dependent. No target
temperatures enter this comparison. Agreement with a few descriptors does not
establish training coverage, geological plausibility or physical calibration.

Compare log₁₀ permeability levels, within-patch spread, directional gradient RMS,
lag-one correlation and directional semivariance at 5, 25, 50, 100 and 200 m.
Semivariance is half the mean squared log₁₀ difference at each lag. Rows run
along the regional pressure gradient, columns across it. Each row gives the
reference and weighted simulated 5th, 50th and 95th percentiles and the simulated
mass outside the reference central 90%. No field is rejected on this basis.
The 250 m isotropic case runs first because it resembles RUN_1 in
short-range spatial variation in the initial screen. Check the marginal levels too.

## Assumptions for expert review

For each scenario the latent correlation is
`exp(-0.5*((dr/ell_row)^2 + (dc/ell_col)^2))` with distances in metres.
The length is the distance at which axial correlation is exp(−1/2).
At each geometric mean length L of 50, 100, 250, 500, 1000, 2500 and about
6338 m the isotropic case uses (L, L). Along-flow elongation uses
(L√r, L/√r) and across-flow elongation reverses the pair. The exploratory
axis ratio r = 3 preserves the product of the lengths. Short scales explore
local variation, long scales explore regional continuity. These smooth Gaussian
fields do not explicitly represent channels, faults or stratigraphic boundaries.
The scenarios carry no assigned probabilities. Report them separately.

The [bounded observation model](conditional_kl.md#sampling-model) is unchanged.
The Gaussian proposal conditions on 55 registered well readings including exterior
wells. Pivoted Cholesky on each union of grid and well coordinates controls the
covariance error separately for every length and direction. Conditional simulation
updates the coefficients with the observed minus simulated noisy well values.
A likelihood ratio corrects the linear observation equation to the bounded one
at those same latent wells. No fixed ten-mode reduction or clipping to the CNN
normalization range is applied. The comparison reports fractions outside the
two checkpoints' normalization ranges separately. Values near zero alone cannot
guarantee that the spatial structure matches the trained network's inputs.

### Geometry and results

The default parent has 576 × 544 cells of 5 m, with pumps at (278,272) and (298,272).
Every prediction starts at parent (166,166) and omits the last 167 rows and
columns. The original 80 × 64 window starts at (270,240) on the default input.
Widening shifts both pump and window column indices by half the added width.
`study.json` records the grid origins and pump coordinates. All indices are zero-based. Area counts
**all** cells strictly above 11.1 or 11.6 °C within the stated window (25 m² each).
A separate flag records whether a four-connected region above the threshold
includes a pump and touches any window edge. Even the full output can truncate
the plume. Report window-specific areas and peaks, especially when this flag is common.

- `comparison.csv` updates after each case. Each threshold has one row per scenario.
  Inspect effective sample size, largest normalized weight, normalization excursions,
  PCA, peak and area quantiles, boundary contacts and Monte Carlo standard errors.
  ESS below half the sample count triggers a heuristic warning. Good ESS alone
  does not establish convergence of a rare event.
- `review.zip` collects `study.json`, `comparison.csv`, `overview.png` and the
  following per-case results. The raw draw chunks stay on the compute machine.
- `maps.npz` contains weighted full-window temperature mean, variance, SD, pointwise
  quantiles and exceedance probabilities. Original-window log₁₀ k correlation
  maps use full-window peak, area above 11.1 °C and area above 11.6 °C in that order.
  Marginal correlations include shared spatial variation. They cannot establish
  a causal effect of a cell.
- `samples.npz` stores weights, peak, area and boundary indicators for both windows.
  `summary.json` includes the numbers of spatial components explaining 95% and 99%
  of the original-window variation. `roi_convergence.csv` tracks nested prefixes.
  The 14,000 m² event concerns the original window, the 14 °C peak the full output.
- `input_comparison.csv` repeats the input diagnostics on the actual propagation
  ensemble. `responses.csv` gives five-fold out-of-sample weighted R² for predicting
  each full-window scalar from a single simulated log₁₀ permeability at either
  pump or the original window's top-left corner. The Gaussian kernel has width
  0.5 training SD and ridge penalty 0.001. R² is withheld below 40 draws.
  Expected fractional variance reduction from a hypothetical independent noisy
  observation Y uses Var(E[Q | Y, D] | D) / Var(Q | D). The weighted ensemble
  is reweighted by a Gaussian likelihood and averaged over possible readings.
  The pilot residual SD (0.57749) and the illustrative 0.1 are in log₁₀ units.
  The latter is a scenario assumption. Undefined diagnostics are NaN in CSV/NPZ
  or null in JSON.
- `draws/*.npz` stores aligned unnormalized physical fields in m² and °C, the
  log weight, sampling and parent input hashes and normalization excursions (CNN1 then CNN3,
  below then above). Keep these and the asset archive private.

The asset root must contain `run_output/run_recovery/RUN_4/inputs/manifest.json`
(with `cells_rc` and `logs`, or specify `--manifest`), the repository-relative
checkpoint and release25 source paths in
[the 5080 configuration](../../configs/frozen_temperature.random_k.by_reference.yaml),
and `data/synthetic_release/prepared_temperature` with its metadata and RUN_1
(reference permeability) and RUN_4 (fixed pressure) input tensors.
