# Permeability uncertainty for the two-pump site

The reference here is the posterior distribution of **frozen LGCNN 5080 predictions**
when permeability varies. The network, pressure, pump layout, observation model
and covariance parameters stay fixed. All summaries use the same 80 × 64 cells
at 27.5 years. Plumes can extend beyond this window.

## Run from the repository root

For the prepared pilot, extract the private input package once. Skip extraction
if `run_output/error_coupling` already contains the same inputs.

```bash
python3 -m zipfile -e error_coupling_5080.zip run_output/error_coupling
python3 examples/paired_pce_5080/permeability_uq.py --zip
```

The direct analysis only reads `coupling.json` and `samples.npz`. It needs
NumPy, plus Matplotlib for plots. Add `--no-plots` for a NumPy-only run.
It never loads network weights, starts a solver or reads a PFLOTRAN temperature.
To create a new ensemble from the generator and 5080 assets, follow
[preparation](error_coupling.md#prepare-new-inputs-locally). Stop after `prepare`.

Open the printed **report.html** locally. Its figures are embedded. By default
each run creates a fresh directory under the package root. Use `--root PATH` for
a different input folder and `--out PATH` for a new output directory. With
`--zip`, the ZIP contains the report and numerical results only. Keep the
inputs and generated results private.

### Compare temperature PCE with direct Monte Carlo

Extract the [KL pilot](conditional_kl.md) once, then use the project environment
with geostat extras. This option needs the pilot cache and project dependencies.
There is no new inference.

```bash
python3 -m zipfile -e KL_5080_pilot.zip run_output/kl_pilot
python3 examples/paired_pce_5080/permeability_uq.py --kl-pilot run_output/kl_pilot --zip
```

The benchmark verifies the generator, well manifest hash, model hashes,
pressure, site geometry and independent training design. It replays the
propagation coordinates and likelihood weights and rejects overlap with the
training rows. Both Hermite regressions use the pilot's ten-mode training
predictions. The full quadratic needs more than 66 training rows. The fit is
checked against the saved quadratic coefficients when present. Both fits and
the weighted training-mean baseline are scored on the same propagation draws.
The pilot's original validation predictions do not enter these scores.

Use the direct estimates for UQ. Inspect map errors, the variance ratio,
exceedance probabilities and the distributions of peak and area alongside
prediction RMSE. The variance ratio divides the spatial mean of the PCE
variance by its direct counterpart. A ratio of one only establishes agreement
of that aggregate. No score here establishes agreement with PFLOTRAN.

### Check the physical surrogate separately

If there are [matched cases](error_coupling.md) in the same root, supply
the grid used for the solver runs. Either grid works independently of the
PCE option. This step requires the input fields, NumPy and h5py.

```bash
python3 examples/paired_pce_5080/permeability_uq.py --grid 448x416 --zip
```

This reuses the existing package and solver verification routines, including
the permeability crop and physical time checks. Only the held-out random pairs
are scored, with their own normalized weights. Incomplete validation reports
the missing task IDs and withholds scores. The prepared pilot has only five
validation draws. Their errors cannot establish tail calibration. To investigate
the signed discrepancy as a function of permeability, use the separate
[error model](error_coupling.md). Its predictions never modify these UQ maps.

## Estimators and files

The prepared package contains seven deterministic design points, five
held-out pairs or pending tasks, and 256 propagation draws. The split is
read from the manifest. Only the last group contributes to the distribution
estimates. Each draw uses ten KL coordinates to generate the field, but its
weight comes from the full latent well draw. The [conditional KL model](conditional_kl.md#sampling-model)
uses a fixed Gaussian covariance and noisy observations at 55 registered wells.
The analysis does not integrate over covariance families, correlation lengths,
measurement noise parameters or network weights.

- **temperature.npz** stores mean, population variance and SD, plus the 5th,
  50th and 95th percentiles at every cell. Each weighted empirical percentile
  is the first value whose cumulative mass reaches its probability. They are
  pointwise summaries, not simultaneous bounds. The first axis of
  `probability_gt` follows `thresholds_C`. Defaults are 11.1 and 11.6 °C,
  corresponding to 0.5 and 1.0 °C above the 10.6 °C background. Pass
  `--thresholds 11.1 11.6 12.0` for different **absolute** temperatures.
- **distributions.npz** contains weights, source row indices, one peak per draw
  and affected areas indexed by draw and threshold. Area is 25 m² times the
  count of cells strictly above the threshold in that draw. Its expectation
  equals the sum of the corresponding exceedance probabilities times 25 m².
- **convergence.csv** renormalizes each nested prefix and records effective
  sample size (1 / sum of squared weights), largest weight, means and distances
  to the full-sample maps. Zero distance at the final row is automatic. For iid
  proposal draws the approximate Monte Carlo standard error of a weighted mean
  is the square root of the sum of squared weights times squared centered
  values. For mean cellwise variance the per-draw value is the spatial average
  of squared deviations from the estimated mean field. These estimates quantify
  finite sampling error, distinct from physical spread across draws.
- **sensitivity.npz** records the mean and SD of log10 k, weighted Pearson
  correlations of local log10 k with local temperature, peak and area, and
  correlations of each KL coordinate with these outputs. **kl_sensitivity.csv**
  summarizes temperature correlations by spatial RMS and preserves signed peak
  and area correlations. Mode numbers start at one. Undefined correlations are
  NaN. These associations depend on the chosen basis and posterior. They can
  miss nonlinear effects and cannot establish causal influence or Sobol shares.
- **summary.json** holds input provenance, scalar summaries and requested
  comparisons. **pce_linear.npz** and **pce_quadratic.npz** contain the same
  maps, weights and scalar draws as the direct calculation in matching order.
  **solver_status.csv** covers all tasks when a grid is selected.
  **validation.npz** contains held-out task IDs, weights, signed bias
  (PFLOTRAN minus 5080) and RMSE maps when the validation split is complete.
