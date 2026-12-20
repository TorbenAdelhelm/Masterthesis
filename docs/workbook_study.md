# Borehole-only permeability and patch sensitivity

This workflow builds conditional permeability fields directly from the measured workbook. Its geological inputs are the borehole coordinates, the hydraulic-conductivity readings, and the aquifer labels used to select those readings. The default experiment uses the five most densely measured tiles on a defined lattice. It reads no permeability raster, map registration, precomputed well assignment, structural-profile catalog or prepared RUN tensor.

## Reproduce the study

Run the following from the repository root with the geostatistical dependencies installed.

```powershell
$book = (Get-ChildItem 'data/Messdaten/*/kf_werte_190201.xlsx').FullName
python -m subsurface_uq.experiments.legacy.workbook_study --workbook "$book" --save-draws --output-dir run_output/workbook_study/boreholes_only
python -m subsurface_uq.visualization.workbook_study run_output/workbook_study/boreholes_only
```

The default generates four independent conditional realizations and one conditional median permeability field per site during evaluation. It saves the gridded median in m² as `conditional_median_permeability_m2.npy`, the empirical log-permeability variance map, fitted parameters, seeds, spatial holdout results and Excel row numbers. Add `--save-draws` to retain the full sampled input ensemble in m². The summary is in `summary.csv`. The rendering command produces a PDF of the fitted distributions, well locations and conditional spread. Repeating the study with the same settings checks completed site outputs and reuses them. Changed settings require a fresh output directory.

## Site geometry and measured values

1. Read the original workbook and retain finite, positive conductivity with stratigraphy `q` and groundwater state `ungespannt`. The study interprets Rechtswert and Hochwert as projected easting and northing in metres. The workbook omits an authoritative CRS declaration.
2. Place the centre of one 12.8 km square tile at the coordinate-wise median of distinct eligible locations, up to 5 m grid alignment. Extend this lattice over the measurements. Rank disjoint tiles by the number of occupied measurement cells, then by tile index for ties. Rows increase southward and columns eastward. The default selects up to five tiles with at least six occupied cells. The three-fold check also requires three occupied validation blocks and nonconstant training values. `--site-count`, `--domain-size-m` and `--cell-m` control this design.
3. Convert measured conductivity to intrinsic permeability using the declared LGCNN convention, $K=K_h/(7.5\times10^6)$. Aggregate readings sharing a native cell by averaging log permeability. Each occupied cell contributes one observation. The covariance fit uses the average measured position in each occupied cell. Conditional simulation imposes the reading at the assigned cell centre.

The `SITE_N` labels identify the resulting borehole-defined windows. Original RUN crop offsets and rotation angles use a parent-grid frame. A historical RUN requires independent evidence linking its native grid to the workbook coordinate system. The former registration ZIP and candidate-cell files cannot be supplied to this workflow.

For externally surveyed sites, pass `--site-grids survey.json`. Provide the outer corner where row and column coordinates begin, plus the two projected displacement vectors for a single native cell, all in the workbook's XY coordinate frame. The vectors can be rotated or reflected and must describe perpendicular cells of equal size. The following illustrates the file structure with arbitrary example coordinates.

```json
{
  "geometry_source": "independent_projected_geometry",
  "sites": {
    "RUN_4": {
      "shape": [2560, 2560],
      "corner_xy_m": [4500000, 5350000],
      "row_step_xy_m": [0, -5],
      "col_step_xy_m": [5, 0],
      "source": "Replace with the independent survey or georeferenced simulation-grid record"
    }
  }
}
```

Document the actual source for each transform. A transform estimated from permeability patterns would reintroduce the old map dependency. `--runs` selects a subset of available site IDs. A named historical RUN without independent geometry produces an explicit error.

## What the wells determine

The Gaussian marginal for $Y=\log_{10}(K/\mathrm{m}^2)$ uses the mean and population variance of the occupied-cell readings. By default the runner compares independent cells, an isotropic exponential covariance and a rotated exponential covariance. With `--kernel gaussian`, both spatial candidates use the squared-exponential correlation. It fits correlation lengths and direction by Gaussian likelihood with that fixed marginal. Model selection uses a BIC penalty for zero, one or three correlation parameters. The search spans one quarter of the shortest observed pair distance through the largest measured separation. A directional candidate whose optimum reaches a length bound has unresolved anisotropy and is recorded separately. A collinear layout cannot identify a rotated ellipse.

The independence option provides a reference simulation at the declared grid resolution when the well pairs give insufficient support for a spatial model. Selection of that option cannot establish physical independence between 5 m cells. Likewise a fitted correlation angle describes continuity in the observations. Inferring groundwater flow direction requires hydraulic information. The chosen covariance family, stationarity, a lognormal marginal and exact conditioning with zero observation error are modelling assumptions. The workbook does not establish a measurement support area or supply depth-specific observation errors.

Spatial holdout uses three grouped folds of 2 km blocks by default. Each training fold refits the marginal, the correlation parameters and the covariance choice from its own wells. Predictions at the withheld cells are compared with the same fold's training mean. Every site result records its candidate scores, search bounds, fold choices, predictions and maximum interpolation error. These are internal validation results on a deliberately density-selected sample of sites.

## Temperature and patch sensitivity

The workbook has no pressure field or heat-pump operating layout. The default study therefore ends at permeability. For a separately specified operating experiment use `--operating-conditions conditions.json` with an entry for each site to propagate. The example below describes an illustrative pressure plane and pump in native row/column coordinates. Physical attribution requires independently supported operating conditions.

```json
{
  "SITE_1": {
    "source": "Illustrative prescribed experiment",
    "pressure_at_00_pa": 740000,
    "gradient_rc_pa_per_m": [1, 0],
    "pump_cells_rc": [[1280, 1280]]
  }
}
```

The runner constructs these channels in memory, loads the published CNN checkpoints and streamline code, and supplies only generated permeability. It bypasses the historical prepared pressure and permeability tensors. The trained surrogate and its training normalization still have their original provenance. `--input-only` skips propagation even when operating conditions are available.

For each selected site, the patch scan holds the conditional median field fixed outside the active patch and preserves the well readings. It reports both the crop average of cellwise temperature variances and the variance of the crop-average temperature, in °C². Defaults are a 2 × 2 partition, 15% taper and unit variance multiplier. Set `--levels 0.25 0.5 1` for a variance-response slope per patch, `--draws` for the ensemble size, and `--grid` for the number of patches per axis. The plotting command writes the multi-level slope CSV alongside the PDF. For $N$ draws, $P$ patches and $L$ levels a thermal scenario costs $1+N(1+PL)$ model calls.

The previous interpolated-map study is archived under `run_output/workbook_study/pilot`. Its geographic membership, covariance parameters and temperature rankings belong to that earlier experiment.

## Executed workbook-only pilot

Of 626 workbook rows, 524 passed the aquifer, coordinate and conductivity checks. The five selected tiles contain 349 eligible records in 347 occupied cells. The table compares spatially held-out predictions of log permeability against always predicting the training-fold mean. A smaller RMSE is better.

| Site | Measured cells | Selected full-data spatial law | Length (m) | Holdout RMSE | Training-mean RMSE |
| --- | ---: | --- | ---: | ---: | ---: |
| SITE_1 | 133 | Independent-cell reference | — | 0.591 | 0.591 |
| SITE_2 | 114 | Isotropic exponential | 43 | 0.548 | 0.545 |
| SITE_3 | 40 | Isotropic exponential | 775 | 0.551 | 0.583 |
| SITE_4 | 31 | Isotropic exponential | 268 | 0.732 | 0.723 |
| SITE_5 | 29 | Isotropic exponential | 1,266 | 0.808 | 0.791 |

At SITE_1 the exploratory directional fit drove its long axis to the largest site separation (13.8 km). It was excluded as unresolved. The four full-field draws per site are scenarios under the selected laws. Only SITE_3 shows an appreciable holdout RMSE improvement in this split. The workbook supplies no independent thermal operating data for these sites.

## Gaussian-kernel rerun

Use the same workbook and site-selection settings as the previous pilot. This command requires a spatial Gaussian kernel in all five sites and in every training fold. It saves the conditional median and four full-resolution draws per site.

```powershell
python -m subsurface_uq.experiments.legacy.workbook_study --workbook "$book" --kernel gaussian --require-spatial --save-draws --output-dir run_output/workbook_study/boreholes_gaussian
python -m subsurface_uq.visualization.workbook_study run_output/workbook_study/boreholes_gaussian --output run_output/workbook_study/boreholes_gaussian/Gaussian_Borehole_Study.pdf
```

The Gaussian spatial correlation in the fitted principal-axis coordinates is
$\rho(h)=\exp[-\tfrac12((h_1/\ell_1)^2+(h_2/\ell_2)^2)]$.
The shared marginal distribution of log permeability is fitted directly from the occupied cells as before. The program refits the lengths, angle and geometry choice within each training fold. The FFT generator and the exact conditioning update use that same correlation convention. A Gaussian length corresponds to correlation $e^{-1/2}$ at that distance along its axis. The exponential length in the earlier pilot corresponds to $e^{-1}$.

The summary records both the spatial model used for the requested fields and the BIC choice when independent cells are eligible. The `holdout_rmse_log10` column evaluates the actual Gaussian scenario. The `bic_selected_holdout_rmse_log10` column evaluates training-fold selections using the original independence-eligible rule. To generate fields using that rule, omit `--require-spatial` and use a separate output directory.

The executed Gaussian rerun used the same 347 cells, fold assignments and four seeds per site as the original study. Pooled held-out RMSE was 0.613 log units, compared with 0.608 for the previous independence-eligible exponential study. SITE_3 had the largest change, increasing from 0.551 to 0.652. Its Gaussian fit had principal lengths of 2,227 m and 62 m. Independent cells had the lowest eligible BIC at SITE_1, SITE_2 and SITE_4. All 20 saved Gaussian fields matched the measured cell values within 2.4 × 10⁻⁸ log units.

## Exact borehole readings and a fitted local residual

The comparison starts from the saved Gaussian-kernel, borehole-only study above. It uses the same occupied cells, three spatial folds, four field seeds and empirical log marginals. Both arms use a spatial Gaussian dependence model. The alternative fits an independent residual to the borehole observation equation. For total empirical variance s² and estimated fraction η, the resolved log-permeability covariance is (1−η)s²R and the observation residual variance is ηs². At η=0 this recovers exact conditioning. A positive residual can represent measurement error or real variation below the resolved scale. Only the latent spatial component drives the surrogate. Spatial lengths and geometry can change between arms when the residual is fitted.

The fit compares isotropic and rotated Gaussian kernels by BIC inside each arm. The residual fit optimizes lengths, direction and residual fraction jointly. Each training fold fits its own parameters. Fitting uses workbook coordinates. Conditional simulation and held-out predictions use the corresponding 5 m cells. Held-out 90% prediction intervals include the independent residual for a new borehole reading. Native conditional draws use the same spectral seeds and an independent seed stream for simulated observation errors.

From the repository root, after the Gaussian workbook run with saved draws:

```powershell
$exact = 'run_output/workbook_study/boreholes_gaussian'
$study = 'run_output/workbook_study/nugget_comparison'
python -m subsurface_uq.experiments.legacy.borehole_comparison --input $exact --out "$study/inputs"
python -m subsurface_uq.experiments.legacy.borehole_temperatures --input $exact --out "$study/temperatures" --arm exact
python -m subsurface_uq.experiments.legacy.borehole_temperatures --input "$study/inputs" --out "$study/temperatures" --arm residual
python -m subsurface_uq.visualization.borehole_comparison --exact $exact --study $study
```

All ten site/model combinations share one hypothetical operating scenario with a central heat pump, pressure of 740,000 Pa at the origin and a 1 Pa/m gradient toward increasing rows. The study saves four full-resolution temperatures and the temperature produced by the conditional median permeability for each arm. The site CSV reports the fraction of native permeability cells outside the checkpoint normalization range and the fraction of predicted temperature cells above its label maximum. The PDF shows individual draws, ensemble means, standard deviations and a pump-centered zoom. The ZIP contains the raw temperature arrays, model metadata and validation tables.

Across the 347 held-out cells, pooled RMSE was 0.613 for exact conditioning, 0.622 with the residual, and 0.608 for a training-fold mean predictor. Coverage of the nominal 90% intervals was 87.0% and 85.9%. SITE_2 improved from 0.545 to 0.520 RMSE. SITE_5 worsened from 0.791 to 0.913. The four exact SITE_2 draws produced a maximum of 3,553 °C, while the residual arm reached 11.98 °C. These are outputs of the frozen surrogate under imposed conditions. Groundwater temperature observations would be needed to assess physical accuracy.
