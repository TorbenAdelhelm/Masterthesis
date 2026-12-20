# Quantile-forest interval model for a regional temperature

This read-only analysis uses **one completed conditional-field case**. Coarse
patch means of the paired log-permeability previews are the covariates, and one
regional temperature quantity of the stored native ensemble is the target. A
quantile regression forest (Meinshausen, 2006) is fitted on part of the ensemble
and its prediction intervals are validated on a disjoint control part with the
accuracy plot and G statistic (Szatmári & Pásztor, 2019, Geoderma 337). It makes
**zero LGCNN calls** and does not modify the case.

## Run

Install the optional dependency once, then run from the repository root:

```bash
python -m pip install -e ".[qrf]"
python -m subsurface_uq.experiments.legacy.quantile_forest_uq \
  --study-dir run_output/reference_study/RUN_4 \
  --case RUN_4_gaussian/truth-0000/balanced-000/n-0128 \
  --output-dir run_output/quantile_forest/RUN_4_gaussian_n128 \
  --region 186 578 186 260 \
  --quantity mean_temperature \
  --grid 4 --level 0.9 --control-fraction 0.25
```

The case is a relative directory of the study, and the output directory must be
fresh and outside the case. Checksums of `temperature_ensemble.npy`,
`log_permeability_previews.npy` and `prediction_records.json` are verified against
the case ledger, and the pairing of previews and predictions is checked before
anything is fitted. `--region ROW0 ROW1 COL0 COL1` uses half-open native
output-cell indices; omit it for the whole output. `--quantity` is
`mean_temperature`, `max_temperature` or `exceedance_fraction` (cells above
`--threshold-C`). `--grid` sets the number of patches per side, so the forest
sees `grid²` covariates. `--n-estimators` (500) and `--min-samples-leaf` (5) follow
the defaults of R's `quantregForest`; the leaf size is the main tuning parameter.

## Outputs

| File | Content |
| --- | --- |
| `results.json` | Settings, seeded fit/control ids, source checksums, metrics, limitations |
| `control_predictions.csv` | Per control realization: truth, forest mean, lower and upper limit, covered |
| `accuracy_plot.csv` | Observed fraction against nominal probability *p* |
| `figures/accuracy_plot.png` | Sorted interval plot and accuracy plot |
| `result_files.json` | Checksums of the files above |

`metrics` contains the mean error (prediction minus truth), RMSE, the observed
fraction inside the chosen interval, the mean interval width, the G statistic
and the fraction of control values outside the fitted target range.

## Reading the result

Observed fractions above the diagonal of the accuracy plot mean the intervals are
too wide; below it, too narrow. G equals 1 for exact calibration and penalizes
under-coverage twice as strongly as over-coverage. A narrow interval with a low G
is not a better model. Intervals should be compared at similar G, as in the paper.

For the 12 paired PFLOTRAN permeability-temperature fields of the domain study, use
the [paired quantile forest](../examples/pflotran_5080/domains.md#quantile-forest-on-the-paired-fields)
instead. It works on cells of the fixed pump window and holds out whole realizations.

## Use from Python

```python
from subsurface_uq.statistics import QuantileRegressionForest, accuracy_plot

forest = QuantileRegressionForest(random_state=0).fit(x_fit, y_fit)
lower, upper = forest.predict_interval(x_control, level=0.9)
check = accuracy_plot(forest, x_control, y_control)
print(check.g_statistic)
```

## Limitations

- Covariates are coarse patch means; small-scale permeability structure is not represented.
- Quantiles never leave the fitted target range, so tails beyond the fit ensemble are truncated.
- Observations are treated as independent draws and spatial residual structure is not modelled.
- The region, quantity and grid are analyst choices. The control check is not corrected for such a search.
- This is a model-conditional diagnostic of LGCNN outputs, not validation against PFLOTRAN or field data.
