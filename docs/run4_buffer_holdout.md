# RUN_4 exterior-borehole holdout

This experiment asks whether 13 eligible workbook boreholes up to 1 km outside RUN_4 improve predictions at its 55 interior boreholes. It compares an interior-only training pool with an expanded pool. Predictions target a measured log₁₀ permeability in m². The workbook supplies conductivity and projected coordinates. The archived affine registration supplies the RUN geometry. Map pixel values and temperature fields do not enter the fit or the scores.

## Validation design

- Assign the 23 occupied interior 2 km blocks to three balanced folds using coordinates alone (seed 20261202). Each interior well is scored once in each design. The folds contain 19, 18 and 18 readings.
- Withhold all readings in each test block, including exterior readings in the same block. In the 500 m sensitivity check, expand each test-block rectangle on every side before choosing either training set. The test wells and their fold assignments stay fixed.
- The primary training sets have 36, 37 and 37 interior wells. The expanded sets add 13, 11 and 13 exterior wells respectively. With a 500 m guard the corresponding interior counts are 31, 32 and 27, with 12, 10 and 11 exterior additions.
- For each training set, refit the mean, standard deviation, Gaussian covariance and, in the fitted-residual model, the independent residual fraction. Use the same model selection as the historical recovery study. Condition and evaluate at the continuous registered workbook positions. For a held-out reading, the predictive variance includes the fitted observation residual. Predictive intervals condition on the fitted parameters.
- Exterior membership uses metric distance to the finite RUN polygon in projected coordinates, including the corners. The edge subgroup uses the same 1 km distance on the interior side. Each observed location contributes equally to pooled RMSE and MAE.

## Results

| Guard around test blocks | Observation model | Interior-only RMSE | Expanded RMSE | Interior-only MAE | Expanded MAE | Readings within nominal 90% interval, interior / expanded |
|---|---|---:|---:|---:|---:|---:|
| 0 m | Exact | 0.7143 | 0.7150 | 0.5673 | 0.5810 | 49 / 50 |
| 0 m | Fitted residual | 0.7097 | 0.6805 | 0.5600 | 0.5469 | 48 / 48 |
| 500 m | Exact | 0.7149 | 0.7177 | 0.5690 | 0.5779 | 50 / 49 |
| 500 m | Fitted residual | 0.6788 | 0.7218 | 0.5300 | 0.5880 | 49 / 47 |

Each coverage count is out of 55. RMSE and MAE are in log₁₀ permeability units. For the fitted-residual model, the primary improvement was concentrated near the edge. Expanding the training pool reduced RMSE by 0.068 among the 26 wells within 1 km of the boundary, and increased it by 0.010 among the remaining 29. With the guard, error increased in both subgroups. The difference was particularly sensitive to fold 1. Adding exterior readings changes both the conditioning data and the fitted parameters. The experiment evaluates their combined effect for this footprint and split.

## Reproduce

From the repository root, with the original workbook and the archived RUN mapping available, run

```powershell
$book = (Get-ChildItem 'data/Messdaten/*/kf_werte_190201.xlsx').FullName
python -m subsurface_uq.experiments.legacy.run4_buffer_holdout --workbook $book
python -m subsurface_uq.visualization.run4_buffer_holdout
```

The default output directory is `run_output/run4_buffer_holdout`. To repeat an existing comparison, pass the same fresh `--out` directory to both commands. The directory contains the figure, source hashes and fold-specific training rows and fitted laws (`fits.json`), site coordinates (`wells.csv`), each held-out prediction and predictive standard deviation (`predictions.csv`), and pooled, fold-level and edge-subgroup scores (`scores.csv`).
