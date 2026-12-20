# Does permeability continuity along flow improve prediction?

This experiment asks two questions separately. Can a directional covariance model predict log permeability at spatially withheld boreholes? How much does the same directional assumption change the spread of the frozen LGCNN temperature predictions after all readings have been used?

## The three assumptions

Start from one archived controlled-field case. Its known prior mean and variance of `Y = log10(K / m²)`, radial covariance family, grid and fixed physical context apply to all scenarios. The angle is a declared flow-axis hypothesis measured in the native array, from increasing columns toward increasing rows. An axis is equivalent under a 180° reversal. A compass bearing must first be converted into native grid coordinates.

| Scenario | Long axis | Lengths |
| --- | --- | --- |
| Isotropic | Any direction | Both lengths are the geometric mean of the archived principal lengths. |
| Aligned | Assumed flow axis | Archived long and short lengths. |
| Transverse | Assumed flow axis rotated by 90° | Same long and short lengths. |

All three have equal correlation-ellipse area at a given correlation level. An optional `--axis-ratio` changes the long/short length ratio while preserving that area. An initially isotropic case needs an explicit ratio greater than one. The experiment fixes **prior pointwise** moments. Conditioning updates the local mean and variance, and each realization retains its own spatial mean and variance. No histogram matching is applied.

## Run the comparison

From the repository root, this command evaluates the three input models. Omit `--propagate` to run without model assets or new temperature predictions. The console entry point is `python -m subsurface_uq.experiments.legacy.covariance_orientation`.

```bash
python -m subsurface_uq.experiments.legacy.covariance_orientation \
  --study-dir run_output/linux_import/RUN_4 \
  --case RUN_4_gaussian/truth-0000/balanced-000/n-0128 \
  --flow-angle-deg 90 --folds 4 --block-size-m 2000 --buffer-m 350 \
  --output-dir run_output/covariance_orientation/RUN_4_gaussian_128
```

To add temperature propagation, repeat the same command with the following additional arguments.

```bash
--propagate --draws 8 --batch-size 8 --seed 271828 \
--roi 210 410 430 630 --workers 2 --torch-threads 4 \
--model-config configs/frozen_temperature.by_reference.auto.example.yaml --model-asset-root .
```

The ROI uses zero-based native **output** rows and columns, in the order row start, row stop, column start, column stop. Stops are exclusive. The whole output crop is the default. The same full native temperature maps are calculated whichever ROI is selected. The optional read-only plotting command embeds the three maps and comparison table in a standalone HTML file in the output directory.

```bash
python -m subsurface_uq.visualization.covariance_orientation run_output/covariance_orientation/RUN_4_gaussian_128
```

### Supplying your own wells

For the Munich workbook, extract the matching RUN's `eligible_readings.csv` from the workbook mapping archive. The exported values use the original conductivity readings and the training permeability convention. The combined five-RUN inventory includes overlapping sites and different native grids. [Workbook mapping and reproduction](borehole_locations.md)

Add `--readings-csv PATH` and choose a fresh output directory to replace the case's synthetic readings. Use distinct, zero-based **input** grid cells and finite log10 values of intrinsic permeability in m². For example:

```csv
row,column,log10_permeability
110,208,-9.18
480,715,-9.43
```

Use at least as many occupied blocks as folds. Register the locations to the selected RUN and establish the unit conversion before importing field measurements. The archive still supplies the fixed prior and forward-model setup. The flow angle and prior should be specified independently of the withheld values if the scores are used for validation. This experiment assumes exact point readings; tests measuring an average over an interval or footprint need an observation operator appropriate to that support.

## How observations and simulations are used

- Cells are grouped into square blocks. Occupied blocks are assigned to balanced folds from coordinates and a seed. All wells in a block are withheld together. For each fold the buffer removes training wells inside an expanded held-out block. Every well gets one out-of-fold prediction per scenario using the same training IDs. The default block width is twice the isotropic length and the default buffer is zero.
- The input validation uses analytical Gaussian conditional means and standard deviations. `withheld_wells.csv` records the observed and predicted log value, uncertainty, 95% limits, fold and location. `well_comparison.csv` reports well-weighted RMSE, CRPS and coverage. `validation.json` also includes interval coverage at other nominal levels. Coverage should be evaluated against its nominal level. More coverage alone does not establish better predictions.
- Each temperature run conditions on **all** the supplied readings. The three scenarios use the same independent draw seeds and Fourier embedding dimensions. These common random numbers allow paired comparisons across scenarios while each scenario retains its own covariance. The sampling law draws in log space and then exponentiates. Every native input is checked against the supplied readings.
- A run with `N` draws per scenario uses `3N` frozen-model calls. Native inputs are generated in temporary batches. Decrease `--batch-size` to reduce temporary storage. An interrupted run can be repeated with the same settings and numerical environment; completed scenario outputs are checked and reused, and an unfinished scenario is recomputed.
- `temperature_comparison.csv` distinguishes the **mean of the cellwise temperature variances** from the **variance of the regional mean temperature**. Both are computed across draws with divisor `N - 1`. Each scenario's `temperature.npz` contains `mean_C` and `variance_C2` on the native crop. Its `draws.csv` contains seeds, achieved spatial log-permeability moments and regional temperatures. `plan.json` records the assumed axes, lengths, moments, source checksums and splits. `execution.json`, `metrics.json` and `result.json` connect the outputs to their model and numerical settings.

A predictive advantage at withheld points supports that specified direction for the tested configuration. Temperature spread measures the consequence of choosing it. A synthetic hidden field drawn under a known orientation provides a controlled sensitivity test; independent field observations would be needed to establish a site's geological continuity.

## RUN 4 pilot

The example above used 128 synthetic wells from Gaussian trial 0, four spatial folds, a 2,000 m block width and a 350 m buffer. The assumed flow axis was 90 degrees in native grid coordinates, consistent with the axis of the prepared pressure gradient. The generating field's major axis was about 94.9 degrees. The isotropic correlation length was 695.6 m. The two directional scenarios used the same major and minor lengths of 817.1 m and 592.1 m.

| Prior continuity | Held-out log10 RMSE | Coverage of 95% interval | Mean cellwise temperature variance in ROI (deg C squared) |
|---|---:|---:|---:|
| Isotropic | 0.1915 | 97.7% | 0.003325 |
| Along assumed flow | 0.1899 | 99.2% | 0.003677 |
| Across assumed flow | 0.1961 | 96.1% | 0.003287 |

The aligned scenario reduced held-out RMSE by 0.86% relative to the isotropic prior and increased mean cellwise temperature variance in the selected rectangle by 10.6%. Temperature estimates use eight paired draws per scenario. The example establishes that directional continuity affects both comparisons. The size of the temperature difference needs more draws to estimate precisely.
