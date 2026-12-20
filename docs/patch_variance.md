# Temperature response to localized permeability variance

Use this experiment to compare where uncertainty in two candidate permeability patches reaches the native temperature crop and how the response changes with the amplitude of the input uncertainty. It uses the geometry, exact readings, conditional input law and fixed model context of an exported [localized scan](localized_input_scan.md).

## Prepare and run

In the study dashboard, open **Model experiments → Localized input scan**. Prepare a plan after choosing the temperature region and input grid. Under **Compare input variance levels**, select the levels and optional patch IDs and download the variance experiment. The dashboard shows its actual evaluation budget. Alternatively, give the CLI a standard localized-scan plan and choose the patches there. From the repository root, this command prepares a two-patch comparison for the archived RUN 4 refinement:

```bash
python -m subsurface_uq.experiments.legacy.patch_variance \
  --study-dir run_output/linux_import/RUN_4 \
  --plan run_output/localized_scans/RUN_4_c06_B1_native_20261116/plan.json \
  --patch-ids p00-00 p00-01 --variance-levels 0.25 0.5 1 \
  --output-dir run_output/patch_variance/RUN_4_pair
```

To execute the prepared experiment:

```bash
python -m subsurface_uq.experiments.legacy.patch_variance \
  --study-dir run_output/linux_import/RUN_4 \
  --plan run_output/patch_variance/RUN_4_pair/experiment.json \
  --output-dir run_output/patch_variance/RUN_4_pair \
  --model-config configs/frozen_temperature.by_reference.auto.example.yaml \
  --model-asset-root . --execute
```

A plan downloaded as `patch-variance.json` can be passed directly as `--plan` in this second command. The installed entry point is `python -m subsurface_uq.experiments.legacy.patch_variance`. For a standard scan plan, `--draws` and `--backgrounds` override its budgets. A prepared variance plan fixes its own definition. Add `--resume` to the execute command after interruption, using the same runtime, workers, model and plan. An output lock prevents simultaneous writes.

The example uses two patches, three positive levels, eight draws and one fixed background, for **49** forward evaluations. For `B` backgrounds, `P` selected patches, `L` positive multipliers and `N` draws the budget is `B(1 + P L N)`. Zero is the deterministic reference and is always included. A three-background run retains a separate result for each background. With many patches, the native maps require substantial disk space: the two float64 maps alone use `16 × output_cells × B × P × L` bytes, plus fit maps, reference fields and temporary residuals. A RUN 4 level on the 1,028 × 1,028 crop needs about 16 MiB per patch and background for these two maps.

## Experimental design and interpretation

For log permeability `Y = log10(K / m²)`, a fixed background `b`, a tapered patch window `W`, and common conditional residual `δ_i`, the input is

```text
Y_i(a) = b + sqrt(a) W δ_i,     δ_i ~ N(0, C_D).
K_i(a) = 10^Y_i(a) m².
```

The perturbation covariance is `a W C_D W`. The **variance multiplier applies in log space**. At 0.25 the residual SD is halved. This holds the mean of log permeability fixed. Exponentiation can shift mean physical permeability as the multiplier changes. The exact observations and cells outside the patch retain their fixed values. At each level the frozen LGCNN recomputes velocities, streamlines and temperature. The first background is the posterior log mean. Further backgrounds are independently drawn posterior fields. The runner uses the same residual seeds as the original localized scan and reuses each residual across patches, levels and backgrounds. The unit-level input is therefore comparable to the original tapered scan when the case, seed and background match.

Choose an upstream patch and a comparably sized cross-flow patch using the reference paths, then check their areas, distances to the target and achieved input variances. Grid IDs alone do not establish their flow relationship. The plot displays the stage-2 path features computed on the fixed background. Field maps use the centered, registered output crop. Perturbations can alter the paths used in individual predictions. Covariance makes this controlled perturbation experiment different from conditioning on an observed exterior.

## Reading the outputs

Open **`report.html`** in the result directory. Keep the subfolders with the report when transferring it.

| Product | Interpretation |
| --- | --- |
| `variance_response.csv` | One row per background, patch and level. Reports average pointwise variance in the input patch (log units squared), average pointwise temperature variance in the selected output region (°C²), variance of the draw-wise regional mean (°C²), and signed regional mean change from that background (°C). The last two use the native region mask and absolute temperature, independently of any dashboard warming threshold. |
| `scaling.csv` | Slope of variance versus multiplier for both regional quantities, plus the regional-mean variance fit RMSE. The 95% percentile interval for its slope resamples whole draw indices 500 times with the same indices across levels. This is a pilot sampling diagnostic conditional on the fixed background. |
| `pRR-CC-input.npz` | Native patch bounding box and empirical pointwise log-permeability variance at unit scale. Multiply by `a` for the variance at another level. |
| `background-BB/reference.npz` | Physical reference temperature and the two stage-2 streamline channels, at their original resolutions. |
| `background-BB/pRR-CC/level-JJ.npz` | Full native **centered** temperature sample variance (`variance_C2`, divisor `N−1`), signed `mean_change_C` and the paired, draw-ordered `regional_means_C`. Level indices follow the sorted positive multipliers in `result.json`. Zero has identically zero variance and mean shift. |
| `background-BB/pRR-CC/scaling.npz` | Cellwise least-squares slope through zero, `sum(a V_a)/sum(a²)`, and RMS departure from that fit across the positive levels, both in °C² per dimensionless-scale convention. |
| `response.png` and `level-JJ.png` in each patch folder | Measured input variance at unit scale, patch location, reference streamlines, selected output region, regional variance curves, and native variance and mean-change maps. Each background uses common color limits across levels and patches. |
| `execution.json` and `result.json` | Verified model context, numerical settings, evaluation budget, level-file mapping and final file checksums. |

Variance of a regional average can be much smaller than the average of the cell variances when plume motion produces offsetting changes in different parts of the region. A positive RMS change can also arise from a shift in the mean. Keep all three measures separate. For a linear response in log permeability, centered temperature variance scales proportionally to `a`, even when cells are correlated. Curvature or a large fit residual identifies sensitivity to scale in this frozen surrogate. It does not establish the mechanism or quantify physical simulator error. Eight draws are useful for checking the workflow; a stable ranking needs additional draws and backgrounds.

## Verified RUN 4 example

The completed local report is at `run_output/patch_variance/RUN_4_matched_pair/report.html`. This run used the upper-left and upper-right patches of the archived 2 × 2 refinement, one posterior-mean background, 128 exact readings and eight common draws. Both patches reproduced the archived regional-mean temperature variance at unit scale.

| Variance multiplier | Upper-left mean cell variance (°C²) | Upper-right mean cell variance (°C²) | Upper-left variance of regional mean (°C²) | Upper-right variance of regional mean (°C²) |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0.0002472 | 0.002086 | 0.000001428 | 0.00002009 |
| 0.50 | 0.0002666 | 0.002597 | 0.000001066 | 0.00002239 |
| 1.00 | 0.0003499 | 0.003346 | 0.000002161 | 0.00002099 |

Quadrupling input variance increased the upper-right mean cell variance by a factor of 1.60. The upper-right patch overlapped 11,703 of the 40,000 target cells and had 3.77 times the average input variance of the upper-left patch at the same multiplier. These differences limit interpretation of the patch ranking as evidence for preferential transport.
