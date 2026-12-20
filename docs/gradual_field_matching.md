# Gradual matching to the historical RUN fields

This experiment asks how much a permeability field can differ from a historical RUN map while the LGCNN prediction meets two specified errors against the archived 27.5-year PFLOTRAN temperature label. The source data, grid registration and model context come from the historical RUN recovery study. Each RUN uses its original pressure, 100 pumps and central 1,028-square output crop. The four permeability draws per arm and the borehole covariance fits are reused.

## Definition of a path

Let r be the log₁₀ of the historical permeability map in m², W the occupied borehole cells, y their measured log readings, C the fitted spatial covariance and τ² the fitted variance of the independent borehole residual. The endpoint is the conditional mean of a field with prior mean r,

    a(x) = r(x) + C(x,W) [C(W,W) + τ² I]⁻¹ [y − r(W)].

Simple kriging is performed in native 5 m coordinates. For the exact arm τ² is zero. Its starting draws and its endpoint reproduce the readings, hence every intermediate field honors them. For the fitted-residual arm, τ² is the value fitted from the workbook readings and its endpoint retains the corresponding soft observation model. The two arms therefore generally have different endpoints. The unmodified map is a separate baseline.

For starting log-permeability draw z, the evaluated input is k(α) = 10^[(1−α)z + αa]. The path starts at the borehole-only draw and ends at the corrected historical map. Weight α is chosen by the experimenter. Moving along this path changes the mean field and scales the Gaussian ensemble covariance by (1−α)² within each arm. The intermediate fields depend on the interpolated historical map. The experiment is retrospective and does not infer a site prior from these blends.

## Acceptance and resolution

The exploratory limits in this study are crop RMSE ≤ 0.20 °C and historical-plume RMSE ≤ 0.60 °C. Both apply to the same prediction. The plume is the set of PFLOTRAN label cells with temperature ≥ 11.1 °C. Its IoU with the predicted plume is reported separately. Both acceptance RMSEs use the historical simulation label. The exported tables also give the RMS temperature change relative to the LGCNN prediction for the original permeability, across the crop and inside the historical plume. This comparison measures the response to changing the input in the same frozen model. No solver run on a blended permeability is required for this recovery score.

The coarse grid covers 0, 0.25, 0.5, 0.75 and 1. Two refinement rounds bisect intervals with an observed crossing of either individual temperature limit. Two further rounds narrow observed joint pass/fail crossings to a width of at most 1/64. A passing interval between two failing samples could remain undetected. The search compares actual permeability discrepancies for all passing samples across the full path.

D is the full-native-grid RMSE of log₁₀(k) against r. The report also evaluates this distance inside the temperature crop and inside the historical plume for the most distant passing field in each arm. Five-metre roughness is the RMS of immediate row and column log-permeability differences. Full-grid D can be small even when errors near individual boreholes are large. The reported maximum passing D is descriptive of the selected directions through field space, the resolution and the two limits. Eight paths on a single RUN share one historical label. The four RUN footprints also overlap.

## Run

From the repository root with the archived `run_output/run_recovery` outputs available:

```powershell
python -m subsurface_uq.experiments.legacy.gradual_matching
python -m subsurface_uq.experiments.legacy.refine_matching
python -m subsurface_uq.visualization.gradual_matching
```

All commands default to `run_output/gradual_matching`. The two numerical commands accept `--runs` for individual RUNs and can resume the same settings. The first accepts `--crop`, `--plume`, `--coarse` and `--depth`. The second accepts `--extra-depth`. Use a separate output directory for a different experiment. The model fingerprint, original input hashes, draw seeds and paired temperature endpoints are checked before evaluation.

The PDF shows the two thresholds, permeability distance and corresponding temperature maps. `all_points.csv` contains one row per path and tested α, including shared anchors. `maximum_by_draw.csv` and `maximum_by_run.csv` select the most distant passing field at each level. `threshold_brackets.csv` gives the two tested neighbors framing each observed crossing, with the permeability distance and temperature scores at both endpoints. `Matching_Results.zip` contains these tables, study settings, borehole observations and fitted covariance parameters, original permeability maps, historical temperature labels, raw-map predictions, and the passing permeability and temperature arrays selected for each RUN and arm. Source inputs and each archived score retain their original numerical precision.
