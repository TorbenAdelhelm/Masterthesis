# Documented boreholes in the native RUN fields

The default workflow exports workbook records whose recorded coordinates fall inside each successfully registered RUN. It uses the workbook's conductivity readings for conditioning. Run it from the repository root with the `geostat` dependencies installed.

```powershell
$data = "data"
$book = (Get-ChildItem "$data/Messdaten/*/kf_werte_190201.xlsx").FullName
python -m subsurface_uq.experiments.legacy.borehole_locations --dataset-root "$data/Trainingsdaten/dataset_100hp_giant_real_fixP0_0025" --workbook "$book" --parent "$data/tiffs/Cond_20.tif" --output-dir run_output/workbook_boreholes/all_runs
```

For one native NPY field, replace `--dataset-root ...` with `--reference data/reference_cases/RUN_4/RUN_4.reference.npy`. Dataset mode reads the cell size from `settings.yaml` and uses the initial PFLOTRAN permeability or the original input HDF5 for an input-only RUN. Each field is registered independently. Per-RUN coordinates are zero-based in the input array.

| RUN | Matching workbook records | Eligible aquifer readings | Records within 20 m of a RUN edge |
|---|---:|---:|---:|
| RUN_0 | 28 | 21 | 0 |
| RUN_1 | 31 | 27 | 0 |
| RUN_2 | 36 | 29 | 0 |
| RUN_3 | 46 | 45 | 0 |
| RUN_4 | 59 | 55 | 1 |

All five registrations passed the spatial checks. These 200 record-to-RUN matches correspond to 77 distinct workbook sites, of which 70 have positive conductivity in the Quaternary, explicitly unconfined aquifer. All eligible records occupy distinct native cells within each individual RUN in this dataset. Source row 432 lies approximately 5.4 m inside the estimated RUN_4 boundary. This edge flag uses one parent pixel as a reporting distance. Survey accuracy and the workbook CRS remain unconfirmed. Registration estimates which native cell contains a documented well. The original list used to interpolate the historical surface remains unknown.

The output directory contains the combined `workbook_matches.csv`, the native and regional map `workbook_locations.png`, and the complete `workbook_mapping.zip`. The archive contains the combined outputs and the following per-RUN files.

| File | Use |
|---|---|
| `workbook_matches.csv` | One row per matching original Excel row. Includes source coordinates, measured hydraulic conductivity in m/s where available, aquifer eligibility, fractional native indices, assigned cell and distance to the RUN boundary. A repeated well across footprints has the same Excel row but different local indices. |
| `eligible_readings.csv` | For `--readings-csv` in the same RUN. The third column is log10 intrinsic permeability in m² computed from measured conductivity divided by 7.5 million. Multiple eligible values in one cell are averaged in log space with the source rows and range recorded. |
| `registration.json` | The fitted transform and spatial validation scores for this field. A rejected or unavailable field has only diagnostics and null counts. An accepted field with no matching sites has header-only tables and zero counts. |

A region-wide count should deduplicate by workbook row or projected position. The RUN-specific files intentionally repeat sites present in multiple cutouts. A spatial train/test split that crosses RUNs should also keep repeated wells in the same split.

---

## Archived proxy-ranking experiment

The Munich workbook contains projected coordinates. The 600-site RUN experiment gives those coordinates priority and fills the remaining places with spaced, map-ranked proposals. Each row identifies its source. Presence in the workbook establishes a documented site. The supplied files do not identify the original interpolator's full input list.

## Reproduce the historical 600-site experiment

Install the repository with the `geostat` extra. From the repository root, run the following in PowerShell.

```powershell
$data = "data"
$book = (Get-ChildItem "$data/Messdaten/*/kf_werte_190201.xlsx").FullName
python -m subsurface_uq.experiments.legacy.borehole_locations --rank-proxies --reference data/reference_cases/RUN_4/RUN_4.reference.npy --workbook "$book" --parent "$data/tiffs/Cond_20.tif" --output-dir run_output/borehole_locations/RUN_4
```

The installed command is `python -m subsurface_uq.experiments.legacy.borehole_locations`. Supply another positive 2-D reference in native intrinsic permeability (m²) to analyze a different RUN. Each RUN receives its own registration. Defaults are 600 locations, a 5 m native cell, a 100 m local variance radius, 4 km comparison blocks and 200 m minimum spacing for new proposals.

## How coordinates enter the list

1. The workbook's Rechtswert and Hochwert are interpreted as GK4 easting and northing. This follows the regional data convention. The workbook does not declare a CRS. The historical TIFF declares EPSG:5678. The workbook conductivity is in m/s and the native RUN uses the historical conversion of conductivity divided by 7.5 million.
2. A coarse normalized correlation search compares the native log-permeability pattern with the TIFF across translations, both handednesses and rotations in 2.5° steps. Eight of sixteen spatial tiles refine a six-parameter affine transform. The other eight test intensity agreement and the local translation needed to align each tile. The coarse footprint search sees the full central template. Workbook coordinates play no role in registration.
3. Acceptance requires a unique coarse match, at least 99% valid held-out support, correlation of at least 0.995, log10 RMSE at most 0.02 and plausible scale. Every test tile must have RMSE at most 0.03 and require at most one 20 m parent pixel of local translation. `summary.json` records scores, tile shifts and the transform from native row/column centres to parent row/column centres. These checks assess image alignment. Survey and upstream interpolation errors are unknown. A rejected match leaves workbook membership undetermined and produces only ranked proposals.
4. The inverse affine places the projected coordinates in native cells. Each distinct in-footprint cell is selected once. Positive, Quaternary, explicitly unconfined readings are prioritized, followed by other documented records. Duplicate rows remain traceable. Documented wells may be arbitrarily close to one another.

## Choosing the remaining locations

The three fixed scores are the percentile of log conductivity, the percentile of local spatial log-conductivity variance, and their equal-weight average. Both rasters are evaluated at 20 m spacing. The default variance window is 11 × 11 cells, with centres extending 100 m either side and at least 80% valid support. Percentiles use a systematic sample of valid parent pixels. Local spatial variance describes how much the interpolated map changes within that window. It does not quantify posterior uncertainty or the change in temperature caused by measuring a location.

The workflow compares the scores with eligible documented sites in external 4 km blocks. It excludes all blocks intersecting the RUN's axis-aligned bounding rectangle when registration succeeds. In each remaining occupied block, the proposal budget scales with valid area to match the requested RUN proposal density. Each score greedily selects well-separated proposals with the documented sites hidden. The automatic rule selects the highest mean fraction of recorded cells within 100 m of a proposal, weighting blocks equally. Within-block concordance breaks ties. A reproducible random ranking supplies a baseline. `--method high_k`, `--method variance` and `--method both` allow direct comparisons. Equal scores are ordered by native row, then column.

The selected rule is evaluated a second time inside the RUN by hiding **all** documented sites and proposing the full budget. This geographical check measures recovery of known coordinates to within 20 m and 100 m. Neither distance establishes an exact well identification. The parent surface may incorporate the same records. The catalogue may be incomplete, so unlisted cells cannot serve as verified negatives. Proposal scores are relative ranks and have no calibrated probability interpretation.

## Outputs

| File | Contents |
|---|---|
| `candidates.csv` | Selected native cells, estimated projected cell centres, source labels, workbook row links and conductivity where available, native map value and all three scores. |
| `workbook_locations.csv` | Source coordinates and readings, aquifer eligibility and RUN membership, including off-footprint records. |
| `score_by_block.csv` | External presence/background scores, budgets and recovery fractions for all methods and the random baseline. |
| `locations.png` | Native permeability map with distinct markers for eligible workbook sites, other workbook sites and ranked proposals. |
| `summary.json` | Registration, input file hashes, selection counts, method comparison and blind RUN recovery. |

The `log10_permeability` column in the 600-row file always comes from the interpolated RUN. It can be passed to the covariance-orientation experiment's `--readings-csv` for a **map-based pseudo-observation experiment**. For observations from field tests use the workbook conductivity, its units and aquifer filter. Preserve any repeated readings and account for their support and uncertainty when conditioning.

## Historical RUN_4 candidate-selection result

The 600-cell selection includes 55 eligible workbook sites, 4 other documented sites and 541 ranked proposals. The selected rule was high permeability. The two recovery columns below count an eligible site as recovered if a blind proposal landed within 100 m.

| Rule | External blocks, equal-weight recall | RUN_4, eligible sites recovered |
|---|---:|---:|
| High permeability | 36.9% | 26 / 55 (47.3%) |
| Local log variance | 16.6% | 18 / 55 (32.7%) |
| Equal-weight combination | 20.3% | 14 / 55 (25.5%) |
| Random ranking | 12.3% | 3 / 55 (5.5%) |

The affine fit scored a correlation of 0.99989 and RMSE of 0.00334 log10 units on 8,192 locations withheld from refinement. The largest tile-specific translation was 3.4 m. The mapped cell is an estimate on the 5 m native grid. The source TIFF has 20 m resolution.
