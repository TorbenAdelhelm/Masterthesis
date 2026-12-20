# Historical RUN temperature recovery

Run the following from the repository root in the project Python environment. The raw directory contains the extracted four-data-point DaRUS archive, including the original PFLOTRAN deck, dependencies and outputs. The published terminal label belongs to its original permeability, historical pressure and heat pumps.

```powershell
$raw = 'data/Trainingsdaten/dataset_100hp_giant_real_fixP0_0025'
$book = (Get-ChildItem 'data/Messdaten/*/kf_werte_190201.xlsx').FullName
$out = 'run_output/run_recovery'
python -m subsurface_uq.experiments.legacy.run_recovery baseline --out $out --raw $raw
python -m subsurface_uq.experiments.legacy.run_recovery inputs --out $out --workbook $book
python -m subsurface_uq.experiments.legacy.run_recovery predictions --out $out
python -m subsurface_uq.experiments.legacy.run_recovery_scores --out $out
python -m subsurface_uq.visualization.run_recovery --out $out
```

The baseline checks native permeability, initial pressure and material IDs against each original HDF5 output. Temperature is read from the 27.5-year group, reshaped in native C order, and center-cropped from 2,560 to 1,028 cells per axis. The forward predictions use the actual real-K checkpoints and the repository's bounded RK45 streamline implementation. Historical label recovery is retrospective. The training/test membership of individual checkpoints has not been established here.

Reconstruction uses the accepted registrations in `run_output/workbook_boreholes/all_runs/workbook_mapping.zip` for locations and the original conductivity workbook for values. The registration was estimated from the historical rasters, so the geometry depends on the maps. The fitted marginal, correlation, residual fraction and conditioning values come from the wells. Fits use measured fractional positions in the registered grid and simulations condition at the assigned 5 m cells. RUN_1 has no published output in the four-data-point archive. Exact and residual arms receive the same four seed IDs. Long isotropic correlations use independently verified separable Gaussian covariance factors with numerical tolerance 1e-12. For runs where the two arms use different samplers the seed ID does not imply identical latent driving noise.

`field_scores.csv` contains 44 rows across four RUNs. Each RUN includes its original input and five predictions per reconstructed arm (conditional median input and four draws). `run_summary.csv` reports the median and range across the four draw-level scores. The median-input prediction and the temperature predicted by the original input each have their own row in the detailed scores. `input_error_associations.csv` gives descriptive Spearman correlations within each RUN for the eight reconstruction draws. They are exploratory: the geometries overlap, the sample sizes are small, and a single observation-model change can affect several descriptors.

Directional increments cover 5, 50 and 250 m in native row and column coordinates. Global roughness is the RMS of adjacent-cell log differences. Pump neighborhoods cover 100 m around pumps in or adjacent to the prediction crop. The historical plume mask uses PFLOTRAN temperature ≥ 11.1 °C. Its cells more than 100 m from any source define the warm-area descriptor. High-permeability connectivity uses four-neighbor paths within the thermal crop, above the original crop's 75th-percentile permeability, from that warm area to any near-pump cell. The historical mask and historical permeability appear only in evaluation. Plume area is the aggregate across sources in the crop. IoU is the area of predicted/reference overlap divided by the area of their union.

## Matched-input PFLOTRAN cases

The original SITE_2 and SITE_3 windows lack their own documented PFLOTRAN operating decks. The three selected fields are used as controlled permeability substitutions into the same RUN_4 geometry with its 100 pumps. This permits an exact solver/surrogate input pairing once a compatible PFLOTRAN installation is available. The numerical labels from the earlier single-pump study belong to different operating conditions.

```powershell
python -m subsurface_uq.experiments.legacy.recovery_solver_cases prepare --raw $raw --out "$out/solver_cases"
```

Each of `SITE_2_exact`, `SITE_2_residual` and `SITE_3_exact` contains a self-contained deck, the first permeability draw written in the archive's explicit one-based Cell Id order, its matched `lgcnn_C.npy`, and `case.json` with fingerprints. The preparation round-trips the historical input against its native permeability array before substituting the draw, then checks every substituted value in disk order. No historical output is copied into these folders.

On a system with a compatible thermal-hydrologic PFLOTRAN build, run the three cases separately from inside their respective directories. An example launch is `mpiexec -n 8 pflotran -pflotranin pflotran.in`. Choose ranks for the available system. These are native 6,553,600-cell simulations. The original RUN_4 log records 53 hours on its original setup. After the new outputs exist, score them from the repository root:

```powershell
python -m subsurface_uq.experiments.legacy.recovery_solver_cases score --out "$out/solver_cases"
```

The scoring command verifies case fingerprints and the simulated permeability, requires the 27.5-year temperature group, and writes the new same-input temperature errors to each case's `solver_scores.json`.
