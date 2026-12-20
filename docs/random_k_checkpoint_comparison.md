# Comparing LGCNNs trained on real and synthetic permeability

Both checkpoint pairs predict physical temperature from the same permeability, pressure and pump grid in each comparison. Each pair uses its own training normalization and Step 1 and Step 3 weights. The operating scenario supplies the pressure, pump layout and original permeability. Each Step 1 network emits velocity components in the coordinate convention learned from its own training data. The numerical streamline solver uses bounded RK45 in both pipelines. The scalar fields stay in their supplied row-column order.

## Active checkpoints

The comparison runs only 5082 and 5080. The installed 5080 Step 1 and Step 3 directories correspond to the supplied `BEST_predict_v_v4` and `BEST_predict_T_add_s_outer` folders. Both `model.pt` files and their `info.yaml`, `HPS_options.yaml` and `command_line_arguments.yaml` files matched by SHA-256.

| Property | 5082 real-K | 5080 random-K |
| --- | --- | --- |
| Release25 network class in both stages | UNetNoPad2 | UNetNoPad2 |
| Depth in both stages | 6 | 4 |
| Initial features in both stages | 16 | 32 |
| Kernel widths, Step 1 and Step 3 | 5 and 5 | 5 and 4 |
| Step 3 training loss in the hyperparameter file | MSE | MAE |
| Native temperature origin (row, column) | (766, 766) | (166, 166) |

Both Step 1 inputs contain initial liquid pressure, permeability and material ID, in that order. Each model predicts X and Y velocities, reverses their normalization, and passes them through the same center and two offset streamline calculations. Step 3 takes material ID, X velocity, Y velocity, the faded center streamline, permeability and the sum of the two faded outer streamlines. The Step 3 input strings end in different letters, but both normalization tables identify the same six quantities in the same order. Training data, model capacity and loss all vary between these checkpoints. This study compares complete trained surrogates.

### Mapping the velocity components to the raster

The initial pressure in both historical and synthetic RUN_4 decreases along increasing row index and is constant along columns. The historical HDF5 mean velocities (X, Y) are approximately (346.2, 13.2) m/year. In synthetic RUN_4 they are (2.3, 196.9) m/year. The two Step 1 normalization tables also place the dominant velocity on different components.

For streamline tracing, 5082 therefore uses (X, Y) for (row, column), and 5080 uses (Y, X). This is the release25 real-K and random-K convention respectively. The model manifest records the mapping as `velocity_order_row_column`. The stage 3 tensors always retain the model's native X, Y ordering. Switching the component order according to the supplied pressure grid alone rotated the 5080 plumes by roughly 90 degrees in the first historical RUN_4 residual draw. A small average temperature difference can hide this error when most cells remain near background temperature.

## Assets

| Source | Files used | Installed location |
| --- | --- | --- |
| [Pelzer 2025, DaRUS-5082](https://doi.org/10.18419/DARUS-5082) | Original real-K velocity and temperature checkpoints | `models/LGCNN_step1_realK`, `models/LGCNN_step3_realK` |
| [Pelzer 2025, DaRUS-5080](https://doi.org/10.18419/DARUS-5080) | Step 1 and Step 3 synthetic-trained LGCNN checkpoints and inference metadata | `models/LGCNN_step1_randomK`, `models/LGCNN_step3_randomK` |
| [Pelzer 2024, DaRUS-4156 v2](https://doi.org/10.18419/DARUS-4156) | `random_perm_3dp.zip`, raw PFLOTRAN release, file 388245 | `data/synthetic_release/raw/random_perm_3dp.zip` |
| [Pelzer 2024, DaRUS-4467](https://doi.org/10.18419/DARUS-4467) | Prepared pressure, permeability, pump masks, temperature and velocity labels for RUN_1, RUN_2 and RUN_4 | `data/synthetic_release/prepared_temperature`, `data/synthetic_release/prepared_velocity` |

The DaRUS files are attributed to Julia Pelzer and distributed under CC BY 4.0. The importer checks each archive against its published MD5 before installation. It preserves the raw archive and extracts the inference files from the checkpoint archives. Binary assets follow the repository's existing local data layout.

Run from the repository root in the project Python environment. For downloaded ZIPs, use the directory containing them. Adding `--download` fetches missing files from DaRUS.

```powershell
python -m subsurface_uq.experiments.legacy.install_random_k --archives "$env:USERPROFILE/Downloads" --download
```

## Run a paired comparison

The default pair is `5082-5080`. Each command writes physical temperature maps from both checkpoints, a CSV of scores, and a manifest identifying the inputs, checkpoint files, numerical settings and native-grid origins. Use a new output directory for each invocation.

```powershell
# Published synthetic input and the matching prepared PFLOTRAN temperature.
python -m subsurface_uq.experiments.legacy.compare_checkpoints --scenario synthetic --run RUN_1 --out run_output/comparison_synthetic_1

# Historical input and the verified PFLOTRAN target from the historical recovery study.
python -m subsurface_uq.experiments.legacy.compare_checkpoints --scenario historical --run RUN_4 --out run_output/comparison_historical_4

# Optional 5064 RUN_112 case, prepared separately on the archive branch.
python -m subsurface_uq.experiments.legacy.compare_checkpoints --scenario 5064 --run RUN_112 --out run_output/comparison_5064_112

# First conditional draw, with the historical RUN_4 pump and pressure fields.
python -m subsurface_uq.experiments.legacy.compare_checkpoints --scenario historical --run RUN_4 --fields run_output/run_recovery/RUN_4/inputs/exact/conditional_draws_m2.npy --indices 0 --out run_output/comparison_draw_4
```

Omit `--indices` to compare every member of a permeability stack. For new PFLOTRAN results, pass `--fields` and `--labels` together. Supply permeability in m² and temperature in °C, with one label per field in the same order, physical scenario, orientation and time. Labels can cover the full native grid or its centered crop. The historical benchmark requires the baseline files described in [Historical RUN recovery](historical_run_recovery.md). For other studies using the frozen-model loader, select `configs/frozen_temperature.random_k.by_reference.yaml` to run the synthetic-trained model on historical or prescribed operating conditions.

## Interpret the scores

The temperature output is 1,028 × 1,028 cells for real-K and 2,227 × 2,227 for random-K on the 2,560 × 2,560 input. Each model retains its full output. The comparison tracks the integer crop through *both* stages and scores their intersection in native coordinates. On these cases this covers rows and columns `[766,1794)` at 5 m resolution.

On an input with a matching PFLOTRAN label, the CSV reports temperature RMSE and MAE for each model. On generated fields without a solver label, the CSV reports the RMS distance between the predictions. A temperature attached to the original historical permeability measures historical recovery if used with a reconstructed permeability. It cannot establish the forward accuracy on that reconstruction.

The two releases describe different operating conditions. In each of RUN_2 and RUN_4 both prepared scenarios have 100 pumps, with zero common pump cells between releases. The mean pressure change per 5 m step along increasing row index is approximately −122.55 Pa in the historical cases and −147.06 Pa in the synthetic cases. Matching RUN numbers across releases therefore does not form an input–label pair. The three released synthetic examples are a benchmark of model fit. Independent generalization requires held-out cases.

The [model and data audit](model_data_consistency.md) gives the case-group scores using the component order of each velocity network. The current `between_models_rms_C` column measures the RMS distance between the 5082 and 5080 predictions. The manifest maps `realK` to 5082 and `randomK` to 5080.

## Generated RUN_4 comparison

The study uses the historical RUN_4 pressure and pump grid in both arms. The four draws in each input stack are scored separately. Omit `--indices` to evaluate each whole stack.

```powershell
python -m subsurface_uq.experiments.legacy.compare_checkpoints --scenario historical --run RUN_4 --fields run_output/run_recovery/RUN_4/inputs/residual/conditional_draws_m2.npy --out run_output/lgcnn_pair_RUN_4/residual
python -m subsurface_uq.experiments.legacy.compare_checkpoints --scenario historical --run RUN_4 --fields run_output/run_recovery/RUN_4/inputs/exact/conditional_draws_m2.npy --out run_output/lgcnn_pair_RUN_4/exact
```

The observed ranges below cover all four draws on the common footprint at 27.5 years. The last column averages four within-draw RMS distances between the two maps.

| RUN_4 conditioning | 5082 temperature range (°C) | 5080 temperature range (°C) | Mean RMS difference (°C) |
| --- | ---: | ---: | ---: |
| Residual | 10.62 to 12.98 | 10.21 to 14.44 | 0.181 |
| Exact | 10.62 to 5056.88 | 2.78 to 25.83 | 51.373 |

On the exact draws approximately 10.8% of permeability cells fell outside each model's Step 1 normalization range. Both predictions show extrapolation. Accuracy on these draws remains unresolved because there are no matched PFLOTRAN temperatures. The draw-zero predictions for each method reproduce the archived native-axis maps exactly.

Local evidence under `run_output/lgcnn_pair_RUN_4` includes `paired_scores.csv`, `reference_scores.csv`, `source_verification.json`, and the visual comparison `RUN_4_residual_draw_0.png`. The `residual` and `exact` subdirectories retain the full predicted arrays and per-run manifests.
