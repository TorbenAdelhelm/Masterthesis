# Archived DDU-Net experiment

The active [LGCNN comparison](random_k_checkpoint_comparison.md) uses 5082 and 5080. This document preserves earlier 5081 results and the standalone export workflow.

The installed 5081 pair consists of the published Step 1 velocity checkpoint and Step 3 temperature checkpoint. The 5064 HDF5 for RUN_112 supplies the original 2,560 × 2,560 grid, initial pressure and material IDs, and a 27.5-year PFLOTRAN temperature. Material ID 2 identifies all 100 injection cells. The supplied injection-cell file agrees with its one-based PFLOTRAN cell ID. No pump locations are inferred.

## Comparing 5082 and 5081 on the same field

The archived comparison used the original [5082 LGCNN](https://doi.org/10.18419/DARUS-5082) and the supplied [5081 DDU-Net replacements](https://doi.org/10.18419/DARUS-5081).

The two cascades share the broad sequence of velocity prediction, numerical streamline tracing and temperature prediction. Their learned layers and input channels differ. The first convolution shapes below are taken from the saved weights in PyTorch order (output channels, input channels, height, width).

| Property | 5082 | Supplied 5081 |
| --- | --- | --- |
| Step 1 inputs | Initial pressure, permeability, material mask | Permeability, material mask |
| Step 1 first convolution | (16, 3, 5, 5) | (16, 2, 7, 7) |
| Step 3 first convolution | (16, 6, 5, 5) | (8, 6, 5, 5) |
| Forward computation | Unpadded U-Nets on cropped grids | DDU-Nets with four communicating subdomains |

Both 5081 Step 1 variants omit pressure according to [Table 2 in the paper](https://arxiv.org/pdf/2507.06062#page=18). Adding a pressure channel would require changing the trained first layer. Isolating the effect of permeability training data requires fitting the same 5082 architecture on matched synthetic data with the same channel convention, preprocessing, training protocol, sample count and operating conditions. Evaluating either model on generated fields requires PFLOTRAN targets for those exact fields and conditions to establish forward error.

### What the generated RUN_4 fields have in common with Perlin noise

The [5064 release](https://doi.org/10.18419/DARUS-5064) uses Perlin noise with fixed permeability limits. For each native field, let `x = log10(k)`. At a given lag, average squared differences over all valid row and column pairs, take the square root and divide by the field standard deviation of `x`. The result is dimensionless and measures spatial change relative to each map's total variation. Each group of generated fields reports the mean of four per-draw statistics.

| Field | SD of log10(k) | 5 m | 50 m | 500 m |
| --- | ---: | ---: | ---: | ---: |
| 5064 RUN_112, Perlin sample | 0.416 | 0.02056 | 0.20145 | 1.43971 |
| Historical RUN_4, reference only | 0.209 | 0.00790 | 0.07500 | 0.64796 |
| RUN_4 exact conditioning | 0.711 | 0.79232 | 1.41417 | 1.41467 |
| RUN_4 residual conditioning | 0.397 | 0.00108 | 0.01076 | 0.10823 |

The residual draws have similar overall log-scale spread to the Perlin example and much smaller local increments. The exact draws change much more sharply between cells. One Perlin sample supports a comparison with that realization only.

### Paired temperature results

These earlier checks forced the synthetic component convention on the transferred real-K model, rotating its computed streamlines. The active comparison supersedes those cross-dataset results. The archived checks use the RUN_112 operating scenario and native rows and columns `[766:1794]`. The two generated cases use draw zero. Their distances measure prediction disagreement. Only the original case has a matched solver target.

| Permeability | 5082 range (°C) | 5081 range (°C) | RMS difference (°C) |
| --- | ---: | ---: | ---: |
| Original RUN_112 | 10.62 to 13.37 | 10.56 to 13.72 | 0.237 |
| RUN_4 residual | 10.62 to 12.43 | 10.56 to 12.76 | 0.134 |
| RUN_4 exact | 10.62 to 4,586.05 | −2.72 to 1,379.41 | 152.769 |

The matching RUN_112 temperature RMSEs were 0.253 °C for 5082 and 0.259 °C for 5081. The latter uses provisional calibration from that same case. These values cannot rank the models on the generated inputs. The pair-only CLI reproduced both archived residual maps exactly. The local results are in `run_output/model_consistency_audit/comparison_5082_5081.csv` and `permeability_texture.csv` in the same directory.

## Reproduce the input and temperature files

From the repository root in the project environment, install the two model directories and prepare the sample once.

```powershell
python -m subsurface_uq.experiments.prepare_ddunet5081 --models 'models/5081' --sample 'data/Trainingsdaten/5064/RUN_112/pflotran(3).h5'
```

Generate predictions using an existing permeability ensemble. Select any distinct zero-based indices or omit the option to process the whole stack. Supply a new output directory.

```powershell
python -m subsurface_uq.experiments.run_ddunet5081 --fields run_output/run_recovery/RUN_4/inputs/residual/conditional_draws_m2.npy --indices 0 --out run_output/ddunet5081_replay
```

Omit `--fields` for the original RUN_112 check. The runner compares that prediction to the corresponding PFLOTRAN temperature. Substituted fields retain the same source layout and produce unlabeled predictions. Other native-grid studies can select `configs/frozen_temperature.ddunet5081.yaml` through the existing frozen-temperature loader.

| File in each field directory | Contents |
| --- | --- |
| `permeability_m2.npy` | Physical permeability copied from the supplied draw in its original orientation, without clipping |
| `step1_input.pt` | Float32 tensor [2,2560,2560] in checkpoint order: normalized permeability and material ID |
| `step3_input.pt` | Float32 tensor [6,2560,2560]: material ID, x velocity, y velocity, center streamline, permeability, outer streamline, normalized as configured |
| `temperature_C.npy` | Predicted physical temperature on the full 5 m grid |

The run manifest identifies the source stack, selected index, model and input hashes, normalization, and output ranges. The tensors are directly usable with the stage model wrappers after adding a batch dimension. Each wrapper handles the published 2 × 2 subdomain splitting and stitching. The raw sample's pressure channel is retained in the prepared case. Step 1 explicitly omits it according to the checkpoint settings. Step 3 takes the predicted velocities and the three bounded RK45 streamline passes; it uses no PFLOTRAN velocity or temperature map as an input to a generated case.

## Normalization and interpretation

The authors' evaluator loads two training-dataset `info.yaml` files. The supplied checkpoint directories lack those tables. The default configuration uses the sample's material and permeability limits, the RUN_112 component-wise final velocity extrema in m/year, and the 10.6–15.6 °C operating interval. That velocity scaling affects the lengths and directions of computed streamlines. The velocity extrema come from the same simulation used to score RUN_112. Its RMSE is therefore a diagnostic with case-specific calibration. Independent validation requires fixed training normalization and separate, matched test simulations. The Step 3 checkpoint settings also name a training directory with solver-derived velocities and streamlines. This study evaluates the complete cascade with predicted velocities.

When the original two normalization tables are available, use `--training-info PATH_TO_STEP1_INFO PATH_TO_STEP3_INFO --normalization-dir data/ddunet5081/training_normalization` with the preparation command, then point `release25.ddunet5081_normalization` in the model YAML to that directory.

The vendored MIT-licensed network is pinned to commit `2419e6d6cb960d830b9b48c5c7ee293f2ec1d560`. Its forward method assembles selected bottleneck features across the four subdomains, applies the communication network, and writes the resulting features into the tensors passed to the decoders. The local adapter strictly loads the encoder, decoder and communication weights.

## Native-grid pilot

The pilot keeps RUN_112 operating conditions fixed and uses the first stored RUN_4 draw from each conditioning method. The residual-conditioned draw stays within the 5064 permeability bounds. In the exact-conditioned draw, 10.17% of cells exceed the upper bound. Its maximum permeability is 4.03 × 10⁻⁶ m², approximately 791 times the 5064 upper bound.

| Permeability | Predicted temperature range (°C) | RMSE against the matching PFLOTRAN run (°C) |
| --- | ---: | ---: |
| Original RUN_112 | 10.52 to 16.39 | 0.256 |
| Residual-conditioned RUN_4 draw 0 | 10.53 to 16.12 | Unavailable |
| Exact-conditioned RUN_4 draw 0 | −12.88 to 2,748.26 | Unavailable |

The exact-conditioned result exhibits physically implausible extrapolation. For the residual-conditioned draw, reloading the saved Step 3 tensor and applying the checkpoint independently reproduced the entire saved temperature array exactly on CPU. The [model and data audit](model_data_consistency.md) compares all three models on the same physical footprint. The pilot outputs are under `run_output/ddunet5081`.

Model and data credits: Julia Pelzer and Corné Verburg, [DaRUS-5081](https://doi.org/10.18419/DARUS-5081), and Julia Pelzer, [DaRUS-5064](https://doi.org/10.18419/DARUS-5064). Network implementation and evaluation conventions: [DDUNetForHeatplumePrediction](https://github.com/corne00/DDUNetForHeatplumePrediction/tree/2419e6d6cb960d830b9b48c5c7ee293f2ec1d560).
