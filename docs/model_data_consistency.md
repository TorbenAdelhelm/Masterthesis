# Model and data consistency audit

The comparison evaluates a permeability-to-temperature cascade at 27.5 years with fixed operating conditions. Each case supplies one physical permeability field in m² and one operating grid. The two LGCNNs also receive the initial pressure. The 5081 velocity checkpoint takes only permeability and the material mask. Two scenarios with identical permeability and masks therefore produce the same 5081 velocity prediction even if their pressure fields differ. Replacing permeability preserves the pumps and operating scenario selected for that case.

## Data and checkpoint identity

The installed weights and associated settings or normalization files matched the corresponding files in all six local checkpoint ZIPs by SHA-256. The eight checked cases were historical RUN_0, RUN_2, RUN_3 and RUN_4, synthetic RUN_1, RUN_2 and RUN_4, and 5064 RUN_112. Repeated RUN numbers belong to different datasets. Each case was paired with its own HDF5 output.

| Prepared quantity checked against PFLOTRAN | Largest absolute difference across the checked cases |
| --- | ---: |
| Initial pressure | 0.03125 Pa |
| Initial permeability | 6.62 × 10⁻¹⁶ m² |
| Material-ID map, including all 100 pump cells in each case | 0 cells different |
| Temperature at 27.5 years on the stored target footprint | 4.77 × 10⁻⁷ °C |
| X / Y velocity labels, three synthetic cases | 9.15 × 10⁻⁵ / 4.58 × 10⁻⁵ m/year |

The small continuous-field differences arise when converting the raw arrays to float32 and reversing the prepared normalization. Historical targets cover the central output region. Synthetic and RUN_112 targets were checked on the full grid. The separate historical permeability arrays actually passed to the models also matched their raw HDF5 fields to within 2.23 × 10⁻¹⁶ m². The four historical and three synthetic cases also have different pump layouts and pressure fields across datasets. Matching a RUN name alone would mix physical scenarios.

## Inference and spatial alignment

| Model | Step 1 input | Step 3 inputs in channel order | Native temperature dimensions and origin |
| --- | --- | --- | --- |
| Real-K LGCNN | Pressure, permeability, material ID | Material ID, X velocity, Y velocity, center streamline, permeability, sum of outer streamlines | 1,028 × 1,028 at (766, 766) |
| 5080 random-K LGCNN | Pressure, permeability, material ID | Same six quantities, scaled with its own metadata | 2,227 × 2,227 at (166, 166) |
| 5081 DDU-Net | Permeability, material ID | Same six quantities, with provisional normalization in this audit | 2,560 × 2,560 at (0, 0) |

Step 1 velocities are converted to m/year before tracing the 27.5-year center and two offset streamlines. Step 3 receives the predicted velocities scaled with its own table. PFLOTRAN temperature is reserved for scoring. The 5081 Step 3 settings name a dataset prepared with solver-derived velocities. These results evaluate deployment with predicted velocities, including errors propagated from Step 1.

The Step 2 driver provides two velocity component conventions. Its examples use matching training and evaluation datasets. When transferring a checkpoint to new permeability or pressure fields, the Step 1 prediction retains its learned component order. The historical velocity network uses (X, Y) as (row, column) and the synthetic velocity network uses (Y, X). The pressure gradient and simulated HDF5 velocities confirm this distinction. Applying the operating grid's flag to both predictions rotated one plume pattern in the RUN_4 transfer check. See [the velocity mapping check](random_k_checkpoint_comparison.md#mapping-the-velocity-components-to-the-raster) and the [published Step 2 driver](https://github.com/JuliaPelzer/Heat-Plume-Prediction/blob/9d007c6b447fc43025a0c55fe24338b905018d3c/code/LGCNN_step2.py).

The optional native release25 helper in the local checkout had a modified fading and overlap rule. The restored published helper fades each trajectory over its own retained time samples and lets later trajectories overwrite earlier cells. Six comparisons of interior trajectories spanning the two axis conventions and three offsets yielded identical rasters from the published and bounded implementations. For crossings, both used the later trajectory's value. The bounded solver terminates at the first grid boundary and imposes an evaluation limit. It can therefore differ from upstream at domain edges. [Published streamline implementation](https://github.com/JuliaPelzer/Heat-Plume-Prediction/blob/9d007c6b447fc43025a0c55fe24338b905018d3c/code/step2_streamlines/streamlines_helpers.py)

All three example model configurations now select the same physical receptor cells (1078, 1298), (1138, 1298), and (1067, 1255), and the region `[1062:1362, 1222:1402]` in zero-based native coordinates. Previously the random-K example used indices from the smaller real-K output and missed by 600 cells, or 3 km, along each axis. The 5081 example previously used a single central receptor. These receptor choices affect receptor and ROI summaries. The full-field comparisons align the model footprints separately through both network stages.

For 5081, the pinned network's four encoders pass their communicated bottleneck features to the four decoders. Independent evaluation of the released checkpoint on the original RUN_112 inputs reproduced the exported Step 1 input, the Step 3 material, velocity and permeability channels, and the final temperature map exactly on CPU. Turning off communication on a fixed test patch changed the normalized output by up to 0.0362. [Pinned DDU-Net implementation](https://github.com/corne00/DDUNetForHeatplumePrediction/tree/2419e6d6cb960d830b9b48c5c7ee293f2ec1d560)

## Current LGCNN comparison

The two LGCNNs use each Step 1 network's native velocity component order. The following values use the raw PFLOTRAN temperature targets at 27.5 years. They supersede the earlier cross-dataset scores computed with a single axis flag for both checkpoints. Each group is an unweighted mean of per-case RMSEs.

| PFLOTRAN cases | 5082 real-K LGCNN RMSE (°C) | 5080 synthetic-K LGCNN RMSE (°C) |
| --- | ---: | ---: |
| Historical RUN_0, RUN_2, RUN_3, RUN_4 | 0.115 | 0.186 |
| Synthetic RUN_1, RUN_2, RUN_4 | 0.273 | 0.219 |
| 5064 RUN_112 | 0.210 | 0.182 |

The intersection covers zero-based native rows and columns `[766:1794]`, a common 1,028 × 1,028 footprint on the 5 m grid. The historical predictions used all of 5082's output and the central part of 5080's output starting at (600, 600). The same alignment applies to the synthetic cases. The training membership of the benchmark fields limits generalization claims.

## Reproduction and evidence

The [5082 and 5080 workflow](random_k_checkpoint_comparison.md) includes reproduction commands. Use `run_output/lgcnn_pair_RUN_4/reference_scores.csv` for the per-case pressure gradients, mean physical velocities and scores. The archived native-axis maps used in this check come from `run_output/random_k_comparison` for the historical and synthetic examples, and `run_output/model_consistency_audit/original` for RUN_112. Their model weights, normalization tables and prepared inputs were checked against the recorded hashes before scoring.

The older `run_output/model_consistency_audit/corrected` and `run_output/lgcnn_5082_5080_RUN_4` directories preserve the single-axis-flag diagnostics. Their cross-dataset scores are superseded. The raw-input checks and archived DDU-Net verification remain available separately in `run_output/model_consistency_audit`. The [archived 5081 study](ddunet5081.md) describes the provisional DDU-Net normalization and deployment limitations.
