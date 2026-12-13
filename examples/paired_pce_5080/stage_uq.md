# Stage-wise permeability uncertainty in frozen LGCNN 5080

Replay a [Gaussian domain study](gaussian_study.md) from its original directory.
This evaluates the two frozen networks and the streamline integrator again. The
source only retained permeability on the final temperature grid. CNN1 needs the
full parent. The replay uses the recorded Gaussian sampler, seed, draw indices,
55 wells, sampling grid, pressure and pump positions. No PFLOTRAN or training
is involved.

## Linux

Run from the repository root in the same environment as the original study.
Keep the extracted private asset folder and the source `study.json` and
`<case>/draws/*.npz`. A `review.zip` alone is insufficient. Supply `--manifest`
if the well file is elsewhere. The same geometry and sampling algorithm work on
the smaller grids too. The default `--device auto` probes CUDA and falls back
to CPU. Streamline integration and statistics run on CPU.

For an early test, once the first ten draws of this case are on disk, use

~~~bash
python -u examples/paired_pce_5080/stage_uq.py \
  --source run_output/gaussian-5080-focused \
  --asset-root run_output/gaussian-assets --device auto \
  --case isotropic_250.0m --draws 10 \
  --out run_output/stage-5080-smoke
~~~

For all cases and draws of the completed study use

~~~bash
python -u examples/paired_pce_5080/stage_uq.py \
  --source run_output/gaussian-5080-focused \
  --asset-root run_output/gaussian-assets --device auto \
  --out run_output/stage-5080
~~~

- Append `--check-only` to verify selected chunk headers, indices, finite log
  weights and assets. This loads the networks but does not run inference.
- Use `--case NAME [NAME ...]` with the exact case names in `study.json`.
  `--draws N` uses indices 0 to N-1 and renormalises their importance weights.
  Treat the smoke run as a subset. Never pool it with the full run.
- Use a separate output directory. Repeat the same command after interruption.
  One rolling checkpoint per active case is written every 50 draws by default
  (`--checkpoint-every N`). Keep outputs separate when settings or assets change.
  The source remains read-only. Avoid parallel writers or concurrent GPU jobs
  if memory is limited.
- The full run costs one additional forward pass per draw. There is no second
  collection of raw fields. At 1,344 × 800, the 27 float32 maps occupy about
  51 MB per case before compression. Allow space for two rolling states during
  atomic replacement, reports and logs. Check filesystem space and quota first.

## Pairing and interpretation

The code checks the full sampling-field and inference-field SHA-256 digests,
the cached permeability crop, the posterior log weight and every temperature
cell. Above 0.00001 °C maximum absolute replay error the run stops. Use the same
libraries, assets and hardware if replay fails. Temperature statistics use the
original paired temperatures after verification. Review the actual discrepancies
in `comparison.csv`. The two grids use the same zero-based input origins as the
original model. CNN1 velocity starts at (94, 94). All maps are shown on the
CNN3 grid that starts at (166, 166). The physical pump window is 80 × 64 cells.

The weights are normalised within each scenario. Statistics describe variability
induced by the uncertain permeability field at fixed model weights and fixed
operating conditions. Correlations reflect shared inputs, deterministic processing
and spatial dependence. They cannot partition variance causally between stages,
estimate surrogate error or validate physical performance.

## Outputs

`stage_review.zip` contains the plan, comparison, this guide and the following
per-case results. Full maps remain on the compute machine as `maps.npz`.

- `stages.png` and `pump_maps.npz` show the full-domain figure and the exact
  pump-window maps. Rows increase downstream (Y), columns across flow (X).
  Pump 1 is the origin of plot distances. Reported speed is the Euclidean
  velocity magnitude in metres per year. The mean direction is atan2(vx, vy)
  on the averaged unit vectors in degrees, positive towards increasing columns.
  Circular variance is 1 minus their mean resultant length. Zero-speed draws
  have no direction. See `direction_valid_probability`. A vanishing resultant
  has undefined mean angle.
- `*_mean` and `*_sd` give weighted pointwise means and population standard
  deviations of log10 permeability in m², X/Y velocity, speed, the two faded
  streamline channels and temperature. Square the SD for the variance.
  `r_*__*` is a same-cell weighted Pearson correlation across draws.
  Undefined quantities are NaN in NPZ and blank in CSV.
- `center_probability` and `outer_probability` measure positive raster support.
  The outer channel sums the two offset passes. Fading and rasterisation may
  hide trajectory endpoints. These maps describe the CNN3 inputs, not an
  exact particle tracking experiment. The temperature maps use strict
  exceedances above 11.1 and 11.6 °C.
- `transects.csv` gives row hit probabilities and conditional lateral centroid
  dispersion. Each occupied draw supplies one mean cross-flow offset over
  positive cells in each row, even when both pumps contribute. Posterior
  weights are renormalised among hits. Empty rows have blank statistics.
  Check conditional ESS before interpreting quantiles. The figure suppresses
  centroid curves below ESS 2.
- `samples.csv` contains paired pump and window features, raster reach from
  pump 1, maximum absolute lateral offset, cell counts and edge flags, peak
  temperature, hot areas and pump-connected edge flags. Empty rasters have
  zero reach and offset. All reach and area metrics are window-limited.
  Hot area counts every cell above threshold at 25 m² per cell. Pump-connected
  contact requires a four-connected path from a hot pump cell to the edge.
- `correlations.csv` contains all pairwise weighted scalar Pearson correlations.
  Interpret these only after checking sample size and variation. Two distinct
  samples give an absolute correlation of one for any two nonconstant scalars.
  `summary.json` and `convergence.csv` give empirical weighted 5th, 50th and
  95th percentiles, means, variances, SDs and Monte Carlo standard errors.
  Prefixes use renormalised weights, with ESS = 1 / sum(w²). The first-order
  mean MCSE is sqrt(sum(w² (x - mean)²)) for independent proposal draws.
  The low-ESS flag marks ESS below half the sample count. Prefixes overlap.
