# Selecting the KL dimension for the two-pump site

The experiment asks two separate questions. How much does truncating the
conditional permeability field change **5080 temperatures**? How accurately
can a quadratic Hermite expansion reproduce those temperatures? The reference
is a 5080 prediction with the entire Gaussian feature basis. This experiment
cannot measure error against PFLOTRAN.

## Run

From the repository root with the project environment active
(`python -m pip install -e ".[geostat]"`), run the smaller pilot as follows.

```bash
python3 examples/paired_pce_5080/conditional_kl.py \
  --train 80 --validation 24 --dimensions 1 3 5 10 20 40 \
  --out run_output/kl_pilot
```

The 488 predictions comprise 24 independent validation fields at seven ranks
including the reference, plus 80 training fields at each of four ranks.
Higher ranks remain in the KL comparison even when there are too few
training cases to check an unregularized quadratic fit. With no arguments
the program uses 256 training and 64 validation draws at ranks 3, 5, 10, 20
and 40, under `run_output/conditional_kl_5080`. It never launches PFLOTRAN.

- Use `--asset-root PATH` if the private data and checkpoints are in a
  separate checkout. The default is the repository root. See the [recovery
  workflow](../../docs/historical_run_recovery.md) for the registered
  `run_output/run_recovery/RUN_4/inputs/manifest.json`. An explicit
  `--manifest PATH` overrides this path. Only the 55 registered `cells_rc`
  and their `logs` (log10 permeability in m²) enter conditioning.
- Append `--inputs-only` to prepare the generator, Gaussian draws and input
  diagnostics without model weights. Repeat the same command without the
  flag for inference. Supply both random-K checkpoints, the release25
  source in the [5080 configuration](../../configs/frozen_temperature.random_k.by_reference.yaml)
  and the prepared `data/synthetic_release/prepared_temperature` inputs.
- A restart with the same arguments reuses completed predictions after
  checking the study settings, model metadata and generated float32 input
  hashes. Use a fresh output directory for a different experiment. Run one
  writer per directory.
- To regenerate metrics from a completed cache, use
  `python3 examples/paired_pce_5080/conditional_kl.py --report-only --out run_output/kl_pilot`.
  This reads the saved design and each temperature array without loading 5080.
  Keep the private generator and well data out of Git.

## Geometry

Use the central 576 × 544 parent on the 2560 × 2560 registration, with 5 m
cells. The 5080 input uses the prepared synthetic RUN_4 time-zero regional
pressure and **only** the two injection cells (278, 272) and (298, 272).
The original pump mask, permeability and temperature labels are discarded.
The site geometry is shared with the [domain study](../pflotran_5080/domains.md).
After both model crops, the temperature origin is (166, 166). The evaluation
window is the same 80 × 64 physical cells around the pumps at 27.5 years.
The smaller 448 × 416 grid would lose five downstream rows if given directly
to 5080. If that grid is selected for PFLOTRAN, center-crop the *same*
permeability parent for the solver and keep the full input for 5080.

## Sampling model

The bounded RUN_4 pilot specified a squared exponential latent covariance
with length 6337.8629 m. The prior on log10 hydraulic conductivity in m/s
is normal with mean −3 and SD 0.5, truncated to [−4, log10(0.05)].
Map the standard Gaussian field Z through the normal CDF and the truncated
normal quantile g. The physical field is k = 10^g(Z) / 7,500,000 in m².
The bounds are roughly 1.33e−11 and 6.67e−9 m². They apply before conditioning
and differ from the Perlin fit in the boundary study. The conditional field
can have a different histogram. No postprocessing rescales each realization.

The observation equation is y = g(Z_well) + ε with independent Gaussian
residuals of SD 0.5774913 in log10 units. This retains both readings below
the lower bound. Exterior wells still influence the local conditional field.
The noise scale and kernel are fixed assumptions inherited from RUN_4.

For an efficient Gaussian **proposal**, linearize the observation equation
by using the unbounded map −3 + 0.5 Z. Condition the prior coefficients
by simple kriging with that noise variance. Construct the conditional KL
rotation on the parent grid. The Gaussian kernel has a separable series
with terms exp(−u²/2) u^j / sqrt(j!) in centered length units u. Each axis
uses 18 terms and checks the missing diagonal mass on the grid and wells.
Two small QR factors and an SVD give the conditional modes without allocating
a grid-by-grid covariance. The reference uses all 324 coordinates of this
finite approximation. The approximation targets the Gaussian kernel only.

The bounded observation model is nonlinear. For each **full** proposal
draw use the ratio of the bounded to the linear Gaussian likelihood at
all 55 wells. Normalize the ratios separately within each split. Reuse
the same weights for every prefix, preserving the pairing. These are
self-normalized importance estimates. Check effective sample size and peak
weight in `diagnostics.json`. Explained KL variance describes the Gaussian
proposal. Using unweighted Hermite coefficient sums for the final posterior
variance would ignore the likelihood correction.

## Replay a sample

From the project environment, after running the pilot, the following
generates a parent and its corresponding candidate solver input in memory.

```python
from pathlib import Path
import numpy as np
from subsurface_uq.sampling.bounded_kl import BoundedKL

root = Path("run_output/kl_pilot")
generator = BoundedKL.load(root / "generator.npz")
with np.load(root / "train.npz") as data:
    xi = data["coordinates"][0]
parent = generator.generate(xi[:10])       # 10-mode candidate
candidate = parent[64:-64, 64:-64]         # 448 × 416
reference = generator.generate(xi)          # all 324 coordinates
x_new, weights = generator.sample(1000, seed=91234)
```

The same coordinates must identify the 5080 and PFLOTRAN outputs in a
future discrepancy fit. Keep independent test draws separate from this
screening set.

## Reading the results

- `inputs.csv` reports the proposal variance fraction, its tail, the
  weighted log10 permeability RMSE against the full field, and basis size.
- `summary.csv` compares each reduced 5080 field with the full 5080 field.
  `kl_rmse_C` pools weighted squared errors over draws and cells before
  taking the square root. `max_abs_C` is the worst individual cell.
  `variance_map_relative_l1` divides the total absolute cellwise variance
  change by the total reference variance. `05` and `10` use strict
  exceedances of 11.1 and 11.6 °C. Disagreement is the weighted mean area
  above threshold in exactly one of the two fields.
- `reference.npz` and `moments-D.npz` contain weighted mean and variance
  maps. `predictions/` stores the corresponding individual temperature
  arrays. Raw predictions remain unclipped, including temperatures below
  the 10.6 °C background.
- Fit unweighted least squares in the independent Gaussian proposal
  coordinates. Score errors with posterior weights. A quadratic at rank d
  has (d+1)(d+2)/2 terms. Fitting requires strictly more training rows for
  leave-one-out validation. Check the design condition number and
  `loo_rmse_C`. Near-square fits may generalize poorly.
- `pce_rmse_C` compares the polynomial with the same-rank 5080 on independent
  validation fields. `combined_rmse_C` includes both truncation and regression
  error relative to full 5080. The linear and training-mean baselines also
  target full 5080. `pce-D.npz` stores the quadratic coefficients, indices
  and validation predictions. Validation is used for model selection and
  cannot serve as an independent final accuracy test.
