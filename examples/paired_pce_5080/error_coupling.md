# Coupling permeability to the 5080 prediction error

The goal is to estimate **where and how often the frozen 5080 surrogate
makes errors** under the conditional permeability distribution. For each
matched input define E = T(PFLOTRAN) − T(5080) in °C. Positive values mean
5080 underpredicts. Only E is regressed. The 5080 predictions used throughout
are direct network evaluations.

## Run on IPVS from the prepared archive

Use a fresh directory, separate from the [domain study](../pflotran_5080/domains.md).
The archive contains 12 solver inputs, 268 direct 5080 predictions, coordinates,
weights and input metadata. Keep it private. After transferring the archive
to the repository root, extract it **once**. Run from the repository root
with NumPy and h5py installed. The solver and report commands have no
PyTorch, checkpoint or well-data dependency.

```bash
git pull --ff-only
python3 -m zipfile -e error_coupling_5080.zip run_output/error_coupling
study=examples/paired_pce_5080/error_coupling.py
grid=448x416
python3 "$study" run --grid "$grid" --dry-run
```

Set `grid` to the size selected by the domain study. Either `448x416` or
`576x544` works. A dry run verifies the inputs and counts missing cases.
It never starts the solver. Use the same grid for all stages. The following
command runs the complete pilot on an IPVS compute node and prints the
report ZIP path.

```bash
python3 "$study" run --grid "$grid" --ipvs --zip
```

For a staged experiment, use the commands below as an alternative. Stop between
stages to inspect the available diagnostics.

```bash
python3 "$study" run --grid "$grid" --ipvs --task 0
python3 "$study" run --grid "$grid" --ipvs --task 1 2 3 4 5 6
python3 "$study" run --grid "$grid" --ipvs --task 7 8 9 10 11 --zip
```

| Tasks | Purpose | Available evidence |
| --- | --- | --- |
| 0 | All 10 coordinates zero | A matched error at the proposal center and deviations from one fixed output |
| 1–6 | ±1 on the first three KL axes, one at a time | An exploratory linear error PCE and a check for curvature |
| 7–11 | Five new draws with all ten coordinates varying | Held-out agreement and preliminary risk diagnostics |

After interruption, repeat the run command. Verified cases on the selected
grid are rechecked and reused. The runner checks the permeability crop,
solver deck, two pump positions, physical time and HDF5 output. Active tasks
are locked. In a Slurm array pass `--run-only --task "$SLURM_ARRAY_TASK_ID"`
for IDs 0–11. After the array or to inspect partial results, run

```bash
python3 "$study" report --grid "$grid" --threshold 0.2 --zip
```

Use `--root PATH` on each command for a different directory. Each report has
a fresh name. The report ZIP excludes solver HDF5 files. The status
`complete` means all pairs are available. It says nothing about fit quality.

## Prepare new inputs locally

This step is already done for a prepared archive. To generate another study,
use the project environment, [KL pilot](conditional_kl.md) generator and
the real 5080 assets. The pilot directory needs `study.json` and
`generator.npz`. Existing `model.json` hashes are checked if present.

```bash
python3 examples/paired_pce_5080/error_coupling.py prepare \
  --kl-pilot run_output/kl_pilot --asset-root . \
  --root run_output/error_coupling_5080 --zip
```

The example writes `run_output/error_coupling_5080.zip` for transfer.
The default seed 508012 is separate from the KL pilot. Change `--modes 1 2 3`,
`--step 1`, `--validation 5`, `--draws 256` or `--seed` for a new plan.
For r selected modes the solver budget is 1 + 2r + the validation count.
The propagation draws require only 5080. No solver is launched by preparation.

The parent field is 576 × 544 with two pumps 100 m apart, 5 m cells and
the same 27.5-year endpoint. The solver receives the centered crop of the
actual float32 input to 5080, promoted to double. Both outputs use the
same 80 × 64 physical cells. The discrepancy includes effects of any
remaining domain or operating-condition differences. The physical solver
is a numerical reference.

## What is estimated

For every Gaussian proposal draw ξ, use the first ten KL coordinates to
generate the bounded permeability field K. The error PCE is

```math
\widehat E(x,\xi)=b_0(x)+\sum_{j\in J}b_j(x)\xi_j.
```

The Hermite basis is [1, ξⱼ] for the ordered modes in J. Ordinary least
squares on the center and symmetric offsets gives the mean of the design
errors as intercept and centered finite differences as slopes. This is a
local approximation. Interactions, nonlinear dependence and effects of
omitted modes are unresolved. Small input or 5080 truncation error does
not establish which modes drive the discrepancy.

The empirical coupling pairs each K with its predicted E at exactly the
same coordinates. Validation and propagation use independent streams.
Each split uses its own normalized likelihood ratios from **full** latent
well draws to account for the nonlinear observation model. The uniform
axis design is excluded from distribution estimates. The Gaussian Sobol
indices refer only to the fitted linear polynomial under the independent
proposal, not the reweighted posterior.

## Read the report

- `status.csv` records task IDs, roles, hashes, attempts and times.
  `paired.npz` contains only verified matched temperatures and signed errors.
- `fixed_reference_deviation.npz` compares the single center simulation
  to every 5080 propagation draw. Its variance is exactly the 5080 variance.
  It cannot identify input-dependent model error.
- `error_pce.npz` stores the intercept, slopes in the listed mode order and
  cellwise Gaussian Sobol indices. `directions.csv` records the spatial RMS
  slopes and the departures of pair midpoints from the center error.
- `joint_samples.npz` contains matched ROI permeability, 5080, error estimates,
  coordinates and weights. `uncertainty.npz` contains signed error means,
  variances, 5th/50th/95th percentiles, P(|E| > threshold) and covariance
  maps linking permeability at the same cell or either pump to E at each cell.
  The implied variance is Var(5080) + Var(estimated E) + 2 Cov(5080, estimated E).
  It excludes uncertainty in the fitted coefficients and unexplained error.
- `validation.csv` scores the predicted error against held-out discrepancies
  with zero, center, constant design mean and linear PCE as competitors.
  `validation.npz` preserves the individual fields. `summary.json` records
  effective sample sizes, fit diagnostics and the spatially averaged Brier
  score for the estimated pointwise exceedance probabilities. Five cases
  provide a feasibility check only. They cannot establish tail calibration.
