# Selecting a PFLOTRAN domain for the two-pump study

Compare the same 27.5-year experiment on five centered domains. Cell size stays
at 5 m. Increasing the domain moves the boundaries while keeping both injection
cells and the regional pressure datum fixed. This tests sensitivity to domain
extent. Grid discretization, time integration and the physical accuracy of the
largest domain require separate checks.

## First run

From the repository root, use Python 3.10+ with NumPy and h5py. Planning creates
the inputs and records a task list. No solver or network access is needed.

```bash
study=examples/pflotran_5080/domain_study.py
python3 "$study" plan
```

If homogeneous runs already exist, use the following **instead of** the plain plan
command. Replace the three paths with your verified run directories. Any subset
of the five sizes is allowed, with one run per size.

```bash
study=examples/pflotran_5080/domain_study.py
python3 "$study" plan --reuse /path/to/small /path/to/medium /path/to/large
```

The planner checks the saved deck, layout, time, permeability hash, actual input
array and final HDF5 fields. Reused directories remain in place and must remain
readable at their recorded absolute paths. The default destination is
`run_output/pflotran_5080/domain_study`. Use the same `--root PATH` after each
subcommand for a different study. Keep a separate root per plan.

On a compute node, start with the homogeneous case. With the three largest
grids supplied above, only 160 × 128 and 128 × 96 are missing.

```bash
python3 "$study" run --ipvs --task 0
python3 "$study" report
```

Then run one realization of each heterogeneous scenario. This launches 20
simulations on a fresh plan. Inspect the results before starting the other 36 tasks.

```bash
python3 "$study" run --ipvs --task 1 2 3 4
python3 "$study" report --maps
```

Without `--ipvs`, the [runner's normal executable search](README.md) applies.
Use `--exe PATH` to override it. Repeating a task checks and skips verified
runs. Failed attempts remain on disk. A task writes a `running` directory under
`tasks/ID/` to prevent concurrent writers. If a node was killed, confirm the
process is gone before removing just that empty lock directory with `rmdir`.

## Is the 384 × 320 reference large enough?

After the first draw, check the reference before scheduling tasks 5–40. From
the repository root on an IPVS compute node, keep the existing plan and run

```bash
python3 examples/pflotran_5080/domain_study.py validate-reference --ipvs --maps
```

Append `--root PATH` if the pilot used a custom directory. Do not run `plan`
again. The command checks the verified 256 × 224 and 384 × 320 cases for
**task 2 (long isotropic)** and **task 4 (long across flow)** before launching
anything. Each uses its original, hash-checked 576 × 544 permeability field
for two more grids, 576 × 544 and 448 × 416. This costs at most four new
solves. The deck, two pumps, 5 m cells and 27.5-year endpoint stay fixed.
Verified attempts are reused on restart. The original `report` still uses
384 × 320 as its reference. Tasks 5–40 are untouched.

To diagnose only the available results without launching a solver, run

```bash
python3 examples/pflotran_5080/domain_study.py validate-reference --report-only --maps
```

Add `--plot` for PNGs (requires Matplotlib). To split the work across two
allocations, append `--task 2` or `--task 4` to the compute command. Run the
report-only command without a task filter after both finish. Each call writes
a fresh `reference-report-*` directory under the study root.

- **summary.csv** screens 384 × 320 against 448 × 416 and 576 × 544, and
  checks 448 × 416 against 576 × 544. All three comparisons must meet both
  original temperature limits (RMSE < 0.05 °C and maximum absolute error
  < 0.2 °C). Missing grids give `incomplete`. An unstable larger pair means
  the reference itself is unresolved. Check `larger_pair_pass` separately
  from `old_vs_448_pass` and `old_vs_576_pass`. Even a pass applies only to these
  draws and this region. It cannot establish physical accuracy.
- **comparisons.csv** includes the original comparisons for available pilot
  tasks 0–4 and all six pairs among the four validation grids for each
  selected task. All metrics use the same 80 × 64 region at 27.5 years.
  Inspect the maximum permeability difference, pressure and pressure-gradient
  errors, vector velocity and speed RMSE, mean and 95th percentile absolute
  direction error, and temperature errors together. Flow changes with matched
  permeability indicate sensitivity to the hydraulic solution. They do not
  by themselves establish the cause of the temperature error.
- **runs.csv** gives verified source paths, snapshot names, parent hashes,
  solver timings and velocity units. Gradients use centered differences on
  the original mesh in Pa/m before cropping, with x along columns and y along
  rows. Vector RMSE is the square root of the mean squared Euclidean error.
  Velocity uses the native HDF5 units. Direction errors range from 0 to 180°
  and exclude cells where either speed is zero. Missing X and Y output yields
  empty velocity metrics and a warning. A single missing component or
  inconsistent units stops the comparison.
- **--maps** saves one compressed NumPy file per grid and one per pair.
  Component differences are smaller grid minus larger grid. Vector errors
  and angles are unsigned. The PNGs show permeability, gradient, speed,
  direction and temperature discrepancies. The two markers are the pumps.

## Sampling design

| Task IDs for default plan | Scenario | Row length (m) | Column length (m) |
| --- | --- | ---: | ---: |
| 0 | Constant 2.4 × 10⁻¹⁰ m² | — | — |
| 1, 5, …, 37 | Short isotropic | 25 | 25 |
| 2, 6, …, 38 | Long isotropic | 150 | 150 |
| 3, 7, …, 39 | Long along nominal flow | 150 | 25 |
| 4, 8, …, 40 | Long across nominal flow | 25 | 150 |

The default plan uses `--draws 10 --seed 5080 --short-m 25 --long-m 150`.
These lengths are exploratory. Each scenario and draw gets its own random
stream. The stationary Gaussian driver has target correlation
`exp(-0.5*((dr/ell_row)^2 + (dc/ell_col)^2))` for lags in metres.
The convolution kernel on each axis has standard deviation `ell/sqrt(2)`,
unit L2 norm and six standard deviations of padding. Only valid convolution
cells survive. No individual field is rescaled to a target sample variance.

The Gaussian CDF maps each score to a probability. The truncated normal
quantile then gives log10 permeability in m². Location −9.6345083, scale
0.5197386 and bounds [1.01937 × 10⁻¹¹, 5.09684 × 10⁻⁹] m² come from the
[5080 paired pilot](../paired_pce_5080/README.md) fit to 82 RUN_1 patches.
The full constants and input hashes are in `plan.json`. This is an unconditional
synthetic stress test. It uses no borehole conditioning or interpolated labels.

Each realization has one 576 × 544 parent. All five solver grids use centered
crops without interpolation. Rows increase downstream under the nominal gradient.
Pump cells are at row offsets −10 and +10 from the grid center, in its center
column. In parent coordinates these are (278, 272) and (298, 272). The separate
archived-data layout diagnostic has a different anchor. Use the coordinates in
the plan for any future LGCNN pairing. This study compares PFLOTRAN with
PFLOTRAN only.

## Slurm

Submit from the repository root with the Python environment activated.
Only after reviewing the reference checks, an example array for the remaining tasks is

```bash
sbatch --array=5-40%4 --ntasks=1 --cpus-per-task=1 --time=01:00:00 \
  --wrap='export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 examples/pflotran_5080/domain_study.py run --ipvs --task "$SLURM_ARRAY_TASK_ID"'
```

Choose the partition, account, concurrency and wall time for the allocation.
Every array task runs its five domains sequentially on one process. Use IDs
1–40 if the heterogeneous pilot was skipped. The default plan has 205 total
simulations, or 202 new launches with three reused homogeneous runs.

## Reading the report

Run `python3 examples/pflotran_5080/domain_study.py report` whenever needed.
Each call creates a new report directory. Active tasks are skipped. Missing
comparisons stay incomplete. No solver is invoked.

- `runs.csv` records verified paths and solver elapsed seconds, excluding Python
  setup and postprocessing. `profiles.csv` records the line through both pumps
  from 0 to 355 m relative to the upstream pump.
- `comparisons.csv` compares each candidate against the centered crop of the
  384 × 320 reference. It reports RMSE and maximum absolute error on the whole
  candidate footprint, the fixed 80 × 64 pump region and the axis. The first
  footprint varies with grid size. Use the fixed region for ranking sizes.
- Area columns 05 and 10 count cells warmer than 10.6 °C by more than 0.5 and
  1 °C respectively, multiplied by 25 m². Disagreement measures the area where
  exactly one field exceeds the threshold. Compare the candidate and reference
  within each row because a plume may leave the candidate domain.
- `summary.csv` counts passes by scenario and overall. A grid passes the
  provisional screen only when **every** planned comparison in the group has
  region RMSE below 0.05 °C and maximum absolute error below 0.2 °C. Use
  `--rmse-limit` and `--max-limit` to change those tolerances. Inspect the
  profile and plume area even when this screen passes.
- `--maps` adds compressed NumPy arrays of permeability, both temperatures
  and their signed difference. `--plot` adds PNGs with matched temperature
  scales and a difference scale symmetric about zero (requires Matplotlib).

The pump region extends from 40 m upstream to 355 m downstream of the first
pump by cell centers. The 128 × 96 grid leaves only two rows beyond this region.
Treat it as a stress test. Ten realizations per scenario can reveal sensitivity
but cannot certify a rare-event error bound.
