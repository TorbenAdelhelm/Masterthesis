# Selecting a PFLOTRAN domain for the two-pump study

Keep the cell size at 5 m and move the boundaries while holding both injection
cells and the regional pressure datum fixed. Every comparison uses the same
27.5-year endpoint. This tests sensitivity to domain extent. Grid discretization,
time integration and the physical accuracy of the largest domain require separate checks.

## Paired validation

Use **448 × 416** as the candidate and **576 × 544** as the largest feasible
reference. Both simulations use the same permeability realization, with a
centered crop for the candidate, and two pumps 100 m apart along the nominal
flow. The comparison covers the same 80 × 64 cells around the pumps in both
runs. The larger domain remains a provisional reference.

Keep the existing `plan.json` and `fields/` under
`run_output/pflotran_5080/domain_study`. Use the same `--root PATH` on each
command for a custom study directory. Recreating fields from seeds on another
platform can change the last few digits and invalidate their hashes. Keep the
original arrays. From the repository root with the Python environment
activated, first check the plan without launching PFLOTRAN.

```bash
python3 examples/pflotran_5080/domain_study.py validate-pairs --dry-run
```

With no previous paired runs, expect **12 pairs and 24 launches**. Run the
following on an IPVS compute node with enough time for all remaining pairs,
or use the [Slurm array](#slurm) to split the work.

```bash
python3 examples/pflotran_5080/domain_study.py validate-pairs --ipvs --maps --zip
```

| Scenario | Task IDs for draws 1, 2, 3 |
| --- | --- |
| Short isotropic | 5, 9, 13 |
| Long isotropic | 6, 10, 14 |
| Long along flow | 7, 11, 15 |
| Long across flow | 8, 12, 16 |

Draw 0 informed the grid choice and is excluded from the validation. The
command only runs the two grids above. It needs no pilot output directories.
Skip the remaining five-grid sweep. The original `run` and `report`
subcommands still use the five smaller grids.

- Repeat the command to resume. It checks all selected parent hashes and
  existing verified runs before solving. Each task runs 576 × 544 first.
  A failed attempt is retained. For a single pair append `--task 5`.
- With no existing plan, create one once with
  `python3 examples/pflotran_5080/domain_study.py plan --draws 4` in a fresh
  study directory. Four draws per scenario are sufficient, including draw 0.
- To inspect partial results or rebuild the archive without a solver, run

```bash
python3 examples/pflotran_5080/domain_study.py validate-pairs --report-only --maps --zip
```

Every report covers all 12 pairs and gets a new `pairs-report-*` directory.
`--zip` prints the path to a ZIP of just that report. It excludes the raw HDF5
files and previous reports. `--maps` includes the aligned fields and signed
candidate-minus-reference differences as compressed NumPy arrays. Add
`--plot` for PNGs if Matplotlib is installed.

- **summary.csv** gives counts and worst errors by scenario and overall. A
  temperature pass requires every pair to have RMSE < 0.05 °C **and**
  maximum absolute error < 0.2 °C. Missing or active pairs give `incomplete`.
  Check the failed count even while incomplete. `--rmse-limit` and
  `--max-limit` override the tolerances. The command can finish successfully
  even if the temperature screen fails.
- **comparisons.csv** also records pressure, gradient and velocity errors.
  Relative vector RMSE divides the RMS vector error by the reference RMS
  magnitude, in percent. Missing velocity data or zero reference magnitude
  leaves the corresponding relative metric blank.
- Check **plume extent and location** separately. Suffixes `05` and `10`
  refer to temperatures strictly above 11.1 °C and 11.6 °C. Compare the
  areas in m², signed change relative to the reference, area above threshold
  in exactly one run, and intersection over union (IoU). Undefined ratios
  are blank. A temperature pass can coexist with a large plume-area change.
  Three draws per scenario cannot establish a rare-event bound.
- **status.csv** lists all tasks and missing grids. **runs.csv** lists verified
  source paths, snapshot names, units and timings. **comparisons.csv** and
  **runs.csv** appear when there are corresponding rows. **study.json**
  records the geometry, tolerances, seeds, correlation lengths and hashes.

## Quantile forest on the paired fields

The 12 pairs of `validate-pairs` are also input-output pairs for a quantile
regression forest (Meinshausen, 2006): the permeability field of each draw is the
input and its 27.5-year temperature field the output. Twelve fields are too few to
regress on whole fields, so the forest works on the **cells** of the fixed 80 × 64
window around the first pump (5,120 cells per pair) and is validated by holding out
whole realizations. The command reads the same `plan.json`, `fields/` and verified
runs as `validate-pairs` and performs the same hash and metadata checks. It launches
no solver. It needs `scikit-learn` and the editable package, so install once with
`python -m pip install -e ".[qrf]"`, then check the inputs without fitting.

```bash
python3 examples/pflotran_5080/quantile_forest.py fit-pairs --dry-run
```

With all 12 pairs this prints `12 of 12 pairs usable, 0 missing`. Fit and validate with

```bash
python3 examples/pflotran_5080/quantile_forest.py fit-pairs --maps --plot --zip
```

For each of the 12 realizations in turn, the forest is fitted on the other 11 and
scores the held-out window. `--holdout scenario` leaves out all three draws of a
correlation scenario instead, which tests transfer to an unseen correlation structure.
`--target candidate` uses the 448 × 416 temperatures instead of the 576 × 544 reference.
The covariates of a cell are its position relative to the first pump (downstream and
cross-flow offset and distance in meters), log₁₀ k at the cell, window means of log₁₀ k
(radii `--radii`, default 2, 7 and 22 cells) and the mean of log₁₀ k along the straight
segment from the first pump to the cell. A second forest that sees only the three position
features is fitted as a baseline unless `--no-baseline` is given. Fitting uses every
`--stride`th row and column (default 2); scoring always uses all 5,120 cells. A run with
the defaults fits two forests with 500 trees per fold and takes a few minutes on four threads.

A report directory `qrf-pairs-report-*` in the study root holds the following files.

- **realizations.csv** has one row per held-out pair. It gives mean error (prediction
  minus solver, °C), RMSE, the observed fraction inside the `--level` interval, mean
  interval width, G statistic and mean pinball loss, once for the forest (`qrf_`) and
  once for the baseline (`position_`). `skill_rmse` and `skill_pinball` are
  `1 − forest / baseline`, so a value above zero means the permeability covariates add
  information beyond the position.
- **summary.csv** gives the same quantities by scenario and overall, with the pooled
  fraction and the smallest and largest fraction over realizations.
- **accuracy_plot.csv** holds the observed fraction against the nominal probability *p*,
  pooled and per scenario. `--plot` draws it as `calibration.png`.
- **study.json** records the settings, selected pairs, parent hashes, plan hash, library
  versions and the limitations below. `complete` is `false` if fewer than 12 pairs were
  usable. At least four verified pairs are required.
- With `--maps`, `task-N-*-qrf.npz` holds the solver temperature, the forest mean and
  the interval limits as 80 × 64 arrays.

Judge calibration by the spread over realizations, not by the pooled fraction. Cells of
one field are strongly correlated, so the pooled fraction overstates how much data
supports it. Observed fractions above the diagonal of the accuracy plot mean the
intervals are too wide, and below it too narrow. G is 1 for exact calibration and
penalizes under-coverage twice as strongly as over-coverage. The solver map is
deterministic, so interval width measures what the chosen covariates leave unexplained,
not physical uncertainty. Forest quantiles never leave the range of the training
temperatures, three draws per scenario cannot establish rare-event behavior, and the
larger domain remains a provisional reference.

## Original five-grid pilot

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
simulations on a fresh plan. Inspect the results before extending the reference.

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

To reproduce the reference check after the first draw, keep the existing
plan and run this from the repository root on an IPVS compute node.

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

Submit the paired validation from the repository root with the Python
environment activated. Each array task runs one pair sequentially. This
example allows four pairs at once and four hours per pair. Adjust the wall
time, concurrency, partition and account to the allocation.

```bash
sbatch --array=5-16%4 --ntasks=1 --cpus-per-task=1 --time=04:00:00 \
  --wrap='export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 examples/pflotran_5080/domain_study.py validate-pairs --ipvs --run-only --task "$SLURM_ARRAY_TASK_ID"'
```

After the array finishes, collect one report.

```bash
python3 examples/pflotran_5080/domain_study.py validate-pairs --report-only --maps --zip
```

## Reading the original five-grid report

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
