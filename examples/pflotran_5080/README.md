# Run the reduced 5080 PFLOTRAN case

For matched simulations across five grid sizes, see the [domain-size study](domains.md).
It can reuse completed homogeneous cases and run individual realizations on Slurm.

Use Python 3.10+ and a PFLOTRAN installation with TH (thermal hydrology), HDF5 and explicit unstructured grid support. Activate the site's PFLOTRAN and compatible MPI environment first. From the repository root, install the two Python dependencies if needed, then run

```bash
python -m pip install numpy h5py
python examples/pflotran_5080/run.py
```

The second command **executes the solver** in a new directory. It creates a 32 × 24 grid with two heat injection cells 50 m apart along the regional flow and simulates one year. This small, homogeneous case tests the installation. It has artificial boundaries close to the pumps and cannot establish plume accuracy. It needs no model weights, training archive, PyTorch installation or editable package install.

## IPVS installation

On a compute node, use the IPVS defaults even if the shell has not read your `.bashrc`.

```bash
python3 examples/pflotran_5080/run.py --ipvs
```

For a user with software under `/scratch/$USER/software`, this selects `pflotran/src/pflotran/pflotran` below that directory, appends the binary directory to the subprocess search path and sets `PETSC_DIR` to the adjacent `petsc` directory and `PETSC_ARCH` to `ubuntu-opt-gfortran13`. The current login determines the default user directory. Existing `PETSC_DIR`, `PETSC_ARCH` and `PFLOTRAN_EXE` take precedence. An explicit `--exe` wins over all solver defaults. The profile only affects the launched process and records the settings in `run.json`.

Inside an allocation with a compatible Slurm MPI setup, run the Python command once.

```bash
python3 examples/pflotran_5080/run.py --ipvs --launcher srun --ranks "$SLURM_NTASKS"
```

The profile does not select an MPI implementation. Confirm the launcher and any required modules on the target machine.

## Selecting an executable and launcher

The runner uses `--exe`, then `PFLOTRAN_EXE`, then `pflotran` on `PATH`, then `$PFLOTRAN_DIR/src/pflotran/pflotran`. Use an executable path or name without command-line arguments. A single process is the default. Sites that require MPI even for one rank can use `--launcher mpirun --ranks 1`.

```bash
python examples/pflotran_5080/run.py --exe /path/to/pflotran
python examples/pflotran_5080/run.py --launcher mpiexec --ranks 4
python examples/pflotran_5080/run.py --launcher srun --ranks 4
```

The Slurm example assumes an allocation with at least four tasks. Run Python once in the allocation, letting the runner invoke `srun`. Starting the Python runner once per MPI rank creates multiple simulations. Add site options with repeated `--launcher-arg=--mpi=pmix` or solver options with repeated `--solver-arg=...`, one token per flag. The command launches an existing executable. It never submits a batch job or loads environment modules for you.

For a batch job, set the account, partition, wall time and memory as required by the cluster. A minimal job body after the site's module and Python setup is

```bash
set -eu
cd "$SLURM_SUBMIT_DIR"
python examples/pflotran_5080/run.py --launcher srun --ranks "$SLURM_NTASKS" \
    --out "$PWD/run_output/pflotran_5080/job-$SLURM_JOB_ID"
```

Submit from the repository root with an explicit task count. Use a shared filesystem for the working directory and solver executable.

## Study inputs

```bash
python examples/pflotran_5080/run.py --case study --layout along --spacing-m 100
python examples/pflotran_5080/run.py --case study --layout across --spacing-m 50 --grid 192 160 --permeability k.npy --launcher mpirun --ranks 4
python examples/pflotran_5080/run.py --case study --layout triangle --prepare-only
```

- `--case study` runs for 27.5 years with a default 192 × 160 domain. The default injection spacing is 100 m. Use `--prepare-only` to generate inputs without launching. That folder also supports a manual launch via `mpirun -n 4 /path/to/pflotran` from inside it. Manual execution bypasses the runner's checks.
- `--grid ROWS COLS` selects even sizes, with X along columns and positive Y along rows. The cell spacing and layer thickness are 5 m. Smaller meshes remain centered on the original 12.8 km square, retaining its pressure datum. Cell ID is `1 + row * cols + col` with zero-based row and column.
- `along` and `across` place a pair parallel or transverse to increasing rows. `triangle` places two side by side and the third one spacing downstream from their row. Spacing must be a positive multiple of 5 m.
- The default constant permeability is 2.4 × 10⁻¹⁰ m², chosen for a reproducible installation check. Pass a positive 2-D NumPy array of permeability in m² as `--permeability k.npy` to use a specific realization. The file may be larger than the solver grid if opposite margins match. Use the same larger map for nested grids and for the LGCNN. Keep both models' pump coordinates aligned in physical space.
- The case follows the 5080 training archive's `dataset_giant_100hp_varyK/inputs/pflotran.in` settings. It retains the two hydrostatic boundary conditions at south and north, the −0.003 gradient, the 10.6 °C background and the 15.6 °C injection schedule reaching 0.00024 m³/s per source at day 72. These are new layouts with different boundaries. Each invocation runs one case. A domain-size study is still required before fitting a correction to the temperatures.

## Checking results

The runner prints the working directory under `run_output/pflotran_5080/`. Specify a **new** directory with `--out` to store it elsewhere. Existing destinations are refused to prevent stale output and accidental overwrites.

- `pflotran.in`, `mesh.uge`, `north.ex`, `south.ex`, pump `.vs` files and `permeability.h5` are the solver inputs.
- `solver.log` captures stdout and stderr. Check this and PFLOTRAN's own `pflotran.out` if execution fails.
- `run.json` records the case, field hash, actual command, execution status and verification results. A normal execution succeeds only if the process exits cleanly and the final `pflotran.h5` snapshot has the expected temperature, pressure, permeability and pump map, finite values and a temperature rise. `prepared` means the solver was skipped. `verified` confirms the expected outputs and input alignment. Physical convergence requires separate checks.
- The reader accepts `Permeability [m^2]` and `Permeability X [m^2]` for this isotropic deck. Every supported permeability dataset present in the final snapshot must match the submitted field.

### Recheck an existing run

If the solver exited with code zero but the output check failed, use the directory
containing `run.json`, `permeability.h5` and `pflotran.h5`.

```bash
python3 examples/pflotran_5080/run.py --verify-only run_output/pflotran_5080/smoke-along-XXXXXXXX
```

Replace `smoke-along-XXXXXXXX` with the actual directory name. This command checks the
saved input hash, pump layout and final snapshot without launching PFLOTRAN.
Success updates `run.json` and preserves the earlier error under
`previous_verification_error`. A failed recheck leaves the record unchanged.

For solver-independent tests use `python -m pytest tests/test_pflotran_runner.py` with pytest installed. To include a real direct run, set `PFLOTRAN_TEST_EXE` to the executable path first.

See the official [launch instructions](https://documentation.pflotran.org/user_guide/how_to/running.html) and [output settings](https://documentation.pflotran.org/user_guide/cards/subsurface/output_card.html).
