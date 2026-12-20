# Uncertainty quantification for the LGCNN groundwater heat-plume surrogate

This repository contains the forward UQ pipeline of the master thesis
"Uncertainty Quantification Pipeline for Neural Network Surrogates in Subsurface
Flow". Permeability is known only at boreholes, so it is modelled as a random
field conditioned on them. The pipeline propagates an ensemble of such fields
through the frozen LGCNN surrogate and turns the temperature fields into
quantities of interest and risk maps:

| Stage | Package | Examples |
| --- | --- | --- |
| Sampling: random fields conditioned on boreholes | `subsurface_uq.sampling` | kriging, conditional KL, kriging of the residual, LHS, RQMC |
| Propagation through a surrogate, in batches | `subsurface_uq.propagation`, `subsurface_uq.surrogates` | `MonteCarloRunner`, frozen LGCNN 5080/5082 |
| Quantities of interest as plug-ins | `subsurface_uq.statistics`, `subsurface_uq.pce.qoi` | monitoring points, plume length, exceedance of 0.1 °C and 1 °C |
| UQ metrics and surrogate models of the output distribution | `subsurface_uq.statistics`, `subsurface_uq.pce` | quantiles, PCE and Sobol indices, quantile regression forests |
| Visualization | `subsurface_uq.visualization` | mean, SD, quantile and exceedance maps, dashboard |

The thesis experiments E1–E5 and the chapter each one belongs to are listed in the
[thesis map](docs/thesis_map.md). The repository also holds a PFLOTRAN runner for
reference simulations and earlier studies.

## Quickstart without model weights

The quickstart runs every stage on a small grid with an analytic stand-in for the
LGCNN, in a few seconds:

```bash
python -m pip install -e .
python examples/quickstart/run.py --n 200 --out run_output/quickstart
```

It writes `summary.json` (plume length and monitoring-point quantiles) and
`maps.png` (conditioned input ensemble, mean, SD and exceedance maps). Replace the
stand-in by `subsurface_uq.surrogates.frozen_temperature` for real studies.

## Choose a workflow

| Goal | Start here | Required inputs |
| --- | --- | --- |
| Find the code and command behind a thesis chapter or experiment (E1–E5) | [Thesis map](docs/thesis_map.md) and `subsurface-uq-thesis list` | Depends on the experiment |
| Model the per-pixel LGCNN output distribution with a QRF on ΔT | [Thesis map, E4](docs/thesis_map.md#e4-in-detail) | An LGCNN ensemble from `examples/qrf_5080/workflow.py` |
| Test a PFLOTRAN installation or run a small pump layout | [PFLOTRAN runner](examples/pflotran_5080/README.md) | NumPy, h5py and an installed solver for execution |
| Check how far the simulation boundaries must be from two pumps | [Nested domain study](examples/pflotran_5080/domains.md) | NumPy and h5py, PFLOTRAN for new runs |
| Diagnose flow differences and validate the 384 × 320 reference | [Reference check](examples/pflotran_5080/domains.md#is-the-384--320-reference-large-enough) | Existing first draw, PFLOTRAN for four additional runs |
| Compare 448 × 416 with 576 × 544 on 12 additional fields | [Paired validation](examples/pflotran_5080/domains.md#paired-validation) | Existing plan and fields, up to 24 PFLOTRAN runs |
| Select a KL dimension for the two-pump experiment | [Conditional 5080 study](examples/paired_pce_5080/conditional_kl.md) | Registered RUN_4 wells, 5080 assets for temperature inference |
| Quantify permeability-induced temperature uncertainty and check PCE accuracy | [Direct 5080 Monte Carlo](examples/paired_pce_5080/permeability_uq.md) | Prepared predictions and weights, optional KL cache or matched solver results |
| Estimate the spatial distribution of 5080 errors | [Input–error coupling](examples/paired_pce_5080/error_coupling.md) | Prepared archive or KL generator and 5080 assets, PFLOTRAN for matched labels |
| Replay the 5080 archive and fit a paired polynomial chaos expansion | [Paired PCE study](examples/paired_pce_5080/README.md) | 5080 assets and three archived runs, or cached pairs |
| Compare the 5082 and 5080 temperature predictions | [Checkpoint comparison](docs/random_k_checkpoint_comparison.md) | Both releases and matching operating conditions |
| Generate fields from measured wells | [Borehole study](docs/workbook_study.md) and [copula example](examples/RUN4_Well_copula/README.md) | Workbook data, with additional local artifacts for the RUN_4 example |
| Investigate which locations affect temperature | [Spatial scan](docs/localized_input_scan.md) and [patch variance](docs/patch_variance.md) | A completed study and model assets for new predictions |
| Explore a saved ensemble | [Analysis browser](docs/study_browser.md) | Retained study files |
| Fit and validate a quantile-forest interval model for a regional temperature | [Quantile forest](docs/quantile_forest_uq.md) | A completed case, `scikit-learn` (`.[qrf]`) |
| Draw a borehole-conditioned input ensemble, run 5080 and fit a quantile forest on a separate machine | [QRF on a 5080 ensemble](examples/qrf_5080/README.md) | Both 5080 checkpoints, release25 code, `.[qrf]` |
| Fit and validate a quantile forest on the paired PFLOTRAN fields | [Paired quantile forest](examples/pflotran_5080/domains.md#quantile-forest-on-the-paired-fields) | The 12 `validate-pairs` runs, `scikit-learn` (`.[qrf]`) |

## First run on a solver machine

From the repository root with Python 3.10 or later, generate a small two-pump case.

```bash
python3 -m pip install numpy h5py
python3 examples/pflotran_5080/run.py --prepare-only
```

To execute the simulation, run **one** of the commands below on a compute node.
Each invocation creates its own directory under `run_output/pflotran_5080/`.

```bash
# PFLOTRAN available on PATH
python3 examples/pflotran_5080/run.py

# IPVS installation under /scratch/$USER/software
python3 examples/pflotran_5080/run.py --ipvs
```

Check `run.json` for `verified` and `solver.log` for the solver output.
The [runner guide](examples/pflotran_5080/README.md) covers MPI, Slurm, custom
permeability arrays and larger grids. The small case checks installation and output
format. Assess boundary effects separately before using a reduced domain for a study.

## Research environment

Install the Python package in a virtual environment for geostatistics and surrogate studies.

```bash
python -m pip install -e ".[geostat]"
subsurface-uq-check-device --json
```

Keep the [upstream release25 code, data and weights](docs/release25_darus.md) in
`external/`, `data/` and `models/` respectively. These directories and `run_output/`
are local. Paths in the examples are relative to the repository root unless
specified otherwise. A configuration may resolve paths relative to its own file.

5082 and 5080 identify two trained LGCNN releases. Their training inputs, network
sizes and losses differ. Compare both against a simulation of the **same**
permeability field, pressure and pump layout to assess accuracy. Agreement between
the two surrogate outputs alone cannot establish physical accuracy.

## Tests, linting and pinned versions

```bash
python -m pip install -e ".[test,perlin,lint]"
python -m pytest
ruff check .     # Pyflakes errors in the whole repository
mypy             # type check of the thesis pipeline core listed in pyproject.toml
```

The CI also checks the thesis pipeline core with stricter Ruff rules and
`ruff format --check` (see `.github/workflows/tests.yml`).

`requirements-lock.txt` pins every dependency of the test, QRF and lint extras
for Python 3.11 and later. Install it before the package to reproduce the tested
environment:

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

The lock file is regenerated with the command in its header. The QRF workflow
records the commit of the release25 checkout in `ensemble/meta.json`.

The historical Perlin generator uses the optional `noise` extension, which may need
a C compiler. Dashboard tests run when Node.js is available. The live solver test
runs only when `PFLOTRAN_TEST_EXE` points to an installed executable.

## Further reading

- [Current results and limitations](docs/current_status.md)
- [Mathematical methods](docs/methodology.md)
- [Experiment commands and configuration reference](docs/workflow_reference.md)
- [Earlier experiments and validation history](https://github.com/TorbenAdelhelm/Masterthesis/blob/archive/docs/experiment_history.md)
- [Archived 5081 DDU-Net experiment](https://github.com/TorbenAdelhelm/Masterthesis/blob/archive/docs/ddunet5081.md)
