# QRF on an LGCNN 5080 input ensemble

One command draws a permeability ensemble, evaluates the frozen LGCNN 5080 for
every field, fits quantile regression forests to the temperature response and
writes a PDF report. All results are packed into one ZIP for download.

## Setup on the compute machine

```bash
git clone https://github.com/TorbenAdelhelm/Masterthesis.git && cd Masterthesis
python -m pip install -e ".[qrf]"        # scikit-learn, reportlab, Pillow
git clone -b release25 https://github.com/TorbenAdelhelm/heat-plume-prediction.git external/release25-repo/Heat-Plume-Prediction
```

The 5080 checkpoints are expected where the other 5080 studies keep them:
`models/LGCNN_step1_randomK` (Step 1, `BEST_predict_v_v4`) and
`models/LGCNN_step3_randomK` (Step 3, `BEST_predict_T_add_s_outer`), each containing
`model.pt`, `info.yaml` and `HPS_options.yaml` (also in a subfolder).
`python -m subsurface_uq.experiments.legacy.install_random_k --archives DIR --download` installs them from DaRUS.
If they sit in another asset folder with the same layout, pass `--asset-root` (for example `--asset-root run_output/gaussian-assets`). Relative `--cnn1-dir`, `--cnn2-dir` and `--release25-repo` resolve against it.

## Run

```bash
python examples/qrf_5080/workflow.py \
  --n 300 --device auto --threads 8 \
  --out run_output/qrf_5080
```

Download `run_output/qrf_5080.zip` when the command prints `Archive for download`.

- One realization takes about 12 s on 4 CPU threads; `--device auto` uses a GPU if one passes the probe.
  Most of the remaining time is spent in the streamline integration.
- The run can be restarted with the same command. Finished realizations in
  `ensemble/NNNN.npz` are kept, and only missing ones are computed.
- `--stage analyze` or `--stage report` reruns only the QRF analysis or the report from an existing ensemble.
- The prior is a parameter set: `--prior configs/priors/thesis_5080.yaml`, or the single options `--kernel`
  (`gaussian`, `matern32`, `exponential`), `--scales ROW_M COL_M` (default 250 m isotropic), `--log10k-mean`,
  `--log10k-sd` and `--log10k-bounds LO HI` or `--no-bounds` (lognormal without truncation). Single options override
  the file. Kernels other than `gaussian` need `python -m pip install gstools`. `--seed-offset` sets the first seed.
- `--stage inputs` draws and validates only the permeability fields (`inputs/NNNN.npz`), without LGCNN.
  A different input model needs a new `--out`.
- Borehole conditioning is on by default, see below. `--unconditional` (or `--boreholes 0`) draws from the prior
  alone. `--boreholes-file wells.csv` (columns `row`, `col`, `log10k`) conditions on given values. An existing unconditioned `--out` is rejected unless `--boreholes 0` is passed.
- `--zip-fields` also puts the full permeability and temperature fields into the ZIP (about 2.5 MB per realization).

## Setup of the experiment

- Central 576 × 544 parent of the 2560 × 2560 grid at 5 m. Two pumps 100 m apart along the flow at cells (278, 272) and (298, 272).
  Pressure from the synthetic 5080 RUN_4 dataset (head gradient −0.003 along the rows).
- log10 K is a truncated normal (the 5080 marginal from `examples/pflotran_5080/domain_study.py`) over a Gaussian field.
- Borehole conditioning: `--boreholes` (default 4) cells are drawn from one hidden "true" field of the same prior
  (seed `--borehole-seed`, default 1) inside `--borehole-region` (default the 1 km square around the pumps,
  cells 188–388 × 172–372), at least `--borehole-spacing` (default 150 m) apart. Every realization is the
  unconditional latent field of its seed, conditioned on these values by kriging the residual
  (`subsurface_uq.sampling.conditional_gaussian`), then mapped to the truncated normal. The realizations honour
  the borehole values exactly. With the defaults the latent kriging SD in the analysis window averages 0.54 (0 at a borehole, at most 0.94),
  so the boreholes constrain the field without removing the uncertainty.
- The ensemble folder also holds `boreholes.json` (cells and values), `kriging_mean_log10k.npy`,
  `kriging_std_latent.npy` and `reference_kriging_mean_T.npy`, the LGCNN prediction on the kriging-mean field.
  Pass the last one to `subsurface-uq-thesis run E4 --reference-field` to use it as T_ref.
- Without boreholes the central input is the homogeneous median permeability, and its LGCNN output is
  `reference_prior_median_T.npy`. `meta.json` records the prior and how the inputs were generated (`input_origin`).
- The analysis uses the 80 × 64 cell window around the pumps at 27.5 years. The output origin of 5080 is 166.
- Scalar QRF: mean and maximum temperature and the area with ΔT > 1 K. Features are 8 × 8 patch means of log10 K
  plus five local features. Validation uses five-fold cross-validation over realizations and is compared with
  unconditional quantiles.
- Sensitivity maps: for each scalar quantity, a QRF on the 64 patch means alone is refitted per fold.
  The held-out permutation importance of every patch, and of every 2 × 2 block, is mapped as the increase of the
  pinball loss (quantiles 0.05–0.95), the increase of the squared error of the mean and the change of the 90 % interval width.
  Results are stored under `sensitivity` in `results/results.json` and shown as `figures/sensitivity.png` in the PDF.
- Cell-wise QRF: the local features of the paired PFLOTRAN example. Training uses 70 % of the realizations
  (150 random cells each), and testing uses all cells of the rest. The comparison model uses position only.

## Contents of the ZIP

| File | Content |
| --- | --- |
| `QRF_LGCNN_5080_Report.pdf` | Workflow, figures, metric tables and limitations |
| `results/results.json` | All metrics, accuracy curves, predictions, feature importances |
| `results/scalar_predictions.csv` | Cross-validated QRF mean and 90 % limits for each realization and quantity |
| `results/ensemble_summary.npz` | 80 × 64 temperature and log10 K window of every realization |
| `results/cell_maps.npz` | Truth, QRF mean and 90 % limits for three test realizations |
| `figures/*.png` | Figures used in the report |
| `ensemble/meta.json`, `model.yaml`, `environment.json` | Settings, checkpoint hashes and software versions |

These are model-conditional results: the intervals describe LGCNN outputs
under permeability uncertainty, not errors relative to PFLOTRAN.

## Check the input distribution against PFLOTRAN

Before trusting the QRF results, check that 5080 is accurate for the chosen
input distribution. `pflotran_check.py` solves a few ensemble fields with the
repository's PFLOTRAN runner. It uses the same 576 × 544 grid, pumps and
pressure gradient that 5080 saw, together with the deck and checks of the
[domain study](../pflotran_5080/domains.md). It then compares the 80 × 64 pump
window at 27.5 years.

```bash
# after workflow.py --stage ensemble (or a complete run) with the same --out
python examples/qrf_5080/pflotran_check.py run --out run_output/qrf_5080 --ipvs          # realizations 0-4, sequential
python examples/qrf_5080/pflotran_check.py report --out run_output/qrf_5080
```

Download `run_output/qrf_5080_pflotran_check.zip`. It contains `PFLOTRAN_Check.pdf`,
`comparison.csv`, `summary.json`, the compared windows (`windows.npz`) and
each solver's `run.json` and `solver.log`.

- Verified runs are skipped. A failed attempt is kept as `NNNN.failed-<time>` and retried.
- `--indices 0 1 2 3 4` selects the realizations. `--index I` runs only one, so the five
  solves can run in parallel as a Slurm array:

```bash
sbatch --array=0-4 --ntasks=1 --cpus-per-task=1 --time=04:00:00 \
  --wrap='export OMP_NUM_THREADS=1; python3 examples/qrf_5080/pflotran_check.py run --out run_output/qrf_5080 --ipvs --index "$SLURM_ARRAY_TASK_ID"'
```

- `--exe`, `--launcher` and `--ranks` are passed to the runner as in `examples/pflotran_5080/run.py`.
- The report gives RMSE, bias, maximum error and relative L2 error of the warming per field.
  For each QoI it gives the RMS error divided by the LGCNN ensemble standard deviation.
  Ratios well below 1 mean that the input uncertainty dominates the surrogate error.

### Without new solver runs: existing domain-study pairs

The paired validation of the [domain study](../pflotran_5080/domains.md) already holds
verified 576 × 544 PFLOTRAN runs with the same pumps, deck and generator. `pairs`
evaluates 5080 on each of these fields and compares the pump window per scenario.

```bash
python examples/qrf_5080/pflotran_check.py pairs --asset-root run_output/gaussian-assets \
  --pairs-root run_output/pflotran_5080/domain_study --out run_output/qrf_5080
```

Download `run_output/qrf_5080_pairs_check.zip` (`Pairs_Check.pdf`, `pairs.csv`, `summary.csv`,
`summary.json`, `windows.npz`). For each scenario the report gives its correlation lengths
from `plan.json`, the window RMSE, bias and relative L2 error, and the RMS QoI error divided
by the PFLOTRAN spread within the scenario. `summary.json` lists the matching
`workflow.py --scales` argument for each scenario, so the QRF ensemble can use a distribution
that was checked.
