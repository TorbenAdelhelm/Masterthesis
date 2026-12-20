# Thesis map: chapters, modules and commands

This page links the thesis outline to the code. Methods live in the library
packages under `src/subsurface_uq/`. The `thesis` package maps experiments E1–E5
(Section 10.5) to the commands that produce their results. Earlier studies that
are outside the thesis pipeline live in `experiments/legacy/` (run them with
`python -m subsurface_uq.experiments.legacy.<module>`). `experiments/` itself keeps
only what the thesis uses: E1 (`release25_empirical`), E2 (`release25_rq1`,
`release25_gaussian_pce`), the synthetic-truth calibration of Section 9.6
(`controlled_field_benchmark` and the modules it builds on), the HSIC screen
(`ensemble_diagnostics`) and the dashboard's localized scan (`localized_scan`).

```bash
subsurface-uq-thesis list          # experiments, chapters, commands and inputs
subsurface-uq-thesis run E4 --help
```

## Methods by chapter

| Chapter | Method | Module |
| --- | --- | --- |
| 5.1–5.2 | Gaussian random fields, covariance kernels | `sampling/kl.py`, `sampling/separable_gaussian.py`, `sampling/gstools_reference.py` |
| 5.3–5.4 | Kriging and conditional simulation | `sampling/kriging.py`, `sampling/exact_kriging.py`, `sampling/reference_conditioning.py` |
| 5.4 | Conditioning by kriging the residual (E4 ensemble, quickstart) | `sampling/conditional_gaussian.py` |
| 5.4 | Copula variants | `sampling/patch_copula.py` |
| 5.5 | Karhunen–Loève expansion | `sampling/kl.py`, `sampling/bounded_kl.py` |
| 7 | Frozen LGCNN 5080/5082 | `surrogates/frozen_temperature.py`, `surrogates/release25*.py` |
| 8.3 | Monte Carlo | `propagation/monte_carlo.py` |
| 8.3 | Latin hypercube, nested so every budget is an LHS | `sampling/lhs.py` |
| 8.3 | Randomized QMC (scrambled Sobol) | `sampling/qmc.py` |
| 8.3 | MC vs LHS vs RQMC comparison | `rq1/workflow.py` (`sampling.comparison_methods`) |
| 8.4 | PCE with Hermite basis | `pce/regression.py`, `pce/basis.py` |
| 8.5 | Sobol indices from PCE coefficients | `pce/sobol.py` (also written to every saved PCE result) |
| 8.5 | HSIC dependence screen | `statistics/dependence.py` |
| 8.6 | Exceedance `P(ΔT > threshold)`, strict everywhere | `statistics/exceedance.py`, `statistics/pixel_qrf.py`, `QuantileRegressionForest.predict_exceedance` |
| 8.6 | Plume length (connected region; streamline variant as cross-check) | `statistics/plume.py` |
| 8.6 | Exceedance probability, warming area, receptors | `statistics/exceedance.py`, `statistics/temperature_risk.py` |
| 8.7 | Fan charts at the receptors and over the run budget | `visualization/fan_chart.py` (RQ1 writes `<variant>/figures/qoi/receptor_fan_chart.png`) |
| 8.7 | Maps, dashboard | `visualization/` |
| 9.3 | Quantile regression forest, G statistic, pooled quantiles | `statistics/quantile_forest.py` |
| 9.4–9.5 | Pixel-wise QRF on ΔT, marginal quantile and exceedance maps | `statistics/pixel_qrf.py` |
| 9.6 | Coverage, PIT, CRPS, synthetic-truth test | `statistics/calibration.py`, `experiments/controlled_field_benchmark.py` |

## Experiments

| Experiment | Chapters | Command | Runs where |
| --- | --- | --- | --- |
| E1 Baseline: released data set fields as realizations | 10.5, 11.2 | `subsurface-uq-release25` | compute machine |
| E2 MC vs LHS vs RQMC, PCE, Sobol | 8.3–8.5, 11.2 | `subsurface-uq-release25-rq1 --config configs/rq1.thesis.yaml`, `subsurface-uq-release25-gaussian-pce --config configs/rq1.thesis.yaml --qoi roi --n-modes 24 --degree 2 --n-train 300 --n-validation 50 --output run_output/thesis/e2_pce/pce`, then `subsurface-uq-thesis run E2 run_output/thesis/e2_pce/pce.npz` | compute machine; the Sobol step runs anywhere |
| E3 LGCNN vs PFLOTRAN | 11.3 | `python examples/qrf_5080/pflotran_check.py run/report/pairs` | compute machine with PFLOTRAN |
| E4 Pixel-wise QRF vs per-pixel empirical quantiles | 9.4–9.6, 11.4 | `python examples/qrf_5080/workflow.py --stage ensemble --n 1200` (conditioned on 4 synthetic boreholes), then `subsurface-uq-thesis run E4 --ensemble run_output/qrf_5080`, optionally with `--reference-field run_output/qrf_5080/ensemble/reference_kriging_mean_T.npy` | ensemble on the compute machine; the QRF step needs no LGCNN |
| E5 Risk products: exceedance maps, plume length | 8.6–8.7, 11.5 | part of E4: exceedance maps from the pixel-wise QRF; plume length from a scalar QRF on run-level k features (`plume_length_metrics.csv`) | as E4 |

E2 uses `configs/rq1.thesis.yaml`: the synthetic two-pump site of E4 (prescribed
pumps and pressure through the config's `scenario` block, no prepared RUN inputs),
the same input law (5080 marginal, 250 m squared-exponential covariance, 70 KL
modes) and the same four boreholes. Receptors lie 50 m, 150 m and 300 m downstream
of the second pump and 50 m to the side; the ROI is the E4 window.
`configs/rq1.example.yaml` is a debug example on RUN_1.

The whole pipeline also runs without weights: `python examples/quickstart/run.py`
(conditioned sampling, Monte Carlo through an analytic stand-in, plug-in QoIs, maps).

The PCE step of E2 reads input law, scenario and QoI cells from the same config.
`--qoi roi` (mean warming over the E4 window), `receptor:I` or `field`.
Exact conditioning on the four boreholes leaves `modes − 4` posterior coordinates;
a degree-2 PCE on 24 modes has 231 terms, on all 70 modes 2 278 terms.

### E4 in detail

The QRF is trained on n LGCNN runs of one borehole layout. One training row is
one grid point of one run, and the target is ΔT = T − T_ref. T_ref is the pixel-wise
mean (or `--reference median`) of the n runs. With `--reference-field`, a single LGCNN
prediction on the kriging-mean field is used instead. The gap between the two
references is reported. The marginal distribution at a grid point is the forest's
conditional distribution averaged over `--mixture-fields` input fields. These
fields need no LGCNN run. The truth is the per-pixel empirical distribution of
`--n-truth` held-out runs. RMSE against the truth is reported per quantile level
and for the exceedance map, for budgets n, against per-pixel empirical quantiles
from the same n runs. The truth itself is noisy (q0.01 from 600 runs rests on
about six values); `--truth-bootstrap` (default 100) reports its noise floor, drawn
as a dashed line in the figures.

Plume length (E5) is a joint property of the whole field, so the pixel-wise
marginals cannot give its distribution. E4 therefore fits a scalar QRF on the n
plume lengths with run-level k features (pump, neighbourhood, downstream line,
window patches), mixes it over the same input fields and compares its quantiles
with the empirical quantiles of the n plume lengths.

Run time: one fit takes a few minutes with the defaults (200 trees, 100 mixture
fields, 80 × 64 window). The default design (4 budgets × 5 repetitions) takes
about 1–2 hours on 4 threads.

## Legacy studies

`subsurface_uq/experiments/legacy/` keeps the Perlin proof of concept, historical
run recovery, training-provenance audit, Munich workbook and borehole studies,
covariance orientation and measurement-model checks. They still run, with
`python -m subsurface_uq.experiments.legacy.<module>`, but are no longer console
scripts.
