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
| 9.6 | Coverage, PIT, CRPS, synthetic-truth test | `statistics/calibration.py` (incl. `quantile_forecast_scores` for E4), `experiments/controlled_field_benchmark.py` |
| 11.1 | Sampling validation: boreholes, histogram, variogram | `sampling/ensemble_validation.py`; `examples/qrf_5080/workflow.py --stage validate` writes `validation/sampling_validation.{json,png}`; RQ1 stops if a sample misses a borehole by more than `conditioning_tolerance_log10` |

## Experiments

| Experiment | Chapters | Command | Runs where |
| --- | --- | --- | --- |
| E1 Baseline: released data set fields as realizations | 10.5, 11.2 | `subsurface-uq-release25` | compute machine |
| E2 MC vs LHS vs RQMC, PCE, Sobol | 8.3–8.5, 11.2 | `subsurface-uq-release25-rq1 --config configs/rq1.thesis.yaml`, `subsurface-uq-release25-gaussian-pce --config configs/rq1.thesis.yaml --qoi roi --n-modes 24 --degree 2 --n-train 300 --n-validation 50 --output run_output/thesis/e2_pce/pce`, then `subsurface-uq-thesis run E2 run_output/thesis/e2_pce/pce.npz`; variants: see below | compute machine; the Sobol step runs anywhere |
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

### UQ report: GRF and all QoIs as one PDF

After the E4 ensemble stage, one command writes `uq_report.pdf` (plus
`qoi_summary.csv`/`.json` and a ZIP) with the conditioned GRF input, its validation,
temperature mean/SD/quantile maps, exceedance maps for 0.1 °C and 1 °C with their
Monte Carlo error, the receptor distributions and fan charts, plume length, ROI mean
warming, maximum warming and the area above 1 °C, each with the convergence of its
quantiles against n:

```bash
python -m subsurface_uq.thesis.uq_report --ensemble run_output/qrf_5080 --out run_output/thesis/uq_report
```

With 1 200 runs the standard error of every exceedance probability is at most
0.5/√1200 ≈ 0.014. The report takes a few minutes and needs no LGCNN.

### E2 variants: correlation length and borehole count

Section 11.2 asks how the output spread depends on the correlation length and the
number of boreholes. The variants reuse the E4 site and generator, so each one is
an ensemble of the E4 workflow (300 runs, about 1 hour each on the compute machine):

```bash
W="python examples/qrf_5080/workflow.py --stage ensemble --n 300"
$W --scales 150 150 --out run_output/e2_variants/cl150_b4
for b in 0 2 8 16; do $W --boreholes $b --out run_output/e2_variants/cl250_b$b; done
python -m subsurface_uq.thesis.e2_variants --out run_output/thesis/e2_variants \
  --ensemble cl250_b4=run_output/qrf_5080 --ensemble cl150_b4=run_output/e2_variants/cl150_b4 \
  --ensemble cl250_b0=run_output/e2_variants/cl250_b0 --ensemble cl250_b2=run_output/e2_variants/cl250_b2 \
  --ensemble cl250_b8=run_output/e2_variants/cl250_b8 --ensemble cl250_b16=run_output/e2_variants/cl250_b16
```

It writes `variants.csv`/`.json` (input SD in the borehole region, output SD in the
window and plume, area with P ≥ 0.5 and uncertain area 0.05 < P < 0.95, plume-length
quantiles) and two figures. The 250 m / 4-borehole baseline reads the first 300 runs
of the E4 ensemble. 25 m is left out: the E3 pair check found LGCNN 5080 errors of
2–5 times the ensemble spread there, so its spread would measure the surrogate's
failure. All variants share the hidden true field per correlation length (same
`--borehole-seed`), so more boreholes means more data about the same site.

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

Conditional calibration (Sections 9.6 and 11.4): for 50 held-out truth runs
(`--calibration-runs`) and 200 plume pixels each (`--calibration-pixels`), the
forest's predictive distribution given that run's own k field is scored against
the run's LGCNN output, on 99 quantile levels: coverage of the central 50 % and
90 % intervals, PIT histogram and CRPS. The baseline is the per-pixel empirical
distribution of the n training runs, which ignores k; `crps_skill_vs_empirical`
= 1 − CRPS_QRF / CRPS_empirical says how much the k features sharpen the
prediction. Results are in `calibration_metrics.csv`, `results.json`
(`calibration`) and `pit_histogram.png`.

Run time: one fit takes a few minutes with the defaults (200 trees, 100 mixture
fields, 80 × 64 window). The default design (4 budgets × 5 repetitions) takes
about 1–2 hours on 4 threads.

## Legacy studies

`subsurface_uq/experiments/legacy/` keeps the Perlin proof of concept, historical
run recovery, training-provenance audit, Munich workbook and borehole studies,
covariance orientation and measurement-model checks. They still run, with
`python -m subsurface_uq.experiments.legacy.<module>`, but are no longer console
scripts.
