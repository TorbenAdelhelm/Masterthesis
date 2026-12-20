# Compact output fields and rare-event probabilities

These are two separate additions. Neither changes the original completed
study, its conditional permeability law, or the LGCNN weights. Kernels and
observation counts remain separate cases.

## 1. Held-out output representation

```bash
python -m subsurface_uq.experiments.legacy.output_representation \
  --study-dir run_output/reference_study/RUN_4 \
  --case RUN_4_gaussian/truth-0000/balanced-000/n-0128 \
  --output-dir run_output/output_representation/RUN_4_gaussian_n128 \
  --region 186 578 186 260 --threshold-C 10.9 \
  --max-rank 128 --generated-samples 4096 --threads 4
```

No model assets or new LGCNN queries are needed. The command verifies the
temperature checksum and uses native output cells, without spatial
decimation. The region is half-open `[row0,row1,column0,column1]`. This pilot
limits a region to 150,000 cells to bound memory; choose a region explicitly.
Output must be outside the source study and fresh.

Whole realizations are split 60% fitting, 20% rank validation, 20% final test.
Snapshot POD fits only the training fields. Candidate ranks are 2, 4, 8, 16,
32, 64, 128, 256, bounded by the requested rank and numerical rank. The
smallest candidate whose validation reconstruction RMSE is at most 10% of
validation QoI SD for BOTH regional mean and affected area is selected. If
none passes, the maximum rank is reported with a failed reconstruction flag.
This tolerance is an explicit pilot choice, not a geostatistical standard.

The proposed random field is

```
T_r(x) = training_mean(x) + sum_j scale_j * Z_j * mode_j(x)
Z_j independent N(0,1).
```

POD scores are uncorrelated in the fitting data. Independence and Gaussianity
are additional modeling assumptions. Omitted covariance is reported; no
independent pixel noise, temperature clipping or background correction is
silently added. The output-only law does not condition on future permeability
readings or supply a mapping from input coordinates.

The final untouched test fields assess raw mean temperature, raw maximum
temperature, area above the absolute threshold, and joint spatial events.
Projected test QoIs help distinguish reduction error from Gaussian-law error.
For excursion analysis, nested candidate regions are fitted pointwise
probability superlevel sets. Region definitions and rank are fixed before
final testing. The joint event requires EVERY cell of the candidate region
to exceed the threshold. Empty regions are recorded and excluded from the
figure. Individual Wilson intervals use whole-field test indicators and do
not include fitted-model uncertainty or correct for multiple region queries.

Outputs: portable `report.html`, PNG and vector PDF figures, numerical NPZ,
QoI CSV, fitted regional model, definitions/split/metrics JSON and checksums.
No generated full-field ensemble is retained. Synthetic Gaussian draws do
not add independent LGCNN evidence.

### Completed illustrative case

RUN_4, Gaussian kernel, 128 observations, 500 native model outputs. Region
`[186,578,186,260]`, 29,008 cells at 5 m (0.7252 km²), threshold 10.9 °C.
Seed 2026111701 gives 300 fit / 100 validation / 100 test fields. Of the
candidate ranks up to 128, rank 128 meets the specified reconstruction
criteria and retains 99.279% of training field variance.

| Quantity | Held-out LGCNN | Gaussian model |
|---|---:|---:|
| Regional mean temperature, ensemble mean | 10.873 °C | 10.864 °C |
| Regional mean temperature, ensemble SD | 0.0627 °C | 0.0642 °C |
| Affected area, ensemble mean | 0.2972 km² | 0.3062 km² |
| Regional maximum, 95th percentile | 11.999 °C | 11.666 °C |
| Cells below 10.6 °C, pooled fraction | 0% | 10.538% |

The projected held-out maximum has 95th percentile 11.910 °C, showing that
both truncation and the assumed Gaussian coefficient law affect maxima.
Good regional averages and retained covariance do not establish a reliable
joint temperature law or tail model. This one adaptively selected region
does not establish performance across RUNs, kernels or observation counts.

## 2. Rare-event importance sampling

### Exact reference demonstration

The report also runs 200 independent repetitions at each combination of
event probability 0.01, 0.001, 0.0001 and budget 256, 1024, 4096. The
univariate standard-normal reference has a known analytical answer. Mapping
it to the fitted Gaussian regional mean supplies temperature units, but does
not validate LGCNN tails. At p=0.001 and N=1024 the recorded seed gives:

- direct MC RMSE 0.000955; 30% of estimates are zero;
- defensive importance sampling RMSE 0.0000649;
- approximately 14.7-fold smaller RMSE on this exact reference problem.

These repetitions demonstrate the estimator. They are not new permeability
fields or new LGCNN evaluations.

### Native conditional-law runner

This separate command plans a real LGCNN comparison:

```bash
python -m subsurface_uq.experiments.legacy.rare_event_importance \
  --study-dir run_output/reference_study/RUN_4 \
  --case RUN_4_gaussian/truth-0000/balanced-000/n-0128 \
  --output-dir run_output/rare_event/RUN_4_gaussian_n128 \
  --region 186 578 186 260 --input-cell 480 1120 \
  --quantity mean_temperature_C --event-level 11.05 \
  --shift -3 --samples 256 --replicates 1
```

The point and shift are declared experimental choices, not an optimum or a
promise of increased precision. This produces a plan for 256 fresh MC and
256 fresh IS evaluations. Add `--execute --model-config PATH` and, if needed,
`--model-asset-root PATH` to run with matching weights, upstream code and
RUN-specific fixed inputs. Increase independent replicates for a credible
efficiency comparison. This native tail pilot has NOT been executed in the
reported local study.

For current conditional log-permeability Y with mean m and covariance C,
choose a point functional H(Y) and its posterior variance v>0. The shifted
component samples `Y' = Y + lambda*Cov(Y,H)/sqrt(v)`; it leaves exact
observations fixed. Define `z=(H(Y')-E(H))/sqrt(v)`. The defensive proposal
uses 10% original-law draws and 90% shifted draws, with likelihood weight

```
w = 1 / (0.1 + 0.9 * exp(lambda*z - lambda^2/2)).
p_hat = mean(w * 1[Q(F(10^Y')) > event_level]).
```

This targets the original full conditional Gaussian law, including nonlinear
temperature events. It needs no Gaussian output approximation or KL
truncation. The denominator is the MIXTURE density even on original-law
draws. The estimator is not self-normalized. Weights are at most 10.

Only seeds, scalar QoIs, events and weights are checkpointed. Repeating the
identical command resumes complete evaluation records. A changed plan or
model context is rejected. Inspect weight mean, event ESS and independent
replications before claiming precision. A normal interval is withheld below
20 weighted effective events; zero hits never establish zero probability.

## Outlook

- RQ1: repeated equal-budget MC–RQMC comparison after validating input coordinates.
- RQ2: source-connected plume geometry and more efficient tail proposals when needed.
- RQ3–RQ4: independent-coordinate or grouped Sobol attribution, interaction analysis,
  with validated scalar PCE/GP approximations only if they reduce repeated costs.
- RQ5: expected output-variance reduction under hypothetical future measurements.
- RQ6: paired LGCNN–PFLOTRAN discrepancy and robustness of risk classifications.

References: [Bolin & Lindgren](https://arxiv.org/abs/1612.04101),
[Owen, importance sampling](https://artowen.su.domains/mc/Ch-var-is.pdf),
[Hesterberg, defensive mixtures](https://doi.org/10.1080/00401706.1995.10484303).
