# Does the input prior stay inside the training data of LGCNN 5080?

The thesis propagates an input distribution through a frozen network. The spread of the output
should come from the inputs, not from fields the network has never seen. This page compares the
prior with the training data and the network's behaviour on both. Being inside the training
distribution does not make the network accurate; that is a separate question.

## What 5080 was trained on

- **One field.** Both networks learned from 82 944 overlapping 256 x 256 patches of RUN_1
  (Step 3 log: `82944:1:1`). RUN_2 was used for validation, RUN_4 for testing.
- **Permeability:** Perlin noise with a 711 m lattice, scaled in log10 k to 1.02e-11 to 5.10e-9 m².
  Over all cells of the three fields log10 k has mean -9.62 and SD 0.41 (RUN_1: -9.68 and 0.44).
- **Pressure:** the same head gradient, -0.003 along the rows, everywhere.
- **Pumps:** 100 per field with 0.00024 m³/s and 15.6 °C. In RUN_1 the median distance to the
  next pump is 523 m. Two pumps have a neighbour within 150 m downstream and 50 m sideways, none
  within 25 m sideways.

Pressure, injection rate and temperature of the thesis scenario equal the training values, and k
stays within the range. Two inputs differ: the spatial law of k, and the pump pair (100 m apart
along the flow), which is rare in the training data.

## Permeability

`examples/qrf_5080/prior_support_check.py` reduces every 256 x 256 patch to eight numbers and
measures its distance to the RUN_1 patches. New Perlin fields set the limit that 5 % of patches exceed.

| Fields | Patches beyond the limit |
| --- | ---: |
| RUN_2, RUN_4 (held out) | 4 %, 7 % |
| `thesis_5080` (250 m Gaussian kernel, SD 0.52) | 67 % (62 to 71) |
| `training_5080` (new) | 21 % (17 to 25) |
| `matern32_lognormal` | 100 % |

Conditioning on four boreholes does not change this (68 % and 20 %).

![Prior and training data](figures/prior_support.png)

`thesis_5080` differs in two ways. Its SD is too large. Its correlation decays to zero, while the
Perlin correlation turns negative near 480 m, so 1.28 km patches of the prior are high or low as a
whole twice as often as in training (SD of the patch mean 0.21 against 0.10). No Gaussian kernel
fixes this: over 150 to 300 m and SD 0.36 to 0.46 the best share was 38 %.

`training_5080` uses the kernel `perlin5080`, `J0(h) exp(-(0.3 h)^2 / 2)` with 180 m, and the
measured mean and SD. It stays a Gaussian field, so borehole conditioning works unchanged.
The remaining 21 % reflect that a Gaussian field varies more from patch to patch than
Perlin noise on a regular lattice. The least-squares fit to the correlation gives 198 m; 175 to
185 m matches the small-scale roughness better.

## Behaviour of the network

104 LGCNN runs, two pumps, 80 x 64 pump window. The Darcy velocity is a steady finite-volume
solution of the same 576 x 544 problem.

| | RUN_1 (training) | RUN_2/4 (held out) | `thesis_5080` | `training_5080` |
| --- | ---: | ---: | ---: | ---: |
| Runs | 8 | 24 | 24 | 24 |
| Velocity error of Step 1, relative to the velocity SD (median) | 0.33 | 0.50 | 0.55 | 0.45 |
| Cross-flow recovered (median) | 79 % | 62 % | 63 % | 68 % |
| Runs above 5 °C warming | 4 | 5 | 6 | 4 |
| SD of maximum warming [°C] | 1.55 | 1.02 | 0.99 | 0.81 |
| SD of area > 1 °C [m²] | 6 400 | 7 000 | 8 500 | 7 000 |

- The errors with `thesis_5080` are not detectably larger than on held-out fields of the training
  generator (Mann-Whitney p = 0.42 for the velocity error, 0.94 for maximum warming). Within
  `thesis_5080` the velocity error does not grow with the distance to the training patches
  (Spearman -0.06).
- Warming above the physical 5 °C and too weak cross-flow also occur on held-out and even training
  fields. They are weaknesses of the network, not signs of unusual k fields.
- With one pump instead of two on the same 12 fields, runs above 5 °C fall from 2 to 0 (held out)
  and from 4 to 1 (`thesis_5080`). The close pump pair contributes to the overshoot.
- The area SD with `thesis_5080` is 1.2 times that of held-out fields (95 % interval 0.9 to 1.8).

With 24 runs per group only large differences would show. The comparison cannot exclude a moderate
effect of unusual inputs. A second limit is the training set itself: one field.

## Use in the thesis

Decision of 2026-12-31: the thesis ensembles use `training_5080`. The finished ensembles with
`thesis_5080` stay as the sensitivity case for the choice of prior. The workflow default is
unchanged, so the prior is named in every command:

```bash
PRIOR="--prior configs/priors/training_5080.yaml --asset-root run_output/gaussian-assets"
python examples/qrf_5080/workflow.py --stage ensemble --n 1200 $PRIOR --unconditional --out run_output/qrf_5080_uncond_v3
python examples/qrf_5080/workflow.py --stage ensemble --n 1200 $PRIOR --out run_output/qrf_5080_cond_v3
python examples/qrf_5080/conditioning_study.py $PRIOR --baseline run_output/qrf_5080_uncond_v3 --out run_output/conditioning_study_v3
```

`configs/rq1.thesis.yaml` (E2) still describes the old prior.
