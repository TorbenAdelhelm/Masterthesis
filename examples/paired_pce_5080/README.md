# Paired polynomial chaos pilot for LGCNN 5080

The pilot estimates temperature uncertainty for a local region downstream of a pump. It uses three archived PFLOTRAN simulations of Perlin permeability with different pump layouts. This allows a check on other runs. It cannot isolate the effect of repeatedly changing permeability at one fixed site.

For repeated draws at the same two-pump site, use the [conditional KL dimension study](conditional_kl.md).

For conditional Gaussian fields with different correlation lengths and orientations,
use the [Gaussian covariance study](gaussian_study.md). It checks inputs against
archived Perlin patches and runs the frozen 5080 checkpoints with automatic CUDA selection.

Use the [stage-wise replay](stage_uq.md) to trace these same weighted draws through
CNN1, the centre and outer streamline channels and the temperature network.

For weighted temperature maps, plume-area and peak distributions, sensitivity and a PCE benchmark, use the [standalone permeability UQ report](permeability_uq.md). The direct estimate requires only the cached sample package.

To compare two learned field representations, a latent map and kernel ridge regression, see the [paired autoencoder workflow](latent_bridge.md). It uses the two existing caches and runs without a simulator.

To estimate surrogate error with a small number of new solver runs, see the [input–error coupling study](error_coupling.md). It fits the signed discrepancy alone.

## Run from the repository root

Install the project with the geostat extras. The commands below assume an activated Python environment. The full replay needs the 5080 checkpoint assets specified by `configs/frozen_temperature.random_k.by_reference.yaml`, the matching `data/synthetic_release/prepared_temperature` inputs and the raw dataset. The dataset is read in place. No PFLOTRAN installation is needed.

```powershell
python examples/paired_pce_5080/run.py --dataset "data/Trainingsdaten/5080/dataset_giant_100hp_varyK"
```

After the first successful replay, refit and regenerate the report from the saved pairs with

```powershell
python examples/paired_pce_5080/run.py --reuse-pairs
```

The default destination is `run_output/paired_pce_5080`. Rerunning replaces results in that folder. Pass `--out DIRECTORY` to keep a separate experiment. For a cached run, that directory needs a copy of the complete `pairs` subfolder. The runner also accepts `--budget` (default 20) and `--dimension` (default 5). A degree-two expansion in d dimensions needs at least (d+1)(d+2)/2 linearly independent design rows. The linear correction needs at least d+1. Use more rows than this minimum to assess stability.

## How the pairs are constructed

| Archived case | Role | Eligible pump regions |
| --- | --- | ---: |
| RUN_1 | Fit copula and polynomial coefficients | 82 |
| RUN_2 | Validation | 84 |
| RUN_4 | Test | 87 |

1. Read permeability, initial pressure and material IDs at time zero and temperature at 27.5 years from each `pflotran.h5`. Check the prepared inputs against the raw data. Replay the frozen 5080 LGCNN on the full 2560 × 2560 grid with the case's own pump layout and pressure. The 2227 × 2227 prediction begins at zero-based row and column 166.
2. Scan injection cells in row-major order. Keep complete non-overlapping 64 × 33 input windows with one pump and complete temperature labels. Input offsets are `[-8,56) × [-16,17)` in rows and columns. The output window is `[1,41) × [-8,9)`, covering 40 × 17 cells at 5–200 m downstream. Both temperatures use the same physical cells. The geometric filter never consults temperature.
3. Each pair consists of the same input's 5080 prediction and PFLOTRAN label. The discrepancy is signed, **PFLOTRAN minus 5080**. Subtracting a single fixed reference temperature from outputs for other permeability inputs would also include the physical response to changing permeability.

The local windows share the flow solution within each run. Heat from sources outside a patch can reach it. Twenty paired regions represent a simulated labeling budget within one run. They do not provide twenty independent physical realizations. Central-window replay errors in `pairs.json` measure a different area from the near-pump errors in `metrics.csv`.

## Model and uncertainty

- Fit a truncated normal to pooled log10 permeability from RUN_1 by marginal maximum likelihood with bounds from `inputs/settings.yaml`. Transform its fitted CDF to Gaussian scores. Keep five leading directions of the uncentered score second moment and normalize each cell's loading vector to unit length. Those directions capture 99.94% of the training score second moment before normalization. This measures input reconstruction, with no guarantee of temperature accuracy.
- Project the archived Perlin fields onto those loadings by least squares. For generation assume independent standard normal coordinates ξ. At cell j, generate `K_j = F_K⁻¹(Φ(v_jᵀξ))` where F_K is the bounded lognormal CDF. The fitted copula approximates a distribution of local Perlin patches. The projected coordinates need not actually be independent Gaussian samples.
- Fit a quadratic orthonormal Hermite PCE L to all 82 local 5080 fields. Fit a linear PCE D to the discrepancy for 20 regions selected without labels using seed 5080. Use `T̂(ξ) = L(ξ) + D(ξ)`. Compare with raw 5080, raw 5080 plus the mean signed discrepancy map, raw 5080 plus D, L alone and a linear fit directly to the same 20 PFLOTRAN fields.
- The combined constant coefficient gives mean temperature. The sum of squared nonconstant **combined** coefficients gives cell variance, including twice the covariance between L and D. For the regional mean, average the coefficients spatially first. Use 100,000 Gaussian draws for percentiles and a Monte Carlo check.
- For one known pump-cell permeability, transform its value to score z and apply `ξ′ = ξ + v(z − vᵀξ)`. This enforces the value exactly in the reduced copula. The observed value comes from the archived Perlin map, standing in for an exact observation. It is not a measured borehole. The conditional field moments use the empirical covariance of the conditioned polynomial basis.
- Repeat the correction with 100 subsets of RUN_1. Separately use 8,192 draws per test or validation pump to estimate 5th–95th percentile intervals, coverage, width and empirical CRPS for **regional mean temperature**. The prior interval is common to all pumps. Each conditional interval uses only that pump's permeability. These intervals omit model error, uncertainty in fitted coefficients and unresolved flow. Repeated subsets share data and cannot establish statistical significance.

## Inspect the saved results

Open `LGCNN_5080_Paired_PCE.pdf` in the output directory. Detailed files are relative to that directory.

| File | Contents |
| --- | --- |
| `pairs/pairs.json` and `pairs/RUN_*.npz` | Provenance, hashes, cell centers, permeability, 5080 and PFLOTRAN temperatures |
| `results/model.npz` | Copula factors, bounds, Hermite indices, coefficient arrays and indices of paired regions |
| `results/summary.json` and `results/audit.json` | Fit diagnostics, uncertainty, repeated subset and interval results |
| `results/metrics.csv` and `results/regions.csv` | Errors and individual regional means for six methods |
| `results/RUN_*_predictions.npz` | Projected coordinates and six sets of temperature fields |
| `results/moments.npz` | Prior field mean, variance and components, plus conditional mean and variance for the first RUN_4 pump |
| `results/samples.npz` | Gaussian coordinates, mean temperatures, example generated inputs and PCE outputs |
| `results/intervals.csv` and `results/subset_trials.csv` | Individual prediction intervals, scores and errors for each subset |

To draw new local inputs and outputs, run Python from the repository root with `src` on the module search path.

```python
from pathlib import Path
import numpy as np
from subsurface_uq.experiments.paired_pce_audit import load_fit

copula, pce, _ = load_fit(Path("run_output/paired_pce_5080/results"))
x = np.random.default_rng(42).standard_normal((32, copula.dimension))
k = copula.generate(x)              # (32, 64, 33) in m²
temperature = pce.predict(x)        # (32, 40, 17) in °C
xc = copula.condition_one(x, (8, 16), 2.4e-10)
kc, tc = copula.generate(xc), pce.predict(xc)
```

## What the pilot establishes

RUN_4 field RMSE was 0.632 °C for 5080, 0.616 °C after adding the mean discrepancy map, 0.661 °C for the combined PCE and 0.755 °C for the linear PFLOTRAN-only PCE. The combined PCE beat raw 5080 in 31 of 100 subset trials. One known cell narrowed mean interval width from 1.44 to 0.67 °C, while coverage fell from 87/87 to 72/87. About 2.8% of prior draws predicted a regional mean below the initial 10.6 °C. These values remain visible in the results.

The new draws are predictions of the polynomial. No new PFLOTRAN labels exist for these draws. To validate uncertainty at one site, fix the layout, boundary conditions and observation support, draw multiple independent whole fields, run 5080 on each and PFLOTRAN on a nested subset, and reserve separate paired fields for testing. The reusable `PairedHermitePCE.fit` accepts coordinates, low-fidelity fields, paired row indices and matching high-fidelity fields for that design.
