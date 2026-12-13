# Paired permeability and temperature representations for 5080

The experiment learns two field autoencoders and a map from the permeability
code to the temperature code. The goal is to preserve the response to each
input and the weighted distribution across inputs. The temperature target is
the frozen LGCNN prediction at 27.5 years with two pumps. This measures
emulation of 5080 under the chosen permeability model. It does not validate
the physics against observations or a simulator.

## Fit and compare

Use the repository root with the project environment active. Prepare the
[rank-ten KL pilot](conditional_kl.md) and the [coupling inputs](error_coupling.md)
for the same site, generator, pressure and model. Only the preparation stage
of the coupling workflow is needed. The comparison reads the saved predictions
without running 5080 or PFLOTRAN.

~~~bash
python examples/paired_pce_5080/latent_bridge.py fit --pilot run_output/kl_pilot --root run_output/error_coupling --out run_output/bridge-5080
~~~

Choose a new output directory for each run. Omit `--out` for an automatically
created directory in `run_output/latent_bridge`. The default is CPU with one
thread. For GPU training, pass `--device cuda`. Kernel ridge fitting uses
the CPU. Use `fit --help` for the network sizes, loss coefficients and seed.

* Training uses the pilot's training rows. Both weighted spatial bases,
  field scales, context normalization and latent kernel widths come from
  these rows. Use at least as many training pairs as `--components` (24 by default).
* Validation uses the separate rank-ten pilot validation rows. The best
  reconstruction checkpoint for each codec and the best paired temperature
  checkpoint for each map are selected every ten epochs and at the final epoch.
* Testing uses only the random propagation draws from the coupling package.
  Axis designs and solver validation tasks are excluded. The code checks
  metadata, regenerates coordinates and weights from the full proposal,
  verifies each pilot permeability digest, checks the stored coupling ROI and
  rejects shared input rows. The supplied 80/24 pilot and 256 propagation
  draws are an existing benchmark. Reusing them for method development
  makes a new independent test necessary for final model selection.

## What is compared

The networks see an 80 × 64 window at 5 m resolution. The baseline uses the
ten KL coordinates, which describe the larger parent input. The first
autoencoder works on log10 permeability in m². The other reconstructs absolute
temperature in °C. Both use a weighted, centered spatial SVD followed by
two SiLU hidden layers in each encoder and decoder. Each field is scaled
by its weighted RMS vector norm after centering. The codes have six and
eight components by default. The dimensions may differ.

For this fixed layout the default context is log10 permeability at the upstream
pump, ROI row 8 and column 32, standardized with training moments. Both codecs
receive this quantity from the input field. It is also available at inference.
The decoder can use this covariate directly. Use `--context none` for the
unconditional control. A rolled-code diagnostic keeps context fixed and
breaks the latent pairing to check whether the mapper contributes information.

| Output | Method |
|---|---|
| `ridge` | KL kernel ridge with an unpenalized intercept |
| `ridge_kkl` | Same fit refined with an output-field KKL penalty |
| `ae` | Two deterministic conditional autoencoders and a learned map |
| `cvae` | Two conditional variational autoencoders and a learned map |
| `cvae_kkl` | Same frozen variational codecs and initial map, plus temperature-code KKL |

The kernel control reproduces the previous fixed mixed representation.
It concatenates the normalized regional projection with 0.02 times all ten
coordinates. Its Gaussian kernel uses exp(−distance² / 0.5²), the ridge
coefficient is 0.001 and the output KKL weight is 1 with alpha 0.1.

The variational codecs use independent diagonal Gaussian encoders and a
standard normal prior. Training minimizes reconstruction error plus
`--beta` times the conditional Gaussian KL. After pretraining both codecs
are frozen. The mapper F uses the posterior mean codes of the paired fields.
Both map variants start at the same weighted training centroid. For each
pair the objective includes

1. Squared distance from F(zK) to the observed temperature code zT,
   divided by the total weighted training variance of zT.
2. Squared field error of the decoded mapped code, scaled by the temperature
   training energy and `--field-weight`. The orthogonal part outside the
   decoder basis is constant during fitting. Evaluation measures every cell.
3. For the KKL variant, `--kkl-weight` times the directed regularized
   kernel KL from the weighted reference codes zT to the weighted mapped codes.
   The Gaussian width is the median training temperature-code distance.

The decoder passes gradients to F without changing its own weights.
The two distributions compared by KKL occupy the **same temperature
latent space**. This compares the distribution of posterior mean codes
across the input ensemble. The likelihood weights carry the permeability
uncertainty. Sampling additional encoder noise would measure a different
source of spread.

## Use a saved model

Provide an NPZ with `permeability_m2` of shape (n, 80, 64) and a vector
`weights` of length n with normalized nonnegative masses. Supply only
the target ensemble. Use the same physical layout, units and ROI ordering.
Pressure, generator, bounds, time and layout cannot be inferred from a raw
array. Validate new settings separately.

~~~bash
python examples/paired_pce_5080/latent_bridge.py predict --checkpoint run_output/bridge-5080/cvae_kkl.pt --inputs new_inputs.npz --out run_output/new_predictions
~~~

The prediction path needs no temperature labels, training cache or original
5080 assets. It uses posterior means and writes `prediction_uq.npz` and
the input and checkpoint hashes. For a minimal replay of the held-out fields
create `new_inputs.npz` with the following code.

~~~python
from pathlib import Path
import numpy as np
from examples.paired_pce_5080.coupling_inputs import load_samples

plan, data = load_samples(Path("run_output/error_coupling"))
first = len(plan["tasks"])
np.savez("new_inputs.npz", permeability_m2=data["permeability_m2"][first:],
         weights=data["ensemble_weights"])
~~~

The package API also accepts a user-supplied matrix of standard normal
variates via `LatentBridge.forward(k, context, noise=...)` for encoder
sensitivity checks. Pass the raw context, before standardization.

## Read the results

* `metrics.json` contains provenance, configuration, selected epochs,
  explained training energy, weighted reconstruction and mapping errors,
  output KKL, distribution summaries and representation diagnostics.
* `direct_uq.npz` and each `*_uq.npz` contain paired fields and their
  weights, weighted mean, variance, SD, 5th/50th/95th percentiles,
  exceedance probabilities, peak and area samples. Areas use cells
  strictly above 11.1 and 11.6 °C, at 25 m² per cell.
* Each neural checkpoint contains both codecs, the mapper and training
  normalizers. The ridge NPZs store dual coefficients and centers. Use
  `latent_baseline.predict` with the ten input coordinates for these controls.
* Lower UQ score is better. The five equally weighted terms are mean-map
  and SD-map RMSE divided by RMS reference SD, probability RMSE divided by
  RMS Bernoulli SD, and weighted Wasserstein-1 errors for peak and area
  divided by their reference SDs. The area term averages both thresholds.
  An undefined normalization produces a null score. The variance ratio
  targets 1. Always examine individual errors alongside the composite.
* Weighted centered kernel alignment (CKA) and matrix relative entropy
  compare within-domain similarities on common row indices. Each Gram
  matrix uses its own median width. They answer a different question from
  KKL on samples in a shared feature space. The latter uses cross-kernel
  entries. Compare latent KKL only within a common frozen representation.
  The output KKL uses the same temperature bandwidth for all candidates.

For a reproducibility check run `python -m pytest tests/test_latent_bridge.py`.
Repeat with several `--seed` values before drawing conclusions. All generated
fields and checkpoints belong in private run directories.

### Methods

* [Chazal, Korba & Bach (2024), regularized kernel KL, equations 2 and 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/3918dd28e51ce20c38c8a1c05758e4a0-Paper-Conference.pdf)
* [Kornblith et al. (2019), similarity of neural representations](https://proceedings.mlr.press/v97/kornblith19a.html)
* [Sohn, Lee & Yan (2015), conditional latent-variable models](https://proceedings.neurips.cc/paper_files/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html)
