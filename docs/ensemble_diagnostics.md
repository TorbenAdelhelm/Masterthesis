# Nonlinear dependence and simultaneous spatial bands

This read-only companion analysis uses **one completed conditional-field case**.
It needs the retained temperature ensemble and, for the input screen, all paired
numerical log-permeability previews and prediction records. It makes **zero
LGCNN calls**, needs no trained weights, and writes a portable HTML report,
scientific PNG figures, CSV tables, definitions and compressed native bands.
The main dashboard is unchanged; the reusable numerical functions are separate
from this report and can later be connected to its region controls.

## Run one configuration

From an installed repository on Linux:

```bash
python -m subsurface_uq.experiments.ensemble_diagnostics \
  --study-dir run_output/reference_study/RUN_4 \
  --case RUN_4_gaussian/truth-0000/balanced-000/n-0128 \
  --output-dir run_output/ensemble_diagnostics/RUN_4_gaussian_n128 \
  --region 186 578 186 260 \
  --quantity mean_temperature \
  --threshold-C 10.9 \
  --grid 8 --permutations 1999 --threads 4
```

Use the actual completed study directory. The case is a relative directory,
not a browser-generated ID. The output directory must be fresh and outside
the source case. Source checksums and preview/prediction pairing are verified.
Open `report.html` from the output directory; keep it with the `figures/` folder
and linked numerical files when transferring the report.

`--region ROW0 ROW1 COL0 COL1` uses half-open **native output-cell indices**.
Omit it to use the entire output. The input screen can target raw regional
`mean_temperature`, `max_temperature` or `exceedance_fraction`. The last counts
native cells above the absolute `--threshold-C`, using float64 reductions of
the stored raw temperatures. Kernel cases remain separate. Alternative grids
are 4, 8, 12 or 16 patches per side. `--analysis sensitivity` or
`--analysis bands` runs only one part.

## Input dependence screen

For patch j and realization i, X_ij is the mean saved numerical log10(K/m²)
at preview sites in that patch. It is **not a native-resolution patch mean**.
All rows preserve the original pairing with the selected scalar output Q_i.
This reproduces the spatial feature convention of the existing linear screen.

The new score is normalized biased RBF-HSIC, also called centered kernel
alignment. With H = I − 11ᵀ/N:

```
A_j = H K_j H,      B = H L H
score_j = <A_j, B>_F / (||A_j||_F ||B||_F)
```

The Gaussian kernels use `exp(-distance²/(2 sigma²))`, where sigma² is the
median positive off-diagonal squared distance, fitted separately to each input
feature and the scalar target. Constant input features are excluded; a constant
target cannot be ranked. This detects both linear and nonlinear dependence.
It does not prove that a relationship is nonlinear or that a patch causes a
given fraction of temperature variance. Correlated patches can share scores.

The comparison map shows Pearson R² and HSIC with **separately labelled scales**.
The values are not interchangeable. Whole-field target permutations give
`p=(1+null scores >= observed)/(B+1)`, followed by Bonferroni correction across
usable features. With 64 patches and 1,999 permutations, the smallest possible
adjusted p is 0.032. Small permutation budgets may make adjusted significance
unattainable; scores remain useful exploratory summaries. Independent halves
of the draw identities produce separate rankings for a stability diagnostic.

An output region or target selected after inspecting these fields makes this
an **exploratory screen**. The p-value adjustment does not cover an interactive
search over regions, quantities, feature definitions or kernel assumptions.
Preview features may miss thin structures. A nonlinear-capable dependence score
is not an optimal-measurement criterion or a replacement for controlled model
experiments.

Reference: [Da Veiga, Global Sensitivity Analysis with Dependence Measures](https://arxiv.org/abs/1311.2483).

## Simultaneous field bands

The bands always use the **entire fixed native output domain**, even when a
smaller region is used for input screening. Whole realizations are randomly
split once using a recorded seed. Defaults for 500 fields are:

- 200 fitting fields for pointwise mean m(x) and sample SD;
- 150 calibration fields for one maximum-residual cutoff;
- 150 untouched test fields for observed coverage.

Let s(x) = max(fitting SD(x), 0.01 °C), fixed before calibration. For each
calibration field:

```
S_i = max_x |T_i(x) − m(x)| / s(x)
k = ceil((N_cal + 1) (1 − alpha))
c = k-th smallest calibration score
L(x) = m(x) − c s(x),     U(x) = m(x) + c s(x)
```

The scale floor is explicit and configurable with `--scale-floor-C`; it avoids
unstable standardization near nearly deterministic cells. It is not fitted on
the test set. The finite-sample order statistic is not an interpolated quantile.
Too few calibration fields for a finite cutoff causes a clear error.

For exchangeable fields from this **same conditional input law and frozen
model**, split-conformal reasoning gives marginal containment probability at
least 1−alpha for one new complete model-output field, over calibration/new
field draws, conditional on the independent fitting set. It does not guarantee
that every particular calibrated band has that population coverage. It does
not require Gaussian temperatures or independent pixels.

The comparison pointwise bands use the same k-th order statistic **at each
cell separately**. Both are evaluated on exactly the same untouched fields:
the report distinguishes average cell coverage from complete-field containment
and reports an exact binomial interval for the latter. A pointwise 95% band
can contain very few complete high-dimensional fields. More conservative joint
bands can be substantially wider. This is a result to inspect, not something
to hide by selecting a favourable split or reducing the domain afterwards.

At absolute threshold t, let A_in={x:L(x)>t} and A_out={x:U(x)>t}.
Whenever the simultaneous band contains T, it follows that

```
A_in ⊆ {x:T(x)>t} ⊆ A_out.
```

The report visualizes these sets and their unresolved boundary zone. They are
model-conditional excursion envelopes, not independently calibrated physical
plume boundaries. Lower and upper bounds themselves need not be realizable
temperature fields. They are not clipped to a background or displayed
percentiles. The report uses blue–red for temperature bounds/means, sequential
blue for widths, and categorical colours for containment/envelope membership.

Reference: [Diquigiovanni et al., Conformal Prediction Bands for Multivariate Functional Data](https://arxiv.org/abs/2106.01792).

## Resources and limits

The exact kernel screen stores O(P N²) numbers (about 128 MB for 64 patches and
500 draws, plus construction/permutation buffers). Input kernels are released
before spatial-band processing. The band calculation streams fitting/test
fields and tiles calibration rows, rather than copying the whole ensemble.
The output stores native summary/bound maps and scalar split diagnostics,
not another set of 500 fields. A full source integrity scan and native band
processing necessarily read the retained temperature data from disk.

These are **input-law/frozen-LGCNN output diagnostics**. They do not quantify
network-weight uncertainty, covariance-parameter uncertainty, physical model
discrepancy, geological validity, or historical measurement-location recovery.
Calibrating simultaneous coverage of synthetic model outputs is distinct from
using conformal intervals to calibrate LGCNN error against independent physical
or observed reference temperatures.

## First completed case

The local RUN_4 Gaussian/128 study used all 500 paired realizations and the
previously defined output rectangle `[186,578) × [186,260)` for the input screen.
Its raw regional mean temperature is 10.86755 °C, with sample SD 0.06458 °C.
With 64 input patches, the leading HSIC patch is `p01-03`, also the leading
linear patch: HSIC 0.09467 and Pearson R² 0.13251. These score values have
different definitions. Independent halves share four of the leading five
patches; the Spearman correlation of the complete rankings is only 0.215,
so agreement among leaders should not be presented as a stable full ranking.
The region was selected interactively, and all significance summaries are
exploratory.

For the independent 200/150/150 split, pointwise 95% bands have mean test-cell
coverage 95.46%, but contain 0/150 complete native test fields. The simultaneous
band contains 143/150 complete fields (95.33%; exact binomial 95% interval
90.62–98.10%). Its average width is 5.98 °C versus 0.27 °C pointwise. The
native-grid 10.9 °C excursion envelope is almost entirely unresolved. Thus the
simultaneous method demonstrates whole-field coverage and its cost in width;
this first construction does **not** give a useful resolved plume boundary.
Do not tune the split to conceal this limitation. A predeclared regional or
spatially aggregated target could be a separate, more focused next analysis.

No model calls were made. The report and native maps require approximately
40 MB, without copying the original 500 temperature/permeability fields.
