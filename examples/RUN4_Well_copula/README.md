# RUN_4 conditional Gaussian copula with a well-derived marginal

This is a matched sensitivity experiment. It studies which temperatures the frozen
LGCNNs produce when we change the permeability distribution. Realism needs
independent evidence. There are no matching PFLOTRAN labels for these maps.

## Reproduce the pilot

Run from the repository root with the repository Python environment
(Python 3.10+ and the geostat extras). The commands read the existing local
study archives listed below. They do not download data or change checkpoints.

    .\.venv\Scripts\python.exe examples/RUN4_Well_copula/validate.py
    .\.venv\Scripts\python.exe examples/RUN4_Well_copula/study.py
    .\.venv\Scripts\python.exe examples/RUN4_Well_copula/metrics.py

Outputs go to run_output/RUN4_Well_copula. The required local inputs are
run_output/run_recovery/RUN_4/inputs/manifest.json, run_output/run4_buffer_holdout
(wells.csv and fits.json), run_output/RUN4_Nugget_split (g100 arrays, metadata,
checks_5080.json and checks_5082.json, summary.csv and holdout_summary.csv),
run_output/RUN4_Noise/data/manifest.json for checkpoint hashes and window origins,
the two original model releases and the prepared RUN_4 pressure and pump data.
The noise study contributes no permeability values to the copula.

## Statistical model

Use the 55 registered interior wells, including the two readings below the
historical lower bound. Let y be log10(k in square metres). The lognormal
baseline uses Q(p) = mean(y) + sd(y) Phi_inverse(p). The empirical variant
linearly interpolates Q through the sorted distinct readings, assigning a group
of count c with b smaller observations probability (b+c/2)/n. Equal readings
share one score. Extend the outer line segments to probabilities 1e-10 and
1-1e-10, holding that value beyond these guards. This is a tail assumption
from sparse data. It does not impose the historical permeability bounds.
All wells receive equal weight. Clustering could bias this marginal.

For each family set z_i = Phi_inverse(F(y_i)). Condition a standard Gaussian
field exactly on these scores, then set k(x) = 10^Q(Phi(Z(x))). The Gaussian
copula has correlation (1-a) exp(-d²/(2 L²)) + a exp(-d²/(2 l²)).
The two scenarios use l = 25 m or 100 m. We reuse L and a from the training
wells' original residual fit as scenario parameters. On the full data these
are 6337.86 m and 0.66010. All of the former nugget is assigned to a spatial
component with finite range. There is no independent well error or added grid
noise. These choices do not establish the true short scale or a noise-free
measurement process. The percentages describe latent Gaussian variance only.

To pair draws, standardize the archived q=100 lognormal realization and update
it using R(grid,wells) R(wells,wells)^(-1) (new_scores - old_scores_at_wells).
This leaves its conditional Gaussian residual unchanged. Archived inputs are
float32. The code checks that all well readings are reproduced after the
back-transform to within 1e-7 log10 units. Changing Q changes the conditioning
scores as well as the back-transform. The raw permeability covariance and
final map histogram need not agree between scenarios.

## Checks and reporting

The study reuses the four archived seeds for each length and verifies hashes
of inputs, historical controls and each release's files. The same 2560 x 2560
grid at 5 m resolution goes to 5082 and 5080 with their own normalization and
velocity conventions. The temperature crop is [766,1794) in both axes.
temperature_summary.csv contains unclipped spatial means of cellwise sample
variances over four fields (divisor 3), including the paired temperature gap.
Data for draw 0 are shown in the figure. The variance maps use every draw.
Do not infer prediction accuracy from low variance. Extreme model outputs can
dominate these summaries, and permeability may exceed model training ranges.

Validation uses the same three 2 km block folds with and without a 500 m buffer.
The effective locations are continuous for validation and mapped to 5 m cells
for simulation. Marginals use only training wells. Long length and score weights
come from archived training-only fits. The independent benchmark keeps the
training marginal and omits spatial correlation. A local length of 0 in the
validation files denotes this benchmark. The predictive distribution of a
withheld log permeability is the conditional Gaussian score transformed through
Q. The predictive mean and continuous ranked probability score are evaluated
with 8192 midpoint quantiles and checked against 4096. Predictive intervals
use the exact transformed 5th and 95th percentiles. holdout.csv and
holdout_summary.csv contain individual predictions and aggregate metrics.
This is a paired exploratory comparison using the same 55 wells, with no
separate test set for selecting the best scenario.
