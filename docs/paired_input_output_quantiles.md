# Paired quantiles and input uncertainty levels

The input-influence workspace now has two views: **Region ranking** and
**Paired quantile comparison**. They use the same configuration and selected
output region. Individual draws always retain their input/output pairing.

## Use the dashboard

1. Select a case and an output region (or the entire output), define the
   reference, intensity and QoI, and analyze the output region.
2. Under **Input influence → Region ranking**, screen input regions and click
   a patch of interest.
3. Switch to **Paired quantile comparison**. Use that patch, the entire input,
   exact rectangle coordinates or a rectangle drawn on the conditional mean
   input map. The output selection stays fixed.
4. Choose the input statistic and quantiles, then **Compare paired fields**.
   Defaults are 0.50, 0.75 and 0.99. No new model inference is required.
5. Inspect **Nearest individual paired draws**, with temperature, excess or
   deviation from the full-ensemble mean. Open native output images when
   needed. Switch to **Neighbouring quantile groups** for output SD, mean
   excess, mean difference or cellwise exceedance probability. The table below
   each row reports the current regional QoI and event, using native-cell
   reductions. Changing the QoI or event limit reuses saved reductions.

The full-ensemble baseline and selection details are expandable. The input
statistic CDF, actual sample indices, interpolated quantiles, probability-band
bounds, ties, band counts and tail counts remain available. Export JSON and
display-grid numerical arrays for further analysis.

It is also possible to browse a custom/full input region without first
screening influence. Conditional-pilot export requires the verified input-law
context supplied by influence screening.

## Definitions

Let Y_i(s) = log10(K_i(s)/m²), i = 1,...,N, at the saved input preview sites in
the selected region B. Available ranking statistics are:

    RMS deviation: sqrt(mean_s [Y_i(s) - mean_j Y_j(s)]²)
    Spatial SD:    sqrt(mean_s [Y_i(s) - mean_s Y_i(s)]²)
    Spatial variance: spatial SD squared.

The first ranks the realized departure from the pointwise empirical ensemble
mean. The other two describe spatial contrast within an individual field.
They do not give each realization a separate pointwise uncertainty: the
conditional law determines the input covariance across realizations.

Quantiles are empirical scalar quantiles with linear interpolation. For each,
the closest existing draw is selected, with stable sample-index tie breaking.
Its entire matching output is shown. This is not a cellwise quantile field,
and the selected output need not have the same quantile in any output QoI.
Tied or constant statistics can select the same draw more than once; the
dashboard reports this rather than inventing samples.

With band width w, a group contains scores between empirical quantiles
max(0,p-w/2) and min(1,p+w/2), including all boundary ties. Bands may overlap.
If a very narrow band contains no actual draw, the nearest draw is used and
the exported result records that fallback. SD needs at least two draws.
Groups below 30 draws carry a limited-precision flag. Wilson intervals are
exploratory Monte Carlo summaries; they do not correct for estimating the
input cutoffs or interactively selecting regions and events.

Inputs use all-draw numerical previews (96 × 96 in the completed study).
Only preview sites actually inside the region contribute; an empty sampled
region is rejected. This can miss fine structures. Outputs use the matching
native ensemble: regional QoIs include every native selected cell, while map
moments are computed on an explicit display grid (192 × 192 by default).
Individual native output PNGs preserve native resolution. Map colour scales
are shared across quantile rows; signed differences are centred on zero.

These comparisons are observational. Other input regions also differ among
draws, so they do not isolate a causal effect of B.

## Genuine changes in uncertainty

The expandable **Test different input uncertainty levels** control exports a
separate experiment. It observes the latent Gaussian regional aggregate

    Z_B = mean(Y(s): s in S_B)

through independent Gaussian noise with variance tau². Up to 256 explicitly
listed input preview sites are used. For larger selections, deterministic
subsampling is recorded in the plan; it does not pretend to observe every
native cell or every site used in the browsing statistic.

If the current aggregate variance is v, its posterior variance after the
noisy reading is v*tau²/(v+tau²). For a requested retained SD fraction f,

    tau² = v*f²/(1-f²).

The defaults f = 0.50, 0.75, 0.99 are **fractions of remaining aggregate SD,
not quantiles**. They do not prescribe those reductions at every input cell.
Each information level conditions complete correlated fields consistently
with the existing exact readings. Already-known aggregates are rejected
before model evaluations.

The pilot propagates fresh baseline and nested conditional draws through the
matching frozen LGCNN. Its output maps report

    conditional SD(s) = sqrt(E_z[Var(T(s) | D,z)]).

Input SD maps follow the analytical conditional Gaussian covariance. Output
maps estimate average within-reading variance; pooling all conditional draws
would instead recover the original marginal variance. SD changes subtract
the fresh baseline and retain positive Monte Carlo deviations. The numerical
output QoI target and its variance-reduction intervals remain separate from
the display maps. No Gaussian assumption is imposed on temperatures.

One candidate at the default 64 baseline + 3 levels × 8 future readings ×
16 conditional draws requires 448 new model evaluations. It is a pilot budget;
increase it before interpreting small differences as meaningful.

Export the plan and run on the Linux machine with matching model assets:

```bash
python -m subsurface_uq.experiments.goal_oriented_conditioning \
  --study-dir run_output/reference_study/RUN_4 \
  --plan uncertainty-level-plan-c06.json \
  --output-dir run_output/conditional_pilots/RUN_4/c06_levels \
  --model-config configs/frozen_temperature.by_reference.auto.example.yaml \
  --model-asset-root . \
  --execute
```

Use the actual study and Linux asset paths. Without `--execute`, validation
and preparation run without inference. Transfer the small output directory,
then select `confirmation_result.json` **and its PNGs** in the dashboard's
pilot file picker. JSON alone provides numerical results; PNGs enable maps.
The dashboard checks the source, regions, reference, target, aggregate sites,
requested levels and completed result rows. The runner verifies matching
model assets. Locally loaded results are displayed as supplied.

The runner saves only reduced results, provenance, PNGs and display-grid
statistics in `spatial_products.npz`, with a checksum ledger. Full input/output
ensembles are not saved. The existing one-noise-level pilot remains supported.

## Verification

For RUN_4/Gaussian/128, the leading input patch contains 144 saved sites. With
500 draws and the RMS-deviation statistic, q = 0.50/0.75/0.99 selected sample
indices 30/126/394. Default bands contained 50/50/30 draws; the upper 1% had
only five. Input scores and every group SD map were independently checked
against the saved arrays. The comparison took about two seconds after native
output analysis, with no new inference. The full input domain (9216 preview
sites) and native image downloads were also checked through the live API.

Tests cover ties, sparse groups, scalar definitions, reference subtraction,
native geometry, shared colour scales, pairing/integrity, source preservation,
cache reuse, quantile controls and pilot-result matching. Conditional levels
and spatial products were checked against a Gaussian analytical surrogate,
including the distinction between average conditional variance and pooled
variance. Full LGCNN uncertainty-level pilots have not been run locally.
