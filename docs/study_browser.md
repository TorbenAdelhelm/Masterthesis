# Temperature QoI analysis browser

## Guided workspace

The spatial workspace separates three tasks: **Choose an area**, **Choose a
measure**, and **Review results**. The initial page shows only the map and area
selection. The measure step explains average warming, peak warming and affected
area in plain language. Other measures and the temperature reference are under
**Reference & additional measures**.

**Assess a limit** is optional. Enabling it reveals the regional-measure limit
and adds exceedance probability to the result. A cell threshold used to define
affected area or a cellwise probability map is a separate setting, with its own
label. Both retain the original strict comparison and native-precision semantics.

Results begin with the expected value, modeled central 90% range and SD across
realizations. The default histogram retains all draws; a cumulative view is
available alongside it. **Statistical detail & interpretation** contains mean
MCSE, the approximate mean interval, variance and optional probability bounds.
Modeled realization spread is explicitly distinguished from Monte Carlo error.

The **Spatial view** fits a regional statistical map to the selected bounding
box without changing the selection, cell geometry or numerical resolution.
Input relationships, connected areas and prospective model experiments remain
available as deliberate follow-up analyses. The **Field library** initially
shows the paired permeability and temperature fields; reference errors and
deviations are expandable. Its uncertainty-map mode shows one chosen statistic
at a time.

**Session** in the upper-right utility menu provides the existing JSON
export/import. Setup still autosaves in browser storage and the URL, including
the current workflow step, limit-assessment choice and chart representation.
No new dependencies, external fonts or hosted services are required.

## Following a region through the analysis

The result tabs keep **Distribution**, **Spatial view**, **Input relationships**
and **Model experiments** directly accessible. **More analyses** contains
**Variance & SD details** (with the spatial map alongside the numerical
summary) and **Connected areas**. The active secondary analysis stays named
in the menu. Rectangle summaries report physical area as well as cell counts.

Connected-area results offer **Analyze bounding rectangle**. This selects a
new shared region and invalidates the previous numerical results. The rectangle
can include cells that fail the cluster rule; it is not the exact cluster mask,
and its event probabilities must be recomputed.

After screening input relationships, **Plan a localized scan inside this
patch** carries the highlighted input bounds into the experiment setup while
preserving the selected output region and temperature definition. The setup
shows its evaluation budget before preparation: 257 calls for 4×4 patches,
16 draws and one background, or 1,025 for 8×8. Preparation and export do not
run the model. Top-five frequencies are omitted for completed scans with five
or fewer patches because they cannot meaningfully distinguish their rankings.

## Restorable sessions and shared output regions

The **Analysis session** panel automatically saves setup metadata in this browser
and in the current URL. Refreshing or reopening the URL restores the output region,
independent input selection, selected configurations, temperature reference,
intensity, regional quantity, event limit, decision settings and analysis view.
Paired-quantile selections and model-experiment setup are retained as well.
Use **Export session JSON** and **Restore session JSON** to transfer a setup to
another browser serving the same study. Sessions validate the study identity,
model revision, case inventory and grid geometry before applying any settings.
Invalid or incompatible imports leave the current setup intact.

Sessions contain setup metadata. Numerical results, active jobs, native ensembles
and imported pilot results are excluded. After restoring, use **Analyze selected
region** or **Load results** to reload results from the verified saved
study. A restored session never starts new LGCNN evaluations.

Spatial analysis, configuration comparisons and the legacy region editor use one
shared output selection. Editing its point, rectangle or polygon invalidates
results for the previous region. Input-domain selections remain independent and
survive switching back to the temperature domain.

Use **Compare this region** (or open Configuration comparisons from an output
analysis) to carry the current region, reference, quantity, cell intensity and
event limit into comparisons. The current case starts checked; select any
additional configurations in step 2. These comparisons use the same numerical
spatial reader, including custom fixed references, case-specific ensemble means,
draw-specific means and within-field variance/SD quantities. The reference is
reported above the comparison, and numerical exports retain its definition and
per-case reference temperatures. **Open region in spatial analysis** returns to
the shared geometry and transferred definition. Comparison-only integrated excess
uses an explicitly identified regional-mean view when opened in spatial analysis.

Regression checks: `node tests/js/test_analysis_sessions.js` exercises restoration
in fresh runtimes, URL/local persistence, incompatible imports, independent input
selections, shared-region edits, exact comparison request definitions and rejection
of results from an obsolete region.

The spatial workspace also provides [output-targeted input-region screening
and conditional confirmation](output_targeted_input_influence.md). After
analyzing an output region, open **Input influence** to inspect the paired-draw
association map and ranking stability, export a conditional pilot, and inspect
completed pilot results.

The same workspace now supports [paired input/output quantile comparisons](paired_input_output_quantiles.md):
select an input patch, draw a custom input rectangle or use the entire input,
then compare actual paired draws and quantile-group output SD/risk maps.
Separate uncertainty-level pilot plans test genuine information changes.

The reorganized **Output distribution → Input relationships → Model
experiments** workspace also provides a [localized perturbation scan](localized_input_scan.md),
including search expansion, patch refinement, explicit model-evaluation
budgets and imported response/SD/risk maps. The output region editor folds
away during input and experiment analysis, with the selected scope retained.

Use the saved numerical results of a **completed** controlled-field study to
create a richer, offline analysis browser. This is postprocessing: it loads no
LGCNN, draws no new permeability samples and does not modify the source results,
their original browser or their integrity ledgers. Model weights, upstream code
and the original Linux paths are not needed.

From the repository root, with the project environment active:

```bash
python -m subsurface_uq.visualization.study_dashboard \
  --study-dir run_output/linux_import/RUN_4
```

The result is `run_output/linux_import/RUN_4_browser/index.html`, with analytical
exports and statistical-map previews in the same new directory. The module form
works without reinstalling the CLI when running the checked-out source. After
installing the updated package, `subsurface-uq-study-browser` is equivalent.

Serve **both sibling folders** for browser use:

```bash
python -m http.server 8765 --bind 127.0.0.1 \
  --directory run_output/linux_import
```

Open `http://127.0.0.1:8765/RUN_4_browser/`. The original browser images and
native arrays are linked relatively in `../RUN_4/`; retain both folders when
moving this viewer. Scalar analyses and newly generated summary maps are
embedded or retained in the new browser directory. No external JavaScript,
web fonts or network services are used. The local HTTP server supports canvas
image inspection and downloads consistently across browsers.

## Guided analysis: region → configurations → analysis

The primary `?view=lab` page uses three steps. The top navigation opens the guide, field gallery, documentation or advanced study views. Global filter bars and the process diagram are removed from the main guide.

1. **Region.** Start from an existing receptor/ROI quantity, choose the entire output, load a named region, or draw a point/rectangle/polygon. Select the quantity to calculate for each complete temperature realization. The preview case controls only the map used for drawing; it does not choose the analysis cases. Temperature metrics remain limited to the recorded output crop. Full input context is available for locating a region.
2. **Configurations.** Tick individual cells in the kernel-by-reading-count table. Header checkboxes select a whole row or column, with mixed states shown for partial selections. Select all or clear the selection explicitly. Only checked cases are requested; an empty selection cannot continue. Hidden truth/layout controls appear when the dataset offers more than one.
3. **Analysis.** Inspect the selected distributions, input/output response, reference changes or decision risks. One result view is shown at a time. For distributions, choose draw/quantile comparison or empirical CDF; mixed kernel/count selections also offer a quantile matrix. The highlighted case controls the compact numeric summary and matched-field example. Back buttons and the step indicator return to the setup.

The chosen region, quantity and number of cases remain visible above the results. Region definitions and checked case identities are kept when navigating back. Reload restores lightweight setup metadata, without duplicating the native ensembles in browser storage. Custom-region results can be reloaded from the numerical reader/cache; existing scalar quantities are immediately available.

| Analysis view | Purpose |
| --- | --- |
| Distributions | Observe center, spread and shape using one representation at a time, on a common scale. |
| Input & output | Relate remaining analytic log-permeability variance to the propagated output width. |
| Changes | Compare mean shifts, spread ratios and empirical Wasserstein distance against an explicit reference; inspect MC precision separately. |
| Decision risk | Apply a scalar limit and inspect separate case probabilities, confidence bounds and severity. |

Methods, definitions, kernel parameters and full numbers are expandable. Matched realizations and exports remain available in the analysis step. Individual case selection supports a targeted analysis without processing every kernel/count combination.

An input law does not specify a normal output law. The actual object is the equal-weight empirical distribution of complete frozen-LGCNN fields, P̂_T=(1/N)Σδ_Ti. A fixed Q produces P̂_Q=(1/N)Σδ_Q(Ti). The JSON export preserves separate cases, weights, sample indices, quantity/region definitions, native scalar values and precision, input laws, verified analytic input summaries, and references to the native field arrays and their integrity ledgers. Array URLs are relative to the browser directory; keep the source and browser folders together.

Click a draw to trace its matched permeability input, temperature output and scalar value. The paired example uses the saved preview atlas and identifies the different native input/output extents. White circles mark exact synthetic readings. It adds no model call.

Custom regions request only the comparison cases currently needed; the backend reuses cached results and reduces missing native regions in bounded batches. The client accumulates compatible case results for the same region and criteria, so switching comparison frames retains distributions already obtained. Input metadata enrichment verifies only the small input-summary ledgers and preserves prior numerical reductions.

Nested exact conditioning reduces Gaussian input covariance, but also shifts its mean. For nonlinear propagation, output spread and risk need not contract for each realized reading sequence. The observed count trend is not an expectation over future measurement outcomes. More independent hidden fields/layouts are needed for that outer interpretation. Input RMS SD means the square root of average pointwise conditional variance in log10 coordinates, not the spatial variability of one field or the MC error of its mean.

## Interactive receptors and spatial regions

For drawing custom receptors/regions and calculating native-cell quantities,
start the local study server instead of the static server:

```bash
python -m subsurface_uq.visualization.study_server \
  --study-dir run_output/linux_import/RUN_4 --port 8766
```

Open `http://127.0.0.1:8766/RUN_4_browser/?view=lab` for the guided workflow.
The server refreshes the viewer when it starts; restart it and reload the page
after updating the browser code. For the additional spatial workspace described
below, use **Advanced analyses → Spatial workspace** or `?view=regions`.
Model weights and
upstream LGCNN code are not loaded for this operation. The server refreshes
the dashboard's HTML/CSS/JavaScript while preserving the verified numerical
analysis and existing decision reductions. It listens on loopback only.

1. Select the covariance kernel, observation count and comparison mode. With multiple outer truths/layouts, select those explicitly as well.
2. Start with **Entire output**, which selects every native temperature cell. Click **Full input context** to inspect the full permeability domain; the available temperature window is highlighted. This changes the display, not the analysis mask. **Focus output window** magnifies the input within that window.
3. Click a **Point**, drag a **Rectangle**, or place **Polygon** vertices. Finish a polygon with the button or Enter; undo a vertex or cancel its draft with Escape. Selections remain fixed across the ensemble. **Zoom to region** magnifies the selection without changing its mask or creating finer source data; **Reset zoom** restores the domain view. Draw controls appear only for individual input/output realizations.
4. Review the active risk event and probability budget. Expand **Edit decision criteria** to set temperature quantity/direction/limit, affected-cell warming threshold, allowed affected fraction, and the event used for risk-conditioned maps. The criteria are illustrative, not regulatory.
5. Use **Analyze selected case** to calculate only the current configuration, or **Compare filtered cases** to request the count/kernel comparison. Results use saved arrays, with no new LGCNN queries. Native cells are processed in bounded batches and region results are cached.
6. Name and save regions under **Region name, saved selections and coordinates**. This also contains exact output-grid rectangle coordinates and original receptor/ROI presets.
7. Explore four result tabs; changing a tab does not reread the ensemble:

| Result tab | Purpose and representation |
| --- | --- |
| Distribution | Empirical CDF and individual draws for a chosen region-level quantity, with explicit definition, units, event highlighting and hidden-reference/limit markers where applicable. |
| Decision & comparison | Four aligned event probabilities, selected-event case comparison and adjusted confidence bounds. Severity and joint scatter are expandable. |
| Spatial patterns | One selected map at a time, its definition, units, local colour limits and event count when relevant. Conditional means and their MCSE are distinguished. |
| Precision & data | Output-percentile interval versus mean-estimation interval; expandable quantile precision, sample-budget diagnostics, all statistics and definitions. |

Per-draw CSV and complete analysis JSON remain available beside the result tabs. The settings export includes study/reference identity, region, criteria and the analyzed case identities, counts, truths, layouts and sample budgets. Pair CSV with JSON to retain all metadata. The settings file is a reusable analysis specification, not an additional-sampling command.

The primary navigation separates the custom **Spatial workspace** from **Field gallery** and **Preset study analyses**. Preset pages explicitly refer to the original receptors and fixed study regions; they do not silently inherit a drawn region. Detailed original analyses and exports remain accessible. Above-budget, unresolved and within-budget screens have distinct restrained colours, supported by numerical bounds and a stated probability budget.

Coordinates are zero-based native output cell-edge coordinates `[column,row]`.
Images use the original viewer's vertical flip: row zero is at the bottom.
For the RUN_4 study, the 2560² input and 1028² output have symmetric offsets
of 766 cells per axis; input selections are translated to this output frame.
Selections wholly or partly outside the available output are rejected rather
than clipped. Rectangles select cell centers inside half-open bounds; polygon
boundaries include centers lying exactly on an edge. Self-intersecting polygons
and selections containing no cell centers are rejected. No georeferenced
coordinate system or temperature prediction outside the crop is inferred.

Each draw yields mean, maximum and minimum signed warming, affected area,
affected fraction and integrated positive excess over the selected native
cells. Point receptors use one native cell. Warming subtraction and point/peak
threshold comparisons preserve the native floating precision; regional means
use float64 accumulation and comparisons. A region is an evaluation domain,
not an additional permeability observation or an intervention on the field law.

Risk events are temperature violation, affected-fraction violation, their union
and intersection, evaluated on aligned realizations. Exact probability bounds
are adjusted over the four events and requested cases. Temperature severity
and full per-draw values are retained in the JSON/CSV. Conditional region maps
select complete realizations by the chosen event. They describe association,
not causation; MCSE concerns estimation of the selected conditional mean.

All scalar quantities and areas use the full native selection. Region maps
evaluate up to 192 sampled cells per axis inside its bounding box, with cells
outside a polygon transparent; their numeric arrays include native row/column
indices. Local map scales are labeled and must not be mistaken for shared
cross-case scales. A point needs no spatial detail map. Zero event counts omit
conditional maps; fewer than two event draws omit conditional MCSE. The native
temperature ensemble remains authoritative.

Calculations run asynchronously with progress feedback and bounded batches.
`regions_cache/` stores the selection, limits, source lineage, per-draw metrics
and map products with independent checksums. Repeated requests reuse these
results. Where a previously verified decision reduction still matches the
source ledger, size and modification time, a new query uses that lineage;
otherwise the native file is rehashed. `--verify-native` forces one full native
checksum check per case per server session. Hidden references are used only
when a recorded checksum is available and verified. The response records the
verification mode. The browser keeps saved selection definitions locally;
original study arrays and ledgers remain unchanged.

The server accepts only declared study cases and bounded JSON requests, rejects
cross-origin writes and paths outside the two study/viewer folders, and performs
one native-region job at a time. The static viewer continues to expose existing
analyses; arbitrary region calculations require this local numerical reader.

## Analyses and controls

- A **Joint & spatial risks** view with three explicit receptor/area presets,
  four aligned events (receptor, area, either, both), a quadrant scatter plot,
  threshold–area probability heatmaps and event-conditioned temperature maps.
  Joint risks and the displayed event maps always use the same declared preset.
- A decision-support view with editable upper or lower scalar limits, a chosen
  probability budget, exact probability bounds, violation severity and a CSV
  export. Default limits are illustrative scenarios, not regulatory limits.
- Separate kernel screens and their probability range, without pooling or
  probability weights; upper and lower 5% tail means (empirical ES95); an all-QoI
  observation-count matrix of SD reduction; and links from the five most adverse
  scalar draws to their input/output fields.
- Native-map spatial summaries: expected affected area; footprints with
  estimated cellwise exceedance probability at least 5%, 50%, or 95%; expected
  integrated positive excess; and the probability of any crop-cell exceedance,
  calculated from aligned per-draw areas.
- Separate covariance kernel, observation count, quantity, comparison, truth
  and layout controls. Comparisons retain separate laws and information states.
- All-draw scalar distributions, empirical CDFs, means, SD, 5th/50th/95th
  percentiles, central widths, mean Monte Carlo standard errors and approximate
  Student-t Monte Carlo intervals.
- Hidden-reference QoIs, signed mean-reference errors and empirical-ensemble
  CRPS. These are model-consistency references, not PFLOTRAN or measured truth.
- Paired sample-index scatterplots and mean-change Monte Carlo uncertainty,
  computed from paired differences rather than independent-case error formulas.
- Joint QoI scatterplots and sample Pearson correlation matrices, with constant
  quantities explicitly marked as having undefined correlation.
- Recorded receptor exceedance counts, exact Clopper-Pearson intervals,
  expected positive excess and excess conditional on an exceedance; warming-area
  distributions and a receptor-by-information-state probability matrix. Joint
  any/all-receptor events are calculated from aligned native receptor draws,
  preserving their dependence and original threshold arithmetic.
- Nested sample-budget diagnostics for means, SD, 5th/95th percentiles, interval
  width and mean MCSE; disjoint-half diagnostics; order-statistic Monte Carlo
  intervals for the population quantiles.
- Individual input/output overviews and distinct truth errors/deviations for
  every draw; native-resolution links for the originally retained subset.
- Shared-scale statistical maps derived from the saved native mean, SD,
  quantiles, central width, exceedance and severity arrays. Preview subsampling
  changes the display only; native arrays remain linked for downloading.
- CSV exports of all scalar draws and summaries, JSON analysis/provenance, and
  SVG downloads of the displayed scientific plots.

Receptor warming display subtracts the recorded background. Receptor CSV values
remain absolute temperatures; warming quantities remain anomalies. Area CSV
values remain in m²; the browser displays low-threshold large areas in km².
The scalar column names and display units are explicit.

## Numerical definitions and interpretation

For N iid draws, the sample SD uses denominator N-1 and MCSE(mean)=SD/sqrt(N).
The approximate mean interval is mean ± t(0.975,N-1) MCSE. It concerns a
conditional expectation, not a new temperature realization, and is not an exact
finite-sample guarantee for arbitrary non-Gaussian outputs.

For the population p-quantile, choose l=Binomial(N,p).ppf(0.025) and
u=Binomial(N,p).ppf(0.975)+1. The reported bounds are order statistics X_(l)
and X_(u), with l=0 and u=N+1 represented as unbounded endpoints. The binomial
coverage event is l <= H < u, where H counts observations below the population
quantile. This gives at least 95% coverage for continuous laws and conservative
bounds with ties. It is a quantile-estimation interval, not a temperature
predictive interval. Point quantiles use linear interpolation as in production.

Receptor risks are copied from `risk.json`, preserving the production's stored
float precision, strict threshold comparison and exact confidence intervals.
They are not recalculated from rounded display values or from the float64
scalar export. Warming area is all exceeding cells in the valid crop and does
not assert source-connected plume geometry.

For an editable limit L and displayed scalar X, the violation is X>L (upper)
or X<L (lower). Its loss is respectively max(X-L,0) or max(L-X,0). The browser
reports empirical probability, mean loss, loss MCSE, and mean loss among
violating draws. Receptor warming uses saved native float32 subtraction and
casts the threshold to that precision; other limits use saved scalar draws.

Decision bounds are two-sided Clopper-Pearson intervals with alpha=0.05/M for
M displayed cases. Bonferroni gives at least 95% simultaneous Monte Carlo
coverage for that fixed criterion and case set regardless of case dependence.
“Within tolerance” requires the upper bound <= the probability budget;
“Above tolerance” requires the lower bound > it; otherwise “Unresolved”.
Selecting limits after exploring outcomes has no simultaneous threshold-search
guarantee. These screens concern assumed models, not real-site compliance.
Different kernels have different synthetic readings, not a common observation
dataset; their probability envelope has no posterior probability weight.

ES95=(1/0.05) integral_0.95^1 Q_N(u) du for the empirical quantile function Q_N.
The lower tail mean integrates from 0 to 0.05. Fractional boundary weights retain
exactly 5% mass for arbitrary N and ties. At N=500, only 25 effective sample
ranks contribute; these estimates do not justify extreme-return-period claims.
SD reduction is 1-SD_conditional/SD_prior, undefined if prior SD=0. Negative
reductions are meaningful: a nonlinear output can become more variable for
particular revealed readings. This is not expected economic value of information,
which needs a loss function, measurement costs and outer future-reading draws.

Spatial summaries use every native cell. Expected area is cell area times summed
cellwise probabilities, checked against the mean saved affected area. A footprint
with estimated p>=0.95 is not a simultaneous 95% plume region. Integrated excess
has units °C m² (displayed °C km²); it is a modeled spatial warming burden, not
heat energy or cumulative exposure. Crop-level any-cell events use each draw’s
area >0, not a product of marginal probabilities. Cells are not independent.

Paired contrasts use aligned global sample indices within one trial and
compatible layout. Between kernels, both the law and its synthetic readings
change. Profiles are never pooled into a probability mixture. A single hidden
truth per law cannot establish repeated-truth calibration; correlated pixels
are not additional calibration trials. Nested convergence curves have no
exact population endpoint at N=500 and are not automatic convergence tests.

## Verification and resource use

### Interactive spatial analysis

Start the local reader to use the **Spatial analysis** workspace:

```bash
python -m subsurface_uq.visualization.study_server \
  --study-dir run_output/linux_import/RUN_4 --port 8778 \
  --spatial-cache-mb 512
```

The server refreshes the separate viewer; it never changes the frozen study.
Choose a configuration and input/output domain, then draw a point, rectangle
or polygon on the mean field. Entire-domain and exact rectangle controls are
also available. Coordinates use native cell edges in the selected domain;
rectangle upper bounds are exclusive. Input selections can extend beyond the
temperature crop. Output statistics always use all selected native cells.

For output fields, define excess `D_i(x) = T_i(x) - b_i` using one of:

- the recorded background temperature;
- a user-defined fixed temperature;
- one fixed mean over the chosen region and all fields in that case;
- each field's own regional mean (a within-field contrast).

The third reference is case specific: use a common fixed temperature when
absolute levels matter in configuration comparisons. The fourth makes mean
regional excess zero by construction; other functionals can still vary.
Select a regional quantity `Q_i`: mean, maximum or minimum excess, area/fraction
above the cell intensity, or within-field spatial variance/SD. The empirical
law is `N^-1 sum_i delta_(Q_i)` and the risk estimate is
`N^-1 count(Q_i > limit)`. The cell intensity and the regional event limit
are separate: an area quantity can ask whether the area warmer than 0.1 °C
exceeds 2 km². The view reports mean, SD, variance, upper quantile, ECDF and a
Wilson interval for that fixed event. JSON includes the chosen quantity,
units, limit, reference, region, per-field reductions and source lineage;
CSV retains aligned sample indices. Reanalyzing the same definition in
another configuration adds a separate comparison row, without pooling laws.

Distinguish three variances: sample variance of `Q_i` across fields, pointwise
temperature variance across fields, and spatial variance across cells within
one field. Area variance is displayed in km⁴; variance of the within-field
variance quantity has units °C⁴. Input views use saved analytical conditional
moments of log10(k/m²), not a claimed native 500-field permeability ensemble.

**Exceedance and spread workflow:** draw a region on the mean temperature field,
choose the reference and cell excess intensity (for example 0.1 °C), then
analyze it. The initial output view switches to cellwise exceedance probability.
The map estimates `P(T(x)-reference > intensity)` separately at each selected
cell; all/any-cell events describe different regional questions. The separate
regional quantity and event limit define the main `P(Q > limit)` card. Selecting
an affected-area quantity therefore does not redefine the cell intensity.

Use **Spatial display → Pointwise temperature / anomaly SD** or **variance**
for spatial uncertainty maps. The **Variance & SD** results tab reports mean
and maximum cell SD/variance and, for outputs, SD of the regional mean excess.
These are different measures: spatial dependence matters for the regional mean.
The main SD(Q) and Variance(Q) cards describe variability of the selected scalar
across complete fields. The within-field spatial SD quantity instead measures
contrast across cells separately in each realization. SD previews are derived
from the stored variance at display cells, without duplicating a native array
or making a new ensemble pass. Saved context SD is absolute-temperature spread;
analyzed SD applies the chosen reference, including per-realization centering.
Changing the region, reference or configuration invalidates old results and
resets any unavailable exceedance surface to mean-field context.

The RUN_4 Gaussian/128 case was checked with all 500 saved fields for rectangle
rows 200:800 and columns 240:760 (upper edges exclusive), 7.8 km². With the
10.6 °C background and strict warming >0.1 °C, mean affected area is
2.10506785 km², area SD 0.165386985 km², and P(area >2.2 km²)=133/500=26.6%.
The area limit is illustrative. Every native probability count matched an
independent reduction; maximum variance discrepancy was below 5e-16 °C².
The first local query took 30.1 s and a cached repeat 0.024 s on this machine;
these are measured examples, not a general runtime guarantee. This check
covered the service, generated page logic and numerical products. A fresh
interactive visual browser check was unavailable because app approval timed out.

Connected clusters use strict above/below rules on the native mean, variance
or cell exceedance probability, with 4/8-neighbour connectivity and a minimum
size. Every cell in a reported component meets the chosen estimated rule.
This does not mean every cell is simultaneously warm in every realization.
The optional joint scan evaluates `P(min_(x in cluster) D_i(x) > intensity)`
directly from aligned fields and reports an exact binomial interval. It
does not multiply cell probabilities. All/any-cell events for the evaluation
region are available too. Interactive cluster selection is exploratory;
intervals do not correct selection or multiple comparisons.

The input workspace can suggest up to ten **new** measurement locations:
greedy maximum conditional log-permeability variance on at most 4096 native
probe cells, updating the covariance after each hypothetical exact reading.
This uses the declared GP law and recorded synthetic observation geometry
(Gaussian-conditioning equations: Rasmussen & Williams, *GPML*, ch. 2).
The method is a bounded heuristic, not a globally optimal design or recovery
of historical measurement positions. Mean and output-risk updates require
actual future values and new conditional propagation. Input variance alone
does not establish usefulness for a nonlinear temperature-risk objective.

Output queries run one case at a time in batches of at most four fields,
retaining 2D moment/count products and scalar vectors, never the full ensemble
in working arrays. A fixed regional-mean reference needs two passes. Changing
only the regional quantity or its event limit reuses scalar vectors immediately;
cell-reference/intensity changes can require a native pass. Cluster thresholds
reuse native moment products; simultaneous events require an explicit extra
scan. The first native read checks source integrity unless an existing verified
reduction has unchanged source metadata. Display previews are at most 384 cells
per axis; component connectivity and numerical reductions remain native.
An evictable derived cache has a 512 MB default budget (64–8192 MB configurable),
excluding the source study and legacy exports. Memory-mapped OS file pages can
increase resident memory beyond the temporary-array size. No model is loaded.

The joint/spatial view defaults to warming >0.1 °C at each declared receptor,
area warming >1 °C exceeding 50,000 m² (0.05 km²), and a 5% probability budget.
These are illustrative decision criteria. Change them in a JSON list following
`configs/decision_criteria.example.json`, then run:

```bash
python -m subsurface_uq.visualization.study_dashboard \
  --study-dir run_output/linux_import/RUN_4 \
  --decision-criteria configs/decision_criteria.example.json
```

The first export makes a bounded-memory pass over each retained native
temperature ensemble. Areas use every cell and the production float dtype:
`A_tau=cell_area*count((T-background)>tau)`. The threshold grid includes
0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.25, 1.5, 2, 3 and 5 °C, the recorded
thresholds, and any additional preset thresholds. Native per-draw areas and
receptors are checked against saved scalar records. No new inference is run.

Receptor and area events are evaluated within each draw. Their union and
intersection retain dependence; four mutually exclusive scatter quadrants
(neither, receptor only, area only, both) sum to N. The joint table uses exact
probability intervals adjusted over the four events and displayed cases.
Heatmap intervals are pointwise exploratory bounds, not simultaneous bounds
over all tested thresholds and area budgets. Thresholds are discrete tested
values; the viewer does not interpolate probabilities between them.

Conditional maps show mean warming, its difference from unconditional mean
warming, and sample-based MCSE of the conditional mean. They are computed at
selected native cells (up to `--map-size` per axis), without spatial averaging.
Only the area calculation scans all spatial cells. Shared map scales span all
cases, events and presets. A zero event count produces no conditional map; a
single event draw produces no MCSE map; small subsets carry a precision note.
Differences describe association with the event, not a causal intervention.
Receptor and ROI markers use the recorded output-grid geometry.

Derived numerical arrays live in `decision_cache/`, with source hashes and
event masks; PNG previews live in `decision_maps/`. Rebuilds reuse caches only
when generator, criteria, background, grid, source ledger hash, source size and
modification time match. The derived cache checksum is verified. A cache hit
does not rehash the native source unless `--verify-full` is used; this distinction
is recorded in the analysis. The first reduction verifies the source checksum.
Changing criteria or map size invalidates that reduction. `--chunk-samples`
controls the batch size (default 8). `--skip-decision-views` exports the scalar
browser without a native ensemble pass. `--map-size 0` retains native area
reductions and joint risks but skips image previews. Studies without complete
native ensembles display an explicit unavailable state for these additions.

The new view exports the current joint-risk table and threshold–area grid as
CSV. Numerical conditional maps, native sampling indices and masks can be
downloaded together; these are sampled-cell arrays, not full native maps.

By default the exporter checks the hashes of every scalar record, used
statistical map and displayed browser image against the study's recorded
ledgers. Use `--verify-full` to hash every recorded artifact, including native
ensembles. This can read tens of GB. The mode and individual verified hashes
are recorded in `viewer_manifest.json`; partial verification is not reported
as a complete native-ensemble integrity audit.

The scalar analyses use `qoi_samples.npy` and existing native statistical maps.
The joint/spatial additions read native ensembles on their first reduction as
described above. Default new map previews have at most 384 pixels per
side; use `--map-size 0` to skip generating them or `--map-size 1028` for
larger displays. The original 96² sample atlases can omit narrow plumes;
enlarging their view does not restore missing detail.

Use `--output-dir` for a different separate destination. Existing unrelated
directories, output directories inside the frozen study, incomplete study
manifests, missing case inventories and checksum mismatches are rejected.
Rebuilding a generated viewer with the same study ID is supported. Do not run
the scientific `all` or `resume` stages just to update this browser: those
stages intentionally enforce their original source/environment guards.
