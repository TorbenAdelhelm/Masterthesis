# Decision relevance of the RUN_4 browser

Reviewed against the completed 12-case, 500-draw study on 3 November 2026.
The browser now uses the saved scalar draws, aligned native receptor and area
draws, native spatial risk maps, and existing input/output galleries together.
It adds no model evaluations and does not change the frozen study.

## Which quantities answer which decisions?

| Quantity | Useful decision question | Scope |
| --- | --- | --- |
| Each receptor temperature | How likely is a temperature or warming limit to be violated at this location, and by how much? | Three declared cells; not all possible receptors. Lower limits can also screen cooling at these cells. |
| Regional mean warming | How does average warming in the fixed region change? | An average can hide localized peaks and includes signed anomalies. |
| Regional maximum warming | How likely is a chosen limit to be exceeded somewhere in the fixed region? | Fixed ROI, not the whole output crop; the location of the maximum can change between draws. |
| Area warming above 0.1 or 1 °C | How likely is the affected area to exceed a chosen area budget? | All exceeding valid-crop cells, including disconnected components. |
| Joint any/all receptor events | Do receptors fail together or does at least one fail? | Dependence retained through aligned draws; these are not whole-crop events. |
| Any crop-cell exceedance | Is any modeled crop location affected above the recorded warming threshold? | Derived from per-draw area > 0; spatial dependence retained. |
| Native probability footprints | Where is exceedance persistent or intermittent under the assumed law? | Estimated pointwise probabilities, not simultaneous plume boundaries. |
| Integrated positive excess | What is the expected spatial burden above the threshold? | °C m², not energy, duration or monetary damage. |

The original means, SD, quantiles, correlation plots, CRPS and precision curves
remain useful. The main missing step was connecting these summaries to an
explicit limit, probability budget and adverse consequences. A narrow predictive
distribution can still concentrate above a harmful limit. A low mean can coexist
with a consequential upper tail. A stable mean does not ensure accurate rare-risk
estimation. The new decision view presents these separate questions together.

## Added decision analyses

- Editable upper/lower limits and probability budgets for every stored scalar.
  Screens distinguish “Within tolerance”, “Above tolerance” and “Unresolved”
  using exact bounds, adjusted over the fixed displayed case set.
- Probability, unconditional positive violation magnitude, its MCSE, and
  magnitude conditional on violation. Defaults are illustrative and editable.
- Separate kernel screens and probability envelopes, without assigning kernel
  weights. Each kernel retains its own hidden field and synthetic readings.
- Empirical upper/lower 5% tail means, not just the 95th percentile or maximum.
- All-QoI SD reduction relative to the prior and central-width changes, with
  increases displayed explicitly. This is descriptive information gain for
  the revealed readings, not an economic measurement-value calculation.
- Direct links from the most adverse scalar realizations to their fields.
- Native-map expected area, cellwise probability footprints and integrated
  excess, alongside the aligned whole-crop any-cell event probability.
- CSV export of the current decision criterion and its numerical evidence.

## Findings that affect interpretation

For the Gaussian profile, going from the prior to 256 observations reduces the
regional-mean temperature SD by **65.0%**, while receptor 1 SD **increases by
41.6%**. For Matérn the same receptor SD increases by **127.5%**; the exponential
increase is **18.1%**. Thus “more readings means a uniformly narrower temperature
distribution” is not supported by this particular nonlinear experiment.

At 128 observations and the illustrative receptor-1 warming threshold 0.1 °C,
estimated exceedance probabilities are **23.2% Gaussian, 30.8% Matérn and 20.8%
exponential**. Mean positive excesses are approximately **0.013, 0.032 and
0.046 °C**, respectively. Ranking only by exceedance probability would miss the
exponential profile's greater expected severity in this example. These are
structural-scenario comparisons, not competing posterior fits to shared readings.

At N=500, even zero violations give an unadjusted two-sided 95% probability
upper bound of approximately **0.735%**. The upper 5% empirical tail contains
only **25 effective sample ranks**. Rare-event and extreme-tail conclusions
must reflect that finite precision; adding more metrics creates no new evidence.

## What the data cannot establish

This experiment quantifies permeability-input uncertainty through fixed LGCNN
weights. It does not establish surrogate error, geological validity, compliance
with a real permit, or calibration over independent hidden fields. It has one
hidden truth per kernel, one layout and one RUN context. There is no temporal
trajectory or aquifer heat-capacity information for energy or cumulative-exposure
claims. No well-specific operational loss/cost model or distribution of future
measurements is supplied for expected economic value of information.

The existing receptor/ROI coordinates must be interpreted as declared analysis
locations, not automatically as actual abstraction wells or property boundaries.
Additional native receptors or regions can be extracted from retained temperature
ensembles if a concrete stakeholder location becomes available; preview pixels
must not be used for such numerical extraction. The current browser uses every
saved scalar and the native risk products without rereading tens of GB or
repeating inference.

Numerical definitions and reproduction commands are in [study_browser.md](study_browser.md).
