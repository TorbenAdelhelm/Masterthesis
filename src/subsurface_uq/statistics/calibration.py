"""Finite-ensemble calibration for independent hidden-truth trials.

Ranks include randomized ties: discretized temperatures, threshold areas and
constant outputs can have atoms. Spatial pixels are never treated as iid trials.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def ensemble_truth_scores(truth, samples, *, rng, level=0.9):
    sample = np.asarray(samples, dtype=float)
    if (
        sample.ndim != 1
        or len(sample) < 2
        or not np.isfinite(truth)
        or not np.all(np.isfinite(sample))
        or not 0 < level < 1
    ):
        raise ValueError("finite truth, >=2 finite draws and level in (0,1) required")
    ordered = np.sort(sample)
    n = len(sample)
    rank = int(np.sum(sample < truth) + rng.integers(0, int(np.sum(sample == truth)) + 1))
    lower = int(np.ceil((1 - level) / 2 * (n + 1)))
    upper = int(np.floor((1 + level) / 2 * (n + 1))) - 1
    pair_term = np.dot(2 * np.arange(1, n + 1) - n - 1, ordered) / n**2
    return {
        "truth": float(truth),
        "n_samples": n,
        "mean": float(sample.mean()),
        "sd": float(sample.std(ddof=1)),
        "mean_error": float(sample.mean() - truth),
        "crps": float(np.mean(np.abs(sample - truth)) - pair_term),
        "rank": rank,
        "randomized_pit": float((rank + rng.random()) / (n + 1)),
        "rank_covered": lower <= rank <= upper,
        "rank_interval": [lower, upper],
        "nominal_level": level,
        "attainable_rank_coverage": (upper - lower + 1) / (n + 1),
        "q05": float(np.quantile(sample, 0.05)),
        "q95": float(np.quantile(sample, 0.95)),
        "rank_interpretation": "truth rank among n iid conditional draws, with uniform tie breaking",
    }


def calibration_summary(scores):
    """Summarize one scalar, scenario, layout and count across iid truths only."""
    if not scores or len({s["n_samples"] for s in scores}) != 1:
        raise ValueError("one fixed ensemble budget and nonempty independent-trial records required")
    targets = {s["attainable_rank_coverage"] for s in scores}
    if len(targets) != 1:
        raise ValueError("rank coverage targets must agree")
    covered = sum(s["rank_covered"] for s in scores)
    interval = binomtest(covered, len(scores)).proportion_ci(method="exact")
    return {
        "n_independent_truths": len(scores),
        "n_samples": scores[0]["n_samples"],
        "rank_histogram": np.bincount([s["rank"] for s in scores], minlength=scores[0]["n_samples"] + 1).tolist(),
        "attainable_rank_coverage": targets.pop(),
        "rank_coverage": covered / len(scores),
        "rank_coverage_ci95": [float(interval.low), float(interval.high)],
        "mean_crps": float(np.mean([s["crps"] for s in scores])),
        "mean_error_rmse": float(np.sqrt(np.mean([s["mean_error"] ** 2 for s in scores]))),
        "rms_predictive_sd": float(np.sqrt(np.mean([s["sd"] ** 2 for s in scores]))),
        "mean_predictive_variance": float(np.mean([s["sd"] ** 2 for s in scores])),
        "ci_unit": "independent hidden-truth trial at this fixed scalar/layout/count; no pixel or layout pooling",
        "interpretation": "model-conditional consistency diagnostic; not empirical geological or simulator validation",
    }


def quantile_forecast_scores(levels, quantiles, observed, *, intervals=(0.5, 0.9)):
    """Scores of predictive distributions given as quantiles, one per observation.

    ``levels [L]`` are increasing probability levels in (0, 1); ``quantiles [N, L]``
    the predicted quantiles of observation ``i`` at those levels; ``observed [N]``.
    Returns per-observation arrays:

    * ``pit``: the predictive CDF at the observation, by linear interpolation
      between the quantiles; an observation outside the outermost quantiles
      gets the middle of the uncovered tail, ``levels[0] / 2`` or
      ``(1 + levels[-1]) / 2``.
    * ``covered_<b>``: whether the central interval of level ``b`` contains the
      observation (its limits must be among ``levels``).
    * ``crps``: quantile-score approximation ``2 / L * sum_l pinball_l``, which
      converges to the CRPS for a dense, evenly spaced level grid.
    """
    lv = np.asarray(levels, dtype=float)
    q = np.sort(np.asarray(quantiles, dtype=float), axis=1)
    y = np.asarray(observed, dtype=float)
    if lv.ndim != 1 or np.any(np.diff(lv) <= 0) or lv[0] <= 0 or lv[-1] >= 1:
        raise ValueError("levels must be strictly increasing in (0, 1)")
    if q.shape != (len(y), len(lv)) or not (np.all(np.isfinite(q)) and np.all(np.isfinite(y))):
        raise ValueError("quantiles must be finite with shape [len(observed), len(levels)]")
    below = q <= y[:, None]
    count = below.sum(axis=1)
    pit = np.empty(len(y))
    for i, (row, obs, c) in enumerate(zip(q, y, count, strict=True)):
        if c == 0:
            pit[i] = lv[0] / 2
        elif c == len(lv):
            pit[i] = (1 + lv[-1]) / 2
        else:
            lo, hi = row[c - 1], row[c]
            frac = 0.5 if hi == lo else (obs - lo) / (hi - lo)
            pit[i] = lv[c - 1] + frac * (lv[c] - lv[c - 1])
    out = {"pit": pit}
    for b in intervals:
        lo_level, hi_level = (1 - b) / 2, (1 + b) / 2
        i_lo = np.flatnonzero(np.isclose(lv, lo_level))
        i_hi = np.flatnonzero(np.isclose(lv, hi_level))
        if not len(i_lo) or not len(i_hi):
            raise ValueError(f"levels must contain {lo_level:g} and {hi_level:g} for the {b:g} interval")
        out[f"covered_{b:g}"] = (q[:, i_lo[0]] <= y) & (y <= q[:, i_hi[0]])
    diff = y[:, None] - q
    pinball = np.maximum(lv * diff, (lv - 1) * diff)
    out["crps"] = 2.0 * pinball.mean(axis=1)
    return out
