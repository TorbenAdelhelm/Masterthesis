"""Exact well conditioning with an empirical log-permeability marginal."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from .normal_score import EmpiricalNormalScoreTransform


def well_marginal(log10_k):
    """Use training wells only. Ties share a midpoint probability.

    Extend the first and last line segments to near-zero and near-one
    probability. These data-dependent tails are assumptions, not hard
    geological bounds. The endpoint guard keeps inverse normal scores finite.
    """
    y = np.asarray(log10_k, dtype=float)
    if y.ndim != 1 or len(y) < 3 or not np.isfinite(y).all():
        raise ValueError("Need at least three finite log-permeability readings")
    q, counts = np.unique(y, return_counts=True)
    if len(q) < 2:
        raise ValueError("Need variation in the well readings")
    p = (counts.cumsum() - 0.5 * counts) / len(y)
    tail = min(1e-10, 0.25 / len(y))
    slopes = np.diff(q) / np.diff(p)
    low = q[0] - (p[0] - tail) * slopes[0]
    high = q[-1] + (1 - tail - p[-1]) * slopes[-1]
    return EmpiricalNormalScoreTransform(
        probabilities=np.r_[tail, p, 1 - tail],
        log10_quantiles=np.r_[low, q, high],
        fit_spatial_stride=1,
        source_value_count=len(y),
        requested_quantile_count=len(q) + 2,
        tail_probability=tail,
    )


def correlation(a, b, long_m, short_m, short_share):
    """Unit-variance mixture of two isotropic Gaussian correlations."""
    if not (0 <= short_share <= 1 and long_m > 0 and short_m > 0):
        raise ValueError("Invalid correlation scales or short-scale share")
    d = cdist(a, b)
    return (1 - short_share) * np.exp(-0.5 * (d / long_m) ** 2) + short_share * np.exp(-0.5 * (d / short_m) ** 2)


def conditional_scores(train_xy, query_xy, scores, long_m, short_m, short_share):
    """Return conditional means and standard deviations at individual query sites."""
    args = long_m, short_m, short_share
    K = correlation(train_xy, train_xy, *args)
    B = correlation(query_xy, train_xy, *args)
    w = solve(K, B.T, assume_a="pos").T
    v = 1 - (w * B).sum(axis=1)
    if v.min() < -1e-9:
        raise ArithmeticError("Negative conditional variance")
    return w @ scores, np.sqrt(np.maximum(v, 0.0))


def condition_grid(driver, cells_rc, target_scores, spacing_m, long_m, short_m, short_share):
    """Condition a standard Gaussian grid on new exact scores by substitution.

    A prior draw or a draw conditioned on other exact values under the same
    correlation law may be used. The residual conditional on the old scores
    remains identical. No perturbation is applied after back-transformation.
    """
    grid = np.array(driver, dtype=float, copy=True)
    cells = np.asarray(cells_rc)
    targets = np.asarray(target_scores, dtype=float)
    if (
        grid.ndim != 2
        or not np.isfinite(grid).all()
        or not spacing_m > 0
        or cells.ndim != 2
        or cells.shape[1] != 2
        or not len(cells)
        or not np.issubdtype(cells.dtype, np.integer)
        or np.any(cells < 0)
        or np.any(cells >= grid.shape)
        or len(np.unique(cells, axis=0)) != len(cells)
        or targets.shape != (len(cells),)
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Need a finite grid and one target per distinct in-grid cell")
    xy = cells * float(spacing_m)
    K = correlation(xy, xy, long_m, short_m, short_share)
    weights = solve(K, targets - grid[tuple(cells.T)], assume_a="pos")
    axes = [np.arange(n) * spacing_m for n in grid.shape]
    for length, mass in [(long_m, 1 - short_share), (short_m, short_share)]:
        if not mass:
            continue
        row, col = [
            np.exp(-0.5 * ((axis[None, :] - x[:, None]) / length) ** 2) for axis, x in zip(axes, xy.T, strict=False)
        ]
        # Evaluate separable basis functions in row blocks to limit memory.
        for begin in range(0, grid.shape[0], 256):
            part = slice(begin, begin + 256)
            grid[part] += (row[:, part].T * (mass * weights)) @ col
    np.testing.assert_allclose(grid[tuple(cells.T)], targets, rtol=0, atol=1e-8)
    return grid
