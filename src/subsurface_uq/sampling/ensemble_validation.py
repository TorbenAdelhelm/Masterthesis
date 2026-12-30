"""Checks that a conditioned latent ensemble is consistent with its input law (thesis 11.1).

The thesis ensembles are unit-variance latent Gaussian fields (squared-exponential
correlation unless ``correlation`` is given), conditioned on borehole cells by
kriging the residual and then mapped to permeability. Three properties are checked on the
latent scale, where the target law is explicit:

* **Boreholes:** every realization reproduces the latent borehole values.
* **Histogram:** away from the boreholes (beyond ``far_factor`` correlation
  lengths, where conditioning leaves the prior almost unchanged) the pooled
  values follow N(0, 1): mean, SD, quantiles and the Kolmogorov-Smirnov
  distance.
* **Variogram:** the ensemble-mean empirical semivariogram along rows and
  columns, from pairs of far cells, against the model ``1 - rho(h)``.

Pooled values of one field are spatially correlated, so the KS distance and the
variogram are descriptive: no p-value is reported. Ergodic fluctuation of a
single field is large for long correlation lengths; the ensemble mean removes it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats

from .conditional_gaussian import squared_exponential_correlation

Array = np.ndarray


def far_mask(shape: tuple[int, int], cells_rc: Array, *, cell_size_m: float, distance_m: float) -> Array:
    """Cells farther than ``distance_m`` from every borehole cell."""
    rows, cols = np.indices(shape)
    mask = np.ones(shape, dtype=bool)
    for r, c in np.asarray(cells_rc, dtype=float).reshape(-1, 2):
        mask &= np.hypot(rows - r, cols - c) * cell_size_m > distance_m
    return mask


def feasible_far_factor(
    shape: tuple[int, int],
    cells_rc: Array,
    *,
    cell_size_m: float,
    scales_m: tuple[float, float],
    preferred: float = 2.0,
    min_cell_fraction: float = 0.05,
) -> float:
    """Largest factor up to ``preferred`` that leaves ``min_cell_fraction`` of the cells for the checks.

    Long correlation lengths or many boreholes can leave no cell beyond two lengths. The
    checks then also see cells that the boreholes influence, so deviations from the prior
    are expected; the region is stated in the validation report.
    """
    factor = preferred
    while factor > 0.05:
        mask = far_mask(shape, cells_rc, cell_size_m=cell_size_m, distance_m=factor * max(scales_m))
        if mask.mean() >= min_cell_fraction:
            return factor
        factor *= 0.8
    return 0.0


def masked_semivariogram(fields: Array, mask: Array, max_lag_cells: int, axis: int) -> Array:
    """Ensemble-mean semivariogram for lags ``1..max_lag_cells`` along ``axis`` (0 rows, 1 cols)."""
    values = np.asarray(fields, dtype=float)
    if values.ndim != 3 or values.shape[1:] != mask.shape:
        raise ValueError("fields must be [N,H,W] matching the mask")
    gamma = np.full(max_lag_cells, np.nan)
    for h in range(1, max_lag_cells + 1):
        if axis == 0:
            a, b, valid = values[:, h:, :], values[:, :-h, :], mask[h:, :] & mask[:-h, :]
        else:
            a, b, valid = values[:, :, h:], values[:, :, :-h], mask[:, h:] & mask[:, :-h]
        if valid.any():
            gamma[h - 1] = 0.5 * float(np.mean((a - b)[:, valid] ** 2))
    return gamma


def validate_latent_ensemble(
    latent: Array,
    cells_rc: Array,
    latent_observations: Sequence[float],
    *,
    cell_size_m: float,
    scales_m: tuple[float, float],
    far_factor: float = 2.0,
    max_lag_m: float | None = None,
    borehole_tolerance: float = 1e-3,
    max_pooled_values: int = 200_000,
    seed: int = 0,
    correlation: Callable[[Array, Array], Array] | None = None,
) -> dict:
    """Borehole, histogram and variogram diagnostics of ``latent [N,H,W]``."""
    z = np.asarray(latent, dtype=float)
    cells = np.asarray(cells_rc, dtype=int).reshape(-1, 2)
    obs = np.asarray(latent_observations, dtype=float)
    if z.ndim != 3 or len(z) < 2:
        raise ValueError("latent must be [N,H,W] with N >= 2")
    if len(cells) != len(obs):
        raise ValueError("one latent observation per borehole cell is required")
    report: dict = {"n_fields": int(len(z)), "shape": [int(v) for v in z.shape[1:]], "scales_m": list(scales_m)}

    if len(cells):
        at = z[:, cells[:, 0], cells[:, 1]]
        residual = at - obs[None, :]
        max_abs = float(np.max(np.abs(residual)))
        report["boreholes"] = dict(
            cells_rc=cells.tolist(),
            latent_observations=obs.tolist(),
            max_abs_latent_residual=max_abs,
            sd_over_fields=np.std(at, axis=0, ddof=1).tolist(),
            tolerance=borehole_tolerance,
            status="pass" if max_abs <= borehole_tolerance else "fail",
        )

    distance = far_factor * max(scales_m)
    mask = far_mask(z.shape[1:], cells, cell_size_m=cell_size_m, distance_m=distance)
    if not mask.any():
        raise ValueError("no cell lies beyond far_factor correlation lengths from the boreholes")
    pooled = z[:, mask].ravel()
    if pooled.size > max_pooled_values:
        pooled = np.random.default_rng(seed).choice(pooled, max_pooled_values, replace=False)
    levels = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    report["histogram"] = dict(
        region=f"cells farther than {distance:g} m from every borehole",
        cell_fraction=float(mask.mean()),
        mean=float(pooled.mean()),
        sd=float(pooled.std(ddof=1)),
        quantile_levels=levels.tolist(),
        quantiles=np.quantile(pooled, levels).tolist(),
        target_quantiles=stats.norm.ppf(levels).tolist(),
        ks_distance=float(stats.kstest(pooled, "norm").statistic),
        target="N(0, 1)",
    )

    max_lag = 2.0 * max(scales_m) if max_lag_m is None else float(max_lag_m)
    lags = max(1, int(round(max_lag / cell_size_m)))
    lag_m = cell_size_m * np.arange(1, lags + 1)
    variogram = {"lag_m": lag_m.tolist()}
    worst = 0.0
    for name, axis in (("rows", 0), ("cols", 1)):
        empirical = masked_semivariogram(z, mask, lags, axis)
        d_row, d_col = (lag_m, 0.0) if axis == 0 else (0.0, lag_m)
        if correlation is None:
            model = 1.0 - squared_exponential_correlation(d_row, d_col, scales_m)
        else:
            model = 1.0 - correlation(np.asarray(d_row), np.asarray(d_col))
        variogram[name] = dict(empirical=empirical.tolist(), model=np.broadcast_to(model, lag_m.shape).tolist())
        worst = max(worst, float(np.nanmax(np.abs(empirical - model))))
    variogram["max_abs_deviation"] = worst
    variogram["note"] = "ensemble mean of masked semivariograms; the model sill is 1"
    report["variogram"] = variogram
    return report
