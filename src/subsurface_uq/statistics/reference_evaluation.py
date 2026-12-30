"""Upper quantiles of the area above a threshold and of the deviation from a reference field.

Input is a stored output ensemble ``T [N,H,W]``. A *reference* is one field ``[H,W]``
that every run is compared with: the background temperature, the pixel-wise ensemble
mean or median, or a given field such as the surrogate output on the cell-wise median
permeability. Three groups of results are formed, all at the same quantile levels:

* **Area:** per run, the area where ``T - reference > threshold``. Its quantiles are
  taken over the runs.
* **Deviation per run:** RMS and maximum of ``|T - reference|`` in a region, again with
  quantiles over the runs.
* **Deviation pooled:** ``T - reference`` and ``|T - reference|`` pooled over the runs and
  the cells of a region. Cells of one run are correlated, so no interval is given.

Quantiles over runs carry a distribution-free 95 % confidence interval from the binomial
law of the order statistics. An open end (``None``) means that the ensemble is too small
to bound the quantile on this side: the upper end of the 99 % quantile needs about 370 runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats

Array = np.ndarray

QUANTILE_LEVELS = (0.50, 0.75, 0.90, 0.95, 0.99)


def quantile_with_interval(
    values: Array, level: float, confidence: float = 0.95
) -> tuple[float, float | None, float | None]:
    """Empirical quantile and order-statistic confidence limits of independent ``values``."""
    x = np.sort(np.asarray(values, dtype=float).ravel())
    n = x.size
    if n == 0 or not 0.0 < level < 1.0:
        raise ValueError("values must not be empty and level must lie in (0, 1)")
    alpha = 1.0 - confidence
    # 1-based ranks l < u with P(l <= Bin(n, level) < u) >= confidence.
    lower = int(stats.binom.ppf(alpha / 2, n, level))
    upper = int(stats.binom.ppf(1 - alpha / 2, n, level)) + 1
    return (
        float(np.quantile(x, level)),
        float(x[lower - 1]) if lower >= 1 else None,
        float(x[upper - 1]) if upper <= n else None,
    )


def quantile_key(level: float) -> str:
    return f"q{100 * level:g}"


def area_above(temperature: Array, reference: Array | float, threshold: float, cell_area_m2: float) -> Array:
    """Area (m²) with ``T - reference > threshold`` for every run, ``[N]``."""
    t = np.asarray(temperature)
    return np.array([np.count_nonzero(run - reference > threshold) for run in t], dtype=float) * cell_area_m2


def pixel_quantiles(temperature: Array, levels: Sequence[float], reference: Array | None = None) -> Array:
    """Pixel-wise quantiles ``[Q,H,W]`` of ``T``, or of ``|T - reference|`` when a reference is given."""
    t = np.asarray(temperature)
    out = np.empty((len(levels), *t.shape[1:]))
    for start in range(0, t.shape[1], 32):  # row blocks keep the sorting copies small
        block = t[:, start : start + 32].astype(np.float64)
        if reference is not None:
            block = np.abs(block - reference[None, start : start + 32])
        out[:, start : start + 32] = np.quantile(block, levels, axis=0)
    return out


def evaluate_against_references(
    temperature: Array,
    references: Mapping[str, Array | float],
    *,
    background: float,
    threshold: float,
    cell_size_m: float,
    window: tuple[int, int, int, int],
    primary: str,
    levels: Sequence[float] = QUANTILE_LEVELS,
) -> dict[str, Any]:
    """Tables and maps of the three result groups for every reference.

    Regions of the deviation: ``window`` (half-open rows and columns) and ``warm area``, the
    fixed cells where ``primary`` lies more than ``threshold`` above the background. The warm
    area is the same for all references, so their rows are comparable.
    """
    t = np.asarray(temperature)
    if t.ndim != 3 or len(t) < 2:
        raise ValueError("temperature must be [N,H,W] with N >= 2")
    if primary not in references:
        raise ValueError(f"primary reference {primary!r} is not among {sorted(references)}")
    levels = tuple(float(v) for v in levels)
    fields = {name: np.broadcast_to(np.asarray(ref, dtype=float), t.shape[1:]) for name, ref in references.items()}
    cell_area = cell_size_m**2
    inside = np.zeros(t.shape[1:], dtype=bool)
    inside[window[0] : window[1], window[2] : window[3]] = True
    warm = fields[primary] - background > threshold
    regions = {"window": inside, "warm area": warm}

    rows: list[dict[str, Any]] = []

    def add(group: str, quantity: str, name: str, region: str, unit: str, values: Array, over_runs: bool) -> None:
        row: dict[str, Any] = dict(
            group=group, quantity=quantity, reference=name, region=region, unit=unit, n_runs=len(t)
        )
        row.update(mean=float(values.mean()), sd=float(values.std(ddof=1)))
        for level in levels:
            key = quantile_key(level)
            if over_runs:
                row[key], row[f"{key}_lo"], row[f"{key}_hi"] = quantile_with_interval(values, level)
            else:
                row[key], row[f"{key}_lo"], row[f"{key}_hi"] = float(np.quantile(values, level)), None, None
        rows.append(row)

    areas = {}
    for name, ref in fields.items():
        areas[name] = area_above(t, ref, threshold, cell_area)
        add("area", f"area with T - reference > {threshold:g} °C", name, "output", "m²", areas[name], True)
    for region, mask in regions.items():
        if not mask.any():
            continue
        cells = t[:, mask].astype(np.float64)
        for name, ref in fields.items():
            deviation = cells - ref[mask]
            size = np.abs(deviation)
            add("deviation per run", "RMS |T - reference|", name, region, "°C", np.sqrt((size**2).mean(axis=1)), True)
            add("deviation per run", "max |T - reference|", name, region, "°C", size.max(axis=1), True)
            add("deviation pooled", "T - reference", name, region, "°C", deviation.ravel(), False)
            add("deviation pooled", "|T - reference|", name, region, "°C", size.ravel(), False)

    quantile_t = pixel_quantiles(t, levels)
    return dict(
        levels=list(levels),
        threshold_C=float(threshold),
        primary=primary,
        rows=rows,
        areas=areas,
        warm_area_m2=float(warm.sum() * cell_area),
        # Region that is warmer than the threshold with probability of at least 1 - level.
        area_of_quantile_map_m2={
            quantile_key(level): float((q - background > threshold).sum() * cell_area)
            for level, q in zip(levels, quantile_t, strict=True)
        },
        maps=dict(
            reference=fields[primary].copy(),
            temperature_quantiles=quantile_t,
            deviation_quantiles=quantile_t - fields[primary],
            abs_deviation_quantiles=pixel_quantiles(t, levels, fields[primary]),
        ),
        reference_gaps_C={
            name: dict(
                rmse_window=float(np.sqrt(np.mean((ref - fields[primary])[inside] ** 2))),
                max_abs_window=float(np.abs((ref - fields[primary])[inside]).max()),
            )
            for name, ref in fields.items()
            if name not in (primary, "background")
        },
    )
