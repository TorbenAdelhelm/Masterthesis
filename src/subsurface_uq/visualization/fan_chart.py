"""Fan charts of Monte Carlo QoI samples (thesis Section 8.7).

A fan chart shows nested central quantile bands of a QoI, darker towards the
median, so that the reader sees spread and skew at a glance. Two views are
provided:

* :func:`plot_receptor_fan_chart` puts the receptors (measurement points) on
  the x axis, optionally at their downstream distance from the well.
* :func:`plot_budget_fan_chart` shows how the bands of one QoI settle as the
  number of LGCNN runs grows, using the first ``n`` samples for each ``n``.

Bands use the empirical quantiles of ``numpy.quantile`` (linear
interpolation). Exceedance probabilities use the strict comparison
``value > threshold``, the package-wide convention.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

Array = np.ndarray

DEFAULT_BANDS: tuple[float, ...] = (0.9, 0.5)


def fan_quantiles(samples: Array, bands: Sequence[float] = DEFAULT_BANDS) -> dict[str, Array]:
    """Band limits of ``samples [N, R]`` per column.

    Returns ``median`` with shape ``[R]`` and, for each central band level
    ``b``, ``low_b`` and ``high_b`` (quantiles ``(1-b)/2`` and ``(1+b)/2``).
    """
    values = np.asarray(samples, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("samples must have shape [N, R] with N >= 2")
    if not np.all(np.isfinite(values)):
        raise ValueError("samples must be finite")
    levels = [float(b) for b in bands]
    if not levels or any(not 0.0 < b < 1.0 for b in levels):
        raise ValueError("band levels must lie in (0, 1)")
    out = {"median": np.quantile(values, 0.5, axis=0)}
    for b in levels:
        out[f"low_{b:g}"] = np.quantile(values, (1.0 - b) / 2.0, axis=0)
        out[f"high_{b:g}"] = np.quantile(values, (1.0 + b) / 2.0, axis=0)
    return out


def _draw_fan(axis, x: Array, quantiles: dict[str, Array], bands: Sequence[float], color: str) -> None:
    widest = max(bands)
    for b in sorted(bands, reverse=True):
        alpha = 0.18 + 0.5 * (widest - b) / max(widest, 1e-12)
        axis.fill_between(
            x,
            quantiles[f"low_{b:g}"],
            quantiles[f"high_{b:g}"],
            color=color,
            alpha=alpha,
            linewidth=0,
            label=f"{100 * b:g} % band",
        )
    axis.plot(x, quantiles["median"], color=color, marker="o", linewidth=1.5, label="median")


def plot_receptor_fan_chart(
    samples: Array,
    labels: Sequence[str],
    destination: str | Path,
    *,
    positions: Sequence[float] | None = None,
    threshold: float | None = None,
    bands: Sequence[float] = DEFAULT_BANDS,
    ylabel: str = "temperature anomaly [°C]",
    xlabel: str | None = None,
    title: str = "Receptor fan chart",
) -> Path:
    """Nested quantile bands of ``samples [N, R]`` at ``R`` receptors.

    ``positions`` (for example the downstream distance in metres) places the
    receptors on a numeric axis and sorts them; without it they are evenly
    spaced in the given order. With ``threshold`` a dashed line is drawn and
    each receptor is annotated with ``P(value > threshold)``.
    """
    values = np.asarray(samples, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(labels):
        raise ValueError("samples must have shape [N, len(labels)]")
    if positions is None:
        x = np.arange(values.shape[1], dtype=float)
        order = np.arange(values.shape[1])
    else:
        if len(positions) != len(labels):
            raise ValueError("positions must have one entry per receptor")
        order = np.argsort(np.asarray(positions, dtype=float), kind="stable")
        x = np.asarray(positions, dtype=float)[order]
    values = values[:, order]
    names = [labels[int(i)] for i in order]
    quantiles = fan_quantiles(values, bands)

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(max(6.0, 1.1 * len(names) + 3.0), 4.5), constrained_layout=True)
    _draw_fan(axis, x, quantiles, bands, "tab:red")
    if threshold is not None:
        axis.axhline(float(threshold), color="k", linestyle="--", linewidth=1, label=f"threshold {threshold:g}")
        exceed = np.mean(values > float(threshold), axis=0)
        for xi, top, p in zip(x, quantiles[f"high_{max(bands):g}"], exceed, strict=True):
            axis.annotate(
                f"P>{threshold:g}: {p:.2f}", (xi, top), textcoords="offset points", xytext=(0, 6), ha="center"
            )
    if positions is None:
        axis.set_xticks(x, names, rotation=20, ha="right")
    axis.set(ylabel=ylabel, xlabel=xlabel or ("" if positions is None else "position"), title=title)
    axis.grid(alpha=0.3)
    axis.legend(loc="best", fontsize=8)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def plot_budget_fan_chart(
    samples: Array,
    budgets: Sequence[int],
    destination: str | Path,
    *,
    bands: Sequence[float] = DEFAULT_BANDS,
    ylabel: str = "QoI",
    title: str = "Quantile bands against the number of runs",
) -> Path:
    """Bands of one QoI from the first ``n`` samples for each ``n`` in ``budgets``."""
    values = np.asarray(samples, dtype=float).ravel()
    steps = sorted({int(n) for n in budgets})
    if not steps or steps[0] < 2 or steps[-1] > values.size:
        raise ValueError("budgets must lie between 2 and the number of samples")
    per_budget = [fan_quantiles(values[:n], bands) for n in steps]
    quantiles = {key: np.array([q[key][0] for q in per_budget]) for key in per_budget[0]}

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    _draw_fan(axis, np.asarray(steps, dtype=float), quantiles, bands, "tab:blue")
    axis.set(xscale="log", xlabel="LGCNN runs n", ylabel=ylabel, title=title)
    axis.grid(alpha=0.3, which="both")
    axis.legend(loc="best", fontsize=8)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination
