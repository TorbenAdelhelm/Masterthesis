"""One-page scenario comparison, generated from the saved numerical results."""
from __future__ import annotations

import csv

import numpy as np
from matplotlib.figure import Figure


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot(out, cases):
    data = read(out/"comparison.csv")
    figure = Figure(figsize=(13, 10), layout="constrained")
    grid = figure.subplots(3, 2)
    colors = {"isotropic": "#115884", "along": "#007967", "across": "#ba5317"}
    features = {case["name"]: {r["feature"]: r for r in read(out/case["name"]/"input_comparison.csv")}
                for case in cases}
    for direction, color in colors.items():
        rows = sorted([r for r in data if r["direction"] == direction and float(r["threshold_C"]) == 11.1],
                      key=lambda r: float(r["length_m"]))
        if not rows:
            continue
        x = [float(r["length_m"]) for r in rows]

        def line(ax, y):
            ax.plot(x, y, "o-", color=color, label=direction, linewidth=1.6, markersize=5)

        for ax, axis in zip(grid[0], ("row", "col")):
            entries = [features[r["name"]][f"gamma_{axis}_50m"] for r in rows]
            line(ax, [float(e["median"]) for e in entries])
            if not ax.patches:
                lo, mid, hi = [float(entries[0][f"reference_{key}"]) for key in ("p05", "median", "p95")]
                ax.axhspan(lo, hi, color="#e2e8ed", label="Perlin RUN_1 P05–P95", zorder=-1)
                ax.axhline(mid, color="#526373", ls=":", label="Perlin RUN_1 median")
                ax.set_yscale("log")
        for ax, key in zip(grid[1:].flat, ("k_pc1", "t_pc1", "full_area_p95_m2", "full_edge_probability")):
            line(ax, [float(r[key]) if r[key] else np.nan for r in rows])
    titles = ["Along-flow log₁₀ k semivariance at 50 m", "Cross-flow log₁₀ k semivariance at 50 m",
              "Log₁₀ k variance in first component · original window",
              "Temperature variance in first component · original window",
              "P95 area above 11.1 °C in full output (m²)",
              "Pump-connected boundary contact above 11.1 °C · full output"]
    for i, (ax, title) in enumerate(zip(grid.flat, titles)):
        ax.set_xscale("log")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Geometric mean correlation length (m)")
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        if i in (2, 3, 5):
            ax.set_ylim(-.03, 1.03)
            ax.yaxis.set_major_formatter("{x:.0%}")
    grid[0, 0].legend(fontsize=8, loc="best")
    figure.suptitle("Frozen LGCNN 5080   /   Gaussian covariance sensitivity", fontsize=16)
    figure.savefig(out/"overview.png", dpi=145)
