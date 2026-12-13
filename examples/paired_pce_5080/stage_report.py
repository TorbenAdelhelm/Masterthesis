"""Case tables and spatial diagnostics. Archive only small results and the pump-window maps."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np

from . import conditional_kl as kl, gaussian_metrics as gm, gaussian_study as gs, stage_metrics as metrics
from .coupling_inputs import sha

TABLES = ("samples.csv", "convergence.csv", "correlations.csv", "transects.csv")
REVIEW = (*TABLES, "pump_maps.npz", "stages.png", "summary.json")
CELL = gm.CELL


def plot(path, name, maps, grid, rows, n, ess):
    from matplotlib.figure import Figure
    from matplotlib import colors

    panels = [
        ("log10_k_m2_sd", "Log₁₀ permeability SD", "viridis", None),
        ("speed_m_y_sd", "Speed SD (m/year)", "viridis", None),
        ("direction_circular_variance", "Circular variance of flow direction", "magma", 1),
        ("center_probability", "Centre channel · P(positive)", "magma", 1),
        ("outer_probability", "Outer channel · P(positive)", "magma", 1),
        ("temperature_C_sd", "Temperature SD (°C)", "inferno", None),
        ("probability_gt11.1", "P(T > 11.1 °C)", "magma", 1),
        ("probability_gt11.6", "P(T > 11.6 °C)", "magma", 1),
    ]
    fig = Figure(figsize=(13, 16), layout="constrained")
    axes = fig.subplots(5, 2)
    direction, length = name.split("_")
    title = f"{direction.capitalize()}  {float(length[:-1]):g} m"
    fig.suptitle(f"Frozen 5080   /   {title}   /   {n} draws   /   ESS {ess:.1f}", fontsize=16)
    pr, pc = grid.output_pumps[0]
    h, w = grid.output
    extent = np.array([-.5-pr, h-.5-pr, -.5-pc, w-.5-pc])*CELL
    for ax, (key, title, cmap, high) in zip(axes.flat, panels):
        # A fixed square-root colour scale keeps low probabilities visible.
        norm = colors.PowerNorm(gamma=.5, vmin=0, vmax=high) if high else colors.Normalize(vmin=0)
        im = ax.imshow(maps[key].T, origin="lower", extent=extent, cmap=cmap,
                       norm=norm, interpolation="nearest")
        ax.scatter([0, kl.domain.SPACING], [0, 0], s=15, color="white", edgecolor="black", lw=.6)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("Cross-flow (m)")
        fig.colorbar(im, ax=ax, shrink=.8)
    for channel, ax in zip(metrics.PATHS, axes[-1]):
        group = [r for r in rows if r["channel"] == channel and r["downstream_m"] >= 0]
        x = [r["downstream_m"] for r in group]

        def series(k):
            return np.array([r[k] if r["conditional_ess"] >= 2 else np.nan for r in group])

        ax.fill_between(x, series("q05_m"), series("q95_m"), color="#abcadf", label="5th to 95th")
        ax.plot(x, series("q50_m"), color="#164975", label="Median")
        ax.set(title=f"{channel.capitalize()} raster centroid given a hit", xlabel="Downstream (m)",
               ylabel="Offset (m)", ylim=extent[2:])
        if not np.isfinite(series("q50_m")).any():
            ax.text(.5, .5, "Conditional ESS below 2 throughout", ha="center",
                    va="center", color="#45596e", transform=ax.transAxes)
        ax.set_xlim(0, x[-1])
        ax2 = ax.twinx()
        ax2.plot(x, [r["hit_probability"] for r in group], color="#ac4c17", lw=1.3)
        ax2.set(ylim=(0, 1.02), ylabel="Row hit probability")
        ax2.yaxis.label.set_color("#ac4c17")
        ax.legend(loc="lower left", ncol=2, fontsize=8)
    fig.savefig(path, dpi=135)
    fig.clear()


def finish(folder, case, grid, acc, weights, records, sections, errors):
    n = len(records)
    ess = float(1/(weights@weights))
    maps = acc.maps()
    np.savez_compressed(folder/"maps.npz", **maps)
    np.savez_compressed(folder/"pump_maps.npz", **{k: a[grid.roi] for k, a in maps.items()})
    convergence, correlations = metrics.scalar_tables(records, weights)
    transects = metrics.profiles(sections, weights, grid.output_pumps[0])
    draws = [dict(index=i, weight=w, max_replay_error_C=e, **s)
             for i, (w, e, s) in enumerate(zip(weights, errors, records))]
    for file, rows in zip(TABLES, (draws, convergence, correlations, transects)):
        kl.domain.write_csv(folder/file, rows)
    plot(folder/"stages.png", case["name"], maps, grid, transects, n, ess)
    totals = {r["quantity"]: {k: float(v) for k, v in r.items()
                              if k not in ("quantity", "draws", "ess")}
              for r in convergence if r["draws"] == n}
    summary = dict(case=case, draws=n, ess=ess, low_ess=ess < .5*n,
                   max_replay_error_C=float(np.max(errors)), maximum_weight=float(weights.max()),
                   exact_replays=int(np.count_nonzero(errors == 0)), statistics=totals)
    gs.write_json(folder/"summary.json", summary)


def publish(out, cases):
    rows = []
    for case in cases:
        folder = out/case["name"]
        summary = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
        s = summary["statistics"]
        row = dict(**case, **{k: summary[k] for k in ("draws", "ess", "low_ess",
                   "maximum_weight", "max_replay_error_C", "exact_replays")})
        for key in ("roi_mean_speed_m_y", "center_reach_m", "outer_reach_m", "center_edge",
                    "outer_edge", "peak_C", "peak_gt14", "area_gt11.1_m2", "area_gt11.6_m2",
                    "pump_edge_gt11.1", "pump_edge_gt11.6"):
            for stat in ("mean", "sd", "mean_mcse"):
                row[key+"_"+stat] = s[key][stat]
        rows.append(row)
    kl.domain.write_csv(out/"comparison.csv", rows)
    tmp = out/"stage_review.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("comparison.csv", "replay.json"):
            z.write(out/name, name)
        z.write(Path(__file__).with_name("stage_uq.md"), "README.md")
        for case in cases:
            for name in REVIEW:
                path = out/case["name"]/name
                z.write(path, path.relative_to(out))
    tmp.replace(out/"stage_review.zip")


def checksums(folder):
    return {f: sha(folder/f) for f in (*REVIEW, "maps.npz")}
