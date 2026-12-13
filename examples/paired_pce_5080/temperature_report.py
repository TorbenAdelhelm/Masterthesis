"""Offline HTML report. Plotting is optional so the direct analysis needs only NumPy."""
from __future__ import annotations

from base64 import b64encode
from io import BytesIO

import numpy as np


def table(headings, rows):
    head = "".join(f"<th>{h}</th>" for h in headings)
    body = "".join("<tr>"+"".join(f"<td>{cell}</td>" for cell in row)+"</tr>" for row in rows)
    return f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def figure_html(fig, description):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    data = b64encode(buf.getvalue()).decode("ascii")
    return f'<img alt="{description}" src="data:image/png;base64,{data}">'


def spatial(panels):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.6, 4.1), layout="constrained")
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    for ax, (title, field, palette, lo, hi) in zip(axes, panels):
        im = ax.imshow(field, cmap=palette, vmin=lo, vmax=hi, interpolation="nearest")
        ax.scatter([32, 32], [8, 28], c="white", s=26, edgecolors="#14283b", linewidths=1)
        ax.set_title(title, fontsize=11, color="#193852")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, location="bottom", shrink=.92, pad=.04)
    return figure_html(fig, ", ".join(p[0] for p in panels))


def distributions(dest, report, samples, limits):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.6, 3.2), layout="constrained")
    axes = fig.subplots(1, 1+min(len(limits), 2))
    styles = [("5080", "#123a59"), ("Linear PCE", "#118578"), ("Quadratic PCE", "#c55c22")]

    def plot(data, label, color):
        for ax, v in zip(axes, [data["peak_C"], *data["area_m2"].T]):
            order = np.argsort(v)
            ax.step(np.r_[v[order[0]], v[order]], np.r_[0, data["weights"][order].cumsum()],
                    where="post", label=label, color=color, lw=1.65)

    plot(samples, *styles[0])
    if "pce" in report:
        for i, name in enumerate(("linear", "quadratic"), start=1):
            with np.load(dest/f"pce_{name}.npz", allow_pickle=False) as data:
                plot(data, *styles[i])
    axes[0].set_ylabel("Cumulative probability")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    for ax, title in zip(axes, ["Peak (°C)", *[f"Area above {v:g} °C (m²)" for v in limits]]):
        ax.set_xlabel(title)
        ax.set_ylim(0, 1.03)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    return figure_html(fig, "Weighted empirical distributions of peak temperature and affected area")


def number(x, fmt=".3f"):
    return format(x, fmt) if x is not None and np.isfinite(x) else "—"


def render(dest, report, maps, samples, convergence, modes, *, plots):
    direct = report["direct"]
    limits = maps["thresholds_C"]
    sections = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Permeability uncertainty | LGCNN 5080</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;color:#193852;margin:3rem auto;max-width:970px;padding:0 4%}
h1,h2{line-height:1.16;letter-spacing:-.03em}h1{font-size:clamp(28px,4vw,43px);margin:.5em 0}
h2{font-size:23px;margin:1.6em 0 .45em;border-top:2px solid #bcdbd9;padding-top:.7em}
header{color:#087469;font-size:13px;font-weight:700;letter-spacing:.13em}
p{max-width:85ch}div{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;
width:100%;font-size:14px}th,td{text-align:right;border-bottom:1px solid #dae5e8;padding:8px;
white-space:nowrap}th{background:#edf5f5}th:first-child,td:first-child{text-align:left}
img{display:block;width:100%;margin:1em 0}small{color:#486376}
@media print{body{margin:0;font-size:12px}h2{break-after:avoid}div,img{break-inside:avoid}}
</style><body><header>GROUNDWATER &nbsp; / &nbsp; FROZEN LGCNN 5080</header>
<h1>How permeability affects predicted temperature</h1>""",
        f"<p>Across <b>{report['draws']} weighted draws</b>, the mean cellwise variance is "
        f"<b>{direct['mean_cell_variance_C2']:.4f} °C²</b>. The effective sample size is "
        f"{report['ess']:.1f}. The largest draw carries {report['max_weight']:.2%} of the weight.</p>",
        "<p>The two pumps, pressure field and network are fixed. The 80 × 64 window covers "
        "400 × 320 m at 27.5 years. These estimates condition on one covariance model and ten "
        "KL modes. They exclude surrogate error and uncertainty about the covariance parameters.</p>",
        "<h2>Peak temperature and affected area</h2>"]
    qois = [("Peak (°C)", direct["peak_C"])]
    qois += [(f"Area above {a['threshold_C']:g} °C (m²)", a["area_m2"]) for a in direct["areas"]]
    sections.append(table(["Direct 5080", "Mean", "SD", "5th", "Median", "95th"], [
        [label]+[number(row[key], ",.2f" if i == 0 else ",.0f")
                 for key in ("mean", "sd", "q05", "q50", "q95")]
        for i, (label, row) in enumerate(qois)]))
    sections.append("<p>Each draw contributes one maximum and 25 m² for each cell strictly above "
                    "the threshold. Only cells inside the window count. The percentiles describe "
                    "variation across fields.</p>")
    if plots:
        sections.append(distributions(dest, report, samples, limits))
        sections.append("<h2>Spatial uncertainty</h2><p>White circles mark the pumps. Rows increase "
                        "downstream. Each percentile is computed separately at each cell.</p>")
        lo = min(maps["mean_C"].min(), maps["q05_C"].min())
        hi = max(maps["mean_C"].max(), maps["q95_C"].max())
        sections.append(spatial([("Mean (°C)", maps["mean_C"], "inferno", lo, hi),
                                 ("Standard deviation (°C)", maps["sd_C"], "viridis", 0, None),
                                 ("Variance (°C²)", maps["variance_C2"], "viridis", 0, None)]))
        sections.append(spatial([(title+" (°C)", maps[key], "inferno", lo, hi)
                                 for title, key in zip(("5th percentile", "Median", "95th percentile"),
                                                       ("q05_C", "q50_C", "q95_C"))]))
        if "pce" in report:
            for j, (limit, prob) in enumerate(zip(limits, maps["probability_gt"])):
                panels = [("5080", prob)]
                for name in ("linear", "quadratic"):
                    with np.load(dest/f"pce_{name}.npz", allow_pickle=False) as data:
                        panels.append((name.title()+" PCE", data["probability_gt"][j]))
                sections.append(spatial([(f"{label}  ·  P(T > {limit:g} °C)", p, "viridis", 0, 1)
                                         for label, p in panels]))
        else:
            panels = [(f"P(T > {v:g} °C)", p, "viridis", 0, 1)
                      for v, p in zip(limits, maps["probability_gt"])]
            for j in range(0, len(panels), 3):
                sections.append(spatial(panels[j:j+3]))
    if "pce" in report:
        pce = report["pce"]
        sections += ["<h2>Can a polynomial reproduce this uncertainty?</h2>",
                     f"<p>Both fits use {pce['training_draws']} separate training fields. "
                     f"Predicting their weighted mean gives {pce['training_mean_rmse_C']:.3f} °C RMSE "
                     "on the propagation draws. Compare the variance ratio with 1 even when RMSE "
                     "improves. A good mean prediction can still miss the spread.</p>"]
        sections.append(table(["Hermite fit", "Terms", "RMSE (°C)", "Mean variance (°C²)",
                               "Variance ratio", "Beats mean RMSE"], [
            [key.title(), row["terms"], number(row["rmse_C"]), number(row["mean_cell_variance_C2"], ".4f"),
             number(row["variance_ratio"]), "Yes" if row["beats_training_mean"] else "No"]
            for key, row in pce["models"].items()]))
        estimates = [direct, pce["models"]["linear"], pce["models"]["quadratic"]]
        rows = [["Peak (°C)"]+[number(r["peak_C"]["mean"], ".2f") for r in estimates]]
        for j, limit in enumerate(limits):
            values = [number(r["areas"][j]["area_m2"]["mean"], ",.0f") for r in estimates]
            rows.append([f"Area above {limit:g} °C (m²)", *values])
        sections.append(table(["Expected value", "Direct 5080", "Linear PCE", "Quadratic PCE"], rows))
    last = convergence[-len(limits)]
    sections += ["<h2>Sampling stability</h2>",
                 f"<p>Approximate Monte Carlo standard errors are {last['mean_cell_variance_mcse_C2']:.4f} °C² "
                 f"for the mean cellwise variance and {last['area_mean_mcse_m2']:,.0f} m² for the mean area "
                 f"above {limits[0]:g} °C. These measure finite sampling error under the fitted model.</p>",
                 "<p>Each prefix uses its own normalized weights. The last two columns compare "
                 "the prefix maps with the full ensemble. Their final zeros follow by construction "
                 "and cannot establish convergence.</p>"]
    sections.append(table(["Draws", "Effective draws", "Mean variance (°C²)", "Mean RMSE (°C)",
                           "Variance RMSE (°C²)"], [
        [r["draws"], number(r["ess"], ".1f"), number(r["mean_cell_variance_C2"], ".4f"),
         number(r["mean_map_rmse_C"], ".4f"), number(r["variance_map_rmse_C2"], ".4f")]
        for r in convergence if r["threshold_C"] == limits[0]]))
    sections += ["<h2>Permeability sensitivity</h2>",
                 "<p>Weighted Pearson correlations measure linear association. Spatial RMS summarizes "
                 "cellwise correlations over cells with nonzero spread. A dash indicates an undefined "
                 "correlation. Correlated inputs and nonlinear effects limit causal interpretation.</p>"]
    sections.append(table(["KL mode", "Temperature RMS r", "Peak r"]+
                          [f"Area r above {v:g} °C" for v in limits], [
        [group[0]["mode"], number(group[0]["temperature_rms_r"]), number(group[0]["peak_r"])]+
        [number(r["area_r"]) for r in group]
        for group in (modes[j:j+len(limits)] for j in range(0, len(modes), len(limits)))]))
    if plots:
        with np.load(dest/"sensitivity.npz", allow_pickle=False) as data:
            sections.append(spatial([(label, field, "RdBu_r", -1, 1) for label, field in (
                ("Local log₁₀ k vs. temperature", data["local_log10_k_temperature_r"]),
                ("Log₁₀ k vs. peak", data["log10_k_peak_r"]),
                (f"Log₁₀ k vs. area above {limits[0]:g} °C", data["log10_k_area_r"][0]))]))
    sections.append("<h2>Matched PFLOTRAN validation</h2>")
    v = report.get("validation")
    if v is None:
        sections.append("<p>No solver comparison requested. Physical accuracy remains untested here.</p>")
    elif v["status"] == "incomplete":
        sections.append(f"<p>{v['verified']} of {v['expected']} held-out pairs verified on "
                        f"{v['grid']}. Scores are withheld until the split is complete.</p>")
    else:
        sections.append(f"<p>On {v['verified']} held-out pairs ({v['grid']}), weighted RMSE is "
                        f"{v['rmse_C']:.3f} °C and mean PFLOTRAN minus 5080 is {v['bias_C']:+.3f} °C. "
                        "These matched errors are separate from the permeability estimates.</p>")
    sections.append(f"<small>Propagation seed {report['source']['seed']} · Extracted from sample "
                    f"row {report['first_sample_row']} onward (zero based).</small></body></html>")
    (dest/"report.html").write_text("\n".join(sections), encoding="utf-8")
