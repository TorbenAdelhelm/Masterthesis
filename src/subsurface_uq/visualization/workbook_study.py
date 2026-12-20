"""Render fitted marginals and paired patch sensitivities from a workbook study."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import AsinhNorm
from scipy.special import ndtr


def page(title, subtitle, columns):
    fig, axes = plt.subplots(2, columns, squeeze=False, figsize=(13.2, 8.3))
    fig.subplots_adjust(left=0.075, right=0.95, top=0.82, bottom=0.14, wspace=0.32, hspace=0.51)
    fig.text(0.075, 0.94, title, size=21, weight="bold", color="#16333d")
    fig.text(0.075, 0.895, subtitle, size=11, color="#34535a")
    return fig, axes


def sampled_sd(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            v = archive["variance_C2"]
    else:
        v = np.load(path, mmap_mode="r")
    stride = max(1, int(np.ceil(max(v.shape) / 420)))
    return np.sqrt(v[::stride, ::stride])


def image(ax, array, native_shape, upper, palette, norm=None):
    h, w = native_shape
    return ax.imshow(
        array,
        extent=(-0.5, w - 0.5, h - 0.5, -0.5),
        origin="upper",
        interpolation="nearest",
        cmap=palette,
        norm=norm,
        vmin=None if norm else 0,
        vmax=None if norm else upper,
        aspect="equal",
    )


def input_page(pdf, group):
    settings = group[0][1]["settings"]
    title = "Permeability inferred from the matched wells"
    if "kernel" in settings:
        title = f"Borehole permeability with {settings['kernel']} covariance"
    fig, axes = page(
        title,
        f"{settings['draws']} conditional draws per site. Black steps show the empirical distribution of measured cells.",
        len(group),
    )
    sds = [sampled_sd(path / "conditional_variance_log10.npy") for path, _ in group]
    upper = max(float(np.quantile(v, 0.99)) for v in sds) or 1.0
    src = [np.array(result["measured_law"]["observed_log10_k"]) for _, result in group]
    low, high = min(a.min() for a in src) - 0.2, max(a.max() for a in src) + 0.2
    for col, ((_, result), obs, spread) in enumerate(zip(group, src, sds, strict=False)):
        top, bottom = axes[:, col]
        fit = result["measured_law"]
        x = np.linspace(low, high, 240)
        y = np.sort(obs)
        top.step([low, *y, high], [0, *np.arange(1, len(y) + 1) / len(y), 1], where="post", lw=1.3, color="#181d21")
        top.plot(x, ndtr((x - fit["mean_log10_k"]) / fit["sd_log10_k"]), color="#007b83", lw=2)
        top.set(xlim=(low, high), ylim=(0, 1.01), xlabel="log$_{10}$(K / m²)")
        top.set_title(
            f"{result['settings']['run']}   ·   {len(obs)} cells\n"
            f"μ = {fit['mean_log10_k']:.2f}     σ = {fit['sd_log10_k']:.2f}",
            fontsize=10,
        )
        if not col:
            top.set_ylabel("Cumulative probability")
        top.grid(alpha=0.22)
        im = image(bottom, spread, result["native_shape"], upper, "viridis")
        r, c = np.array(fit["indices_rc"]).T
        bottom.scatter(c, r, facecolors="#ffdb78", edgecolors="#232323", linewidths=0.45, s=12)
        bottom.set(xlabel="Native input column")
        if not col:
            bottom.set_ylabel("Native input row")
        cv = fit["blocked_holdout"]
        bottom.set_title(f"Holdout RMSE  {cv['rmse_log10']:.2f}", fontsize=10)
        bottom.tick_params(labelsize=8)
    bar = fig.colorbar(im, ax=list(axes[1]), location="right", fraction=0.018, pad=0.025, extend="max")
    bar.set_label("Conditional SD of log$_{10}$ K", fontsize=9)
    fig.text(
        0.075,
        0.055,
        "Teal curves show the fitted Gaussian CDF in log space. Gold markers locate conditioning cells. "
        "Map colours share a scale capped at the largest displayed 99th percentile.",
        fontsize=9,
    )
    if all(result.get("interpolated_map_used") is False for _, result in group):
        note = "Covariance selection and all permeability parameters are refitted using only each fold’s training wells. Holdout RMSE is in log$_{10}$ units."
    else:
        note = "Historical pilot. Covariance geometry comes from interpolated maps that can reflect held-out wells. Holdout RMSE is in log$_{10}$ units."
    fig.text(0.075, 0.032, note, fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def realization_page(pdf, group):
    fig, axes = page(
        "Permeability between the boreholes",
        "The top row shows the conditional median. The bottom row shows the first saved conditional draw on the same colour scale.",
        len(group),
    )
    fig.subplots_adjust(right=0.925)
    fields = []
    for path, result in group:
        h, w = result["native_shape"]
        step = max(1, int(np.ceil(max(h, w) / 480)))
        median = np.load(path / "conditional_median_permeability_m2.npy", mmap_mode="r")
        draws = np.load(path / "conditional_draws_m2.npy", mmap_mode="r")
        fields.append((np.log10(median[::step, ::step]), np.log10(draws[0, ::step, ::step])))
    lo, hi = np.quantile(np.concatenate([a.ravel() for pair in fields for a in pair]), [0.01, 0.99])
    for col, ((_, result), (median, draw)) in enumerate(zip(group, fields, strict=False)):
        fit = result["measured_law"]
        h, w = result["native_shape"]
        cells = np.asarray(fit["indices_rc"])
        for row, values in enumerate((median, draw)):
            ax = axes[row, col]
            im = ax.imshow(
                values,
                extent=(-0.5, w - 0.5, h - 0.5, -0.5),
                origin="upper",
                interpolation="nearest",
                cmap="viridis",
                vmin=lo,
                vmax=hi,
            )
            if row == 0:
                ax.scatter(cells[:, 1], cells[:, 0], s=7, facecolor="none", edgecolor="white", linewidths=0.5)
                ax.set_title(result["settings"]["run"], weight="bold", fontsize=10)
            ax.set_xlabel("Input column")
            if col == 0:
                ax.set_ylabel("Input row")
            ax.tick_params(labelsize=8)
        cov = fit["covariance"]
        if "ell_row_m" in cov:
            major, minor = max(cov["ell_col_m"], cov["ell_row_m"]), min(cov["ell_col_m"], cov["ell_row_m"])
            label = f"Length {major:,.0f} m" if np.isclose(major, minor) else f"Lengths {major:,.0f} / {minor:,.0f} m"
        else:
            label = "Independent cells"
        axes[1, col].set_title(label, fontsize=9)
    bar = fig.colorbar(im, ax=list(axes.ravel()), location="right", fraction=0.018, pad=0.025, extend="both")
    bar.set_label("log$_{10}$(K / m²)")
    fig.text(
        0.075,
        0.055,
        "White circles mark the measured cells. Colours span the 1st to 99th percentiles of the displayed fields.",
        size=9,
    )
    fig.text(
        0.075,
        0.032,
        "Panels subsample the native grid. Short correlation lengths are resolved in the saved arrays.",
        size=9,
    )
    pdf.savefig(fig)
    plt.close(fig)


def response_page(pdf, group):
    fig, axes = page(
        "Where permeability changes the temperature field",
        "Patch values give mean cellwise temperature variance (°C²). Percentages give the largest input fraction outside either checkpoint’s normalization bounds.",
        len(group),
    )
    spreads, rankings = [], []
    for path, result in group:
        level = max(result["settings"]["levels"])
        rankings.append(
            [r for r in result["sensitivity"] if r["region"] != "whole" and r["variance_multiplier"] == level]
        )
        whole = next(r for r in result["sensitivity"] if r["region"] == "whole")
        spreads.append(sampled_sd(path / whole["maps"]))
    max_temp = max(float(np.quantile(a, 0.99)) for a in spreads) or 1.0
    for col, ((_, result), patches, sd) in enumerate(zip(group, rankings, spreads, strict=False)):
        top, bottom = axes[:, col]
        cfg = result["settings"]
        grid = cfg["grid"]
        vals = np.array([r["output_mean_cell_variance_C2"] for r in patches]).reshape(grid, grid)
        max_patch = vals.max() or 1.0
        pic = image(top, 100 * vals / max_patch, (grid, grid), 100.0, "Blues")
        if grid <= 5:
            for (i, j), v in np.ndenumerate(vals):
                top.text(
                    j,
                    i,
                    f"{v:.2g}",
                    ha="center",
                    va="center",
                    size=10,
                    color="white" if v / max_patch > 0.62 else "#132a39",
                )
        top.set(xticks=[], yticks=[], xlabel=f"{grid} × {grid} input patches")
        support = result["temperature"]["normalization_per_evaluation"]
        outside = max(
            d[role]["fraction_below"] + d[role]["fraction_above"] for d in support for role in ("cnn1", "cnn3")
        )
        top.set_title(f"{cfg['run']}\n{outside:.0%} outside bounds (max.)", fontsize=10)
        out = result["temperature"]["output_shape"]
        temp = image(bottom, sd, out, max_temp, "inferno", AsinhNorm(linear_width=0.1, vmin=0, vmax=max_temp))
        bottom.set_xlabel("Native output column")
        with np.load(group[col][0] / next(r["maps"] for r in result["sensitivity"] if r["region"] == "whole")) as data:
            peak_sd = np.sqrt(data["variance_C2"].max())
        bottom.set_title(f"Whole-field SD · peak {peak_sd:.1f} °C", size=10)
        if not col:
            bottom.set_ylabel("Native output row")
    for row, artist, label, extend in [
        (0, pic, "% of site’s largest patch effect", "neither"),
        (1, temp, "Temperature SD (°C)", "max"),
    ]:
        bar = fig.colorbar(artist, ax=list(axes[row]), location="right", fraction=0.018, pad=0.025, extend=extend)
        bar.set_label(label, size=9)
        if row == 1:
            ticks = [v for v in (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0) if v <= max_temp]
            if len(ticks) < 2:
                ticks = [0.0, max_temp]
            bar.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
    cfg = group[0][1]["settings"]
    fig.text(
        0.075,
        0.055,
        f"{cfg['draws']} paired draws per field. Top panels use variance multiplier {max(cfg['levels']):g}. "
        "Native rows increase downward. Bottom maps share a nonlinear scale capped at the largest displayed 99th percentile.",
        size=9,
    )
    fig.text(
        0.075,
        0.032,
        "Patch rankings describe the frozen surrogate under the fitted permeability law. Extreme predictions require independent physical validation.",
        fontsize=9,
    )
    pdf.savefig(fig)
    plt.close(fig)


def variance_response(result):
    """Fit a zero-intercept response against the actual average input variance, per patch."""
    groups = {}
    for row in result["sensitivity"]:
        if row["region"] != "whole":
            groups.setdefault(row["region"], []).append(row)
    fits = []
    for key, group in groups.items():
        if len({r["variance_multiplier"] for r in group}) < 2:
            continue
        x = np.array([r["input_mean_cell_variance_log10"] for r in group])
        y = np.array([r["output_mean_cell_variance_C2"] for r in group])
        norm = x @ x
        gain = float(x @ y / norm) if norm > 0 else None
        fits.append(
            dict(
                run=result["settings"]["run"],
                patch=key,
                levels=len(group),
                gain_C2_per_squared_log10_k=gain,
                max_abs_fit_error_C2=float(np.max(np.abs(y - gain * x))) if gain is not None else None,
            )
        )
    return fits


def render(folder, output):
    names = json.loads((folder / "selection.json").read_text())["runs"]
    cases = [(folder / name, json.loads((folder / name / "result.json").read_text())) for name in names]
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_suffix(".partial.pdf")
    with PdfPages(stage) as pdf:
        for i in range(0, len(cases), 5):
            group = cases[i : i + 5]
            input_page(pdf, group)
            if all(result["settings"].get("save_draws") for _, result in group):
                realization_page(pdf, group)
        temp = [case for case in cases if case[1]["temperature"]]
        for i in range(0, len(temp), 5):
            response_page(pdf, temp[i : i + 5])
    stage.replace(output)
    fits = [row for _, result in cases for row in variance_response(result)]
    if fits:
        target = output.with_name(output.stem + "_variance_response.csv")
        staged_csv = target.with_suffix(".partial.csv")
        with staged_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fits[0].keys())
            writer.writeheader()
            writer.writerows(fits)
        staged_csv.replace(target)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args(argv)
    render(args.study, args.output or args.study / "Workbook_Field_Study.pdf")


if __name__ == "__main__":
    main()
