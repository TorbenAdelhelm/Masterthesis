"""Scientific figures and a portable, dependency-free diagnostics report."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np


def create_report(output, context, sensitivity, bands, products, mean):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.patches import Patch, Rectangle

    output = Path(output)
    figures = output / "figures"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#253342",
            "axes.labelcolor": "#465666",
        }
    )
    cell = context["cell_size_m"] / 1000
    oh, ow = context["output_shape"]
    ih, iw = context["input_shape"]
    extent = [0, ow * cell, 0, oh * cell]
    r0, r1, c0, c1 = context["region"]
    offset = ((ih - oh) // 2, (iw - ow) // 2)

    def roi(ax, input_frame=False):
        dr, dc = offset if input_frame else (0, 0)
        ax.add_patch(
            Rectangle(
                ((c0 + dc) * cell, (r0 + dr) * cell),
                (c1 - c0) * cell,
                (r1 - r0) * cell,
                fill=False,
                ec="#007C86",
                lw=1.8,
            )
        )

    def save(fig, name):
        fig.savefig(figures / name, dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    sections = []
    if sensitivity is not None:
        patches = sensitivity["patches"]
        grid = sensitivity["grid"]
        redges = [next(p["bbox"][0] for p in patches if p["grid_row"] == i) for i in range(grid)] + [ih]
        cedges = [next(p["bbox"][2] for p in patches if p["grid_column"] == j) for j in range(grid)] + [iw]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
        im = axes[0].imshow(mean, origin="lower", extent=extent, cmap="coolwarm", interpolation="nearest")
        axes[0].set_title("Output mean and selected region R")
        roi(axes[0])
        fig.colorbar(im, ax=axes[0], shrink=0.8).set_label("Temperature [°C]")
        for ax, key, label in zip(
            axes[1:], ["pearson_r2", "scores"], ["Linear association R²", "RBF-HSIC dependence score"], strict=False
        ):
            values = np.zeros((grid, grid))
            for p in patches:
                values[p["grid_row"], p["grid_column"]] = p[key]
            im = ax.pcolormesh(
                np.asarray(cedges) * cell,
                np.asarray(redges) * cell,
                values,
                cmap="magma",
                vmin=0,
                vmax=max(float(values.max()), 1e-12),
                edgecolors="#CED4DA",
                linewidth=0.35,
            )
            ax.set_aspect("equal")
            ax.set_title(label)
            roi(ax, True)
            fig.colorbar(im, ax=ax, shrink=0.8).set_label(label)
            top = max(patches, key=lambda p: p[key])
            a, b, c, d = top["bbox"]
            ax.add_patch(
                Rectangle((c * cell, a * cell), (d - c) * cell, (b - a) * cell, fill=False, ec="#2CFFAA", lw=2.2)
            )
        for i, ax in enumerate(axes):
            ax.set(xlabel=("Output" if i == 0 else "Input") + " x [km]", ylabel="y [km]")
        fig.suptitle("Paired input–output screening; colour scales represent different scores", fontsize=14)
        save(fig, "dependence.png")
        top = sorted(patches, key=lambda p: -p["scores"])[:8]
        rows = "".join(
            f"<tr><td>{p['id']}</td><td>{p['scores']:.3f}</td><td>{p['pearson_r2']:.3f}</td><td>{p['permutation_p']:.4f}</td><td>{p['bonferroni_p']:.4f}</td></tr>"
            for p in top
        )
        sections.append(f"""<section id="sensitivity"><h2>Input-region dependence</h2>
<p>The target is <strong>{html.escape(context["quantity"].replace("_", " "))}</strong> in the teal region R. Each input feature is mean log-permeability at the saved numerical preview sites inside one patch.</p>
<img src="figures/dependence.png" alt="Temperature mean with selected region and two input dependence maps">
<p>The green border marks the leading patch in each screen. HSIC detects dependence that may be linear or nonlinear; its value is <strong>not an explained-variance percentage</strong>. Correlated patches share information.</p>
<p>Top-five overlap between two independent halves: <strong>{100 * sensitivity["half_top5_overlap"]:.0f}%</strong>. Half-sample rankings are a stability diagnostic, not a confidence interval.</p>
<details><summary>Scores, significance and limitations</summary><p>Both screens use {sensitivity["n"]} paired field identities. RBF bandwidths use median positive squared distances. Permutations shuffle whole target identities. The region and features are exploratory; adjusted p-values do not correct a search over regions or quantities.</p>
<table><thead><tr><th>Patch</th><th>HSIC</th><th>Linear R²</th><th>Permutation p</th><th>Bonferroni p</th></tr></thead><tbody>{rows}</tbody></table>
<p>{sensitivity["permutations"]} permutations; smallest attainable adjusted p is {sensitivity["minimum_adjusted_p"]:.4f}. Numerical previews cannot resolve variation between their sampled cells. This is a feature-based association screen, not physical causation or optimal observation placement.</p>
<p><a href="patch_scores.csv">All patch scores (CSV)</a> · <a href="dependence.json">Definitions and detailed results</a></p></details></section>""")
    if bands is not None:
        coverage = 100 * (1 - bands["alpha"])
        nf = len(bands["fit_ids"])
        nc = len(bands["calibration_ids"])
        nt = len(bands["test_ids"])
        lo, hi = products["simultaneous_lower_C"], products["simultaneous_upper_C"]
        center = products["fit_mean_temperature_C"]
        norm = Normalize(min(float(lo.min()), float(center.min())), max(float(hi.max()), float(center.max())))
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
        for ax, field, title in zip(
            axes,
            [lo, center, hi],
            [
                f"Simultaneous lower band ({coverage:g}%)",
                f"Fitted mean ({nf} fields)",
                f"Simultaneous upper band ({coverage:g}%)",
            ],
            strict=False,
        ):
            im = ax.imshow(field, origin="lower", extent=extent, norm=norm, cmap="coolwarm", interpolation="nearest")
            ax.set(title=title, xlabel="Output x [km]", ylabel="y [km]")
        fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02).set_label("Temperature [°C], shared scale")
        fig.suptitle("Band for one new complete model-output field", fontsize=14)
        save(fig, "simultaneous_temperature.png")
        widths = [products["pointwise_upper_C"] - products["pointwise_lower_C"], hi - lo]
        fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.3), layout="constrained")
        common = max(float(v.max()) for v in widths)
        for ax, field, title in zip(
            axes[0],
            widths,
            [f"Pointwise {coverage:g}% band width", f"Simultaneous {coverage:g}% band width"],
            strict=False,
        ):
            im = ax.imshow(
                field, origin="lower", extent=extent, vmin=0, vmax=common, cmap="Blues", interpolation="nearest"
            )
            ax.set(title=title, xlabel="Output x [km]", ylabel="y [km]")
        fig.colorbar(im, ax=list(axes[0]), shrink=0.8, pad=0.025).set_label("Band width [°C], shared scale")
        colors = ListedColormap(["#D98242", "#007C86"])
        colors.set_bad("#FFFFFF")
        for ax, values, summary, title in zip(
            axes[1],
            [bands["test_pointwise_covered"], bands["test_simultaneous_covered"]],
            [bands["pointwise_whole_field_coverage"], bands["simultaneous_whole_field_coverage"]],
            ["Pointwise bands", "Simultaneous band"],
            strict=False,
        ):
            tiles = np.full((int(np.ceil(nt / 15)), 15), np.nan)
            tiles.ravel()[:nt] = values
            ax.imshow(tiles, cmap=colors, vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{title}: {summary['count']}/{nt} entire fields contained")
            ax.set(xticks=[], yticks=[])
            ax.set_xlabel("Each tile is one untouched test field")
            ax.set_xticks(np.arange(-0.5, 15, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, tiles.shape[0], 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.6)
            ax.tick_params(which="minor", length=0)
        fig.legend(
            handles=[
                Patch(color="#007C86", label="Every native cell inside band"),
                Patch(color="#D98242", label="At least one cell outside"),
            ],
            loc="outside lower center",
            ncol=2,
            frameon=False,
        )
        fig.suptitle("Same held-out fields; pointwise coverage differs from whole-field coverage", fontsize=13)
        save(fig, "band_validation.png")
        threshold = context["threshold_C"]
        inside = lo > threshold
        possible = hi > threshold
        classes = possible.astype(int) + inside.astype(int)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), layout="constrained")
        im = axes[0].imshow(center, origin="lower", extent=extent, cmap="coolwarm", interpolation="nearest")
        fig.colorbar(im, ax=axes[0], shrink=0.8).set_label("Temperature [°C]")
        axes[0].set_title("Fitted mean temperature")
        axes[1].imshow(
            classes,
            origin="lower",
            extent=extent,
            cmap=ListedColormap(["#F5F7F8", "#ECC989", "#007C86"]),
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )
        if center.min() < threshold < center.max():
            axes[1].contour(
                center, levels=[threshold], origin="lower", extent=extent, colors=["#253342"], linewidths=[0.6]
            )
        axes[1].set_title(f"Excursion envelope at {threshold:g} °C")
        for ax in axes:
            ax.set(xlabel="Output x [km]", ylabel="y [km]")
        fig.legend(
            handles=[
                Patch(color="#007C86", label="Lower band above limit"),
                Patch(color="#ECC989", label="Band crosses limit"),
                Patch(color="#F5F7F8", ec="#8996A0", label="Upper band at/below limit"),
            ],
            loc="outside lower center",
            ncol=3,
            frameon=False,
            fontsize=10,
        )
        save(fig, "excursion_envelope.png")
        sc = bands["simultaneous_whole_field_coverage"]
        pc = bands["pointwise_whole_field_coverage"]
        unresolved = float(np.mean(possible & ~inside))
        envelope_note = (
            f"Here {100 * unresolved:.1f}% of the output area remains unresolved at {threshold:g} °C. "
            f"The average simultaneous width is {bands['simultaneous_mean_width_C']:.2f} °C, versus "
            f"{bands['pointwise_mean_width_C']:.2f} °C pointwise. "
        )
        if unresolved > 0.99:
            envelope_note += "This full-grid construction is too broad to locate the plume boundary in this case. It is a diagnostic result, not a useful resolved boundary estimate."
        sections.append(f"""<section id="bands"><h2>Simultaneous spatial uncertainty</h2>
<p>Whole fields are split once: <strong>{nf} fit, {nc} calibration, {nt} test</strong>. The fitting set defines the mean and local scale. Calibration determines a single cutoff from the maximum standardized residual across the full native grid. No Gaussian temperature-field assumption is used.</p>
<img src="figures/simultaneous_temperature.png" alt="Lower simultaneous temperature band, fitted mean and upper band">
<p>On untouched test fields, the simultaneous band contains <strong>{sc["count"]}/{nt} complete fields ({100 * sc["fraction"]:.1f}%)</strong>. Its exact binomial 95% test interval is {100 * sc["ci95"][0]:.1f}–{100 * sc["ci95"][1]:.1f}%. This is measured test performance, separate from the nominal {coverage:g}% target.</p>
<img src="figures/band_validation.png" alt="Pointwise and simultaneous band widths with whole-field held-out coverage tiles">
<p>The pointwise comparison bands contain {pc["count"]}/{nt} complete test fields, while their average cellwise test coverage is {100 * bands["pointwise_mean_cell_coverage"]:.1f}%. A pointwise {coverage:g}% band makes a statement separately at each cell.</p>
<h3>Where could a temperature limit be exceeded?</h3>
<img src="figures/excursion_envelope.png" alt="Temperature mean and simultaneous excursion envelope">
<p>Whenever the simultaneous band contains a field, cells where its lower band exceeds {threshold:g} °C belong to that field's excursion set; cells where its upper band is at or below the limit do not. The gold region leaves the boundary unresolved. The thin line is the fitted mean's contour.</p>
<p><strong>Practical limit:</strong> {envelope_note}</p>
<details><summary>Coverage assumptions and numerical products</summary><p>This is split-conformal marginal coverage for a new exchangeable output of the same frozen LGCNN and conditional input law. It does not calibrate physical temperature errors or uncertainty in the kernel/model weights. The full output domain was fixed before splitting. No selected region or kernel cases are pooled.</p>
<p>Calibration rank: {bands["calibration_rank"]}/{nc}. Maximum-residual cutoff: {bands["maximum_standardized_residual_cutoff"]:.3f}. Scale floor: {bands["scale_floor_C"]:g} °C. Mean band widths: {bands["pointwise_mean_width_C"]:.3f} °C pointwise and {bands["simultaneous_mean_width_C"]:.3f} °C simultaneous. All reductions use {oh}×{ow} native cells. Exported arrays retain float64 bounds without clipping to the background temperature.</p>
<p><a href="native_bands.npz">Native bands (NPZ)</a> · <a href="heldout_coverage.csv">Held-out coverage (CSV)</a> · <a href="bands.json">Split identities and definitions</a></p></details></section>""")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ensemble diagnostics</title><style>body{{max-width:1200px;margin:35px auto;padding:0 24px;font:16px/1.55 system-ui,sans-serif;color:#253342;background:#fff}}h1{{font-size:30px}}h2{{margin-top:45px;border-top:1px solid #dce2e8;padding-top:25px}}h3{{margin-top:35px}}img{{max-width:100%;height:auto}}nav a{{margin-right:25px}}a{{color:#00519e}}details{{background:#f5f7f9;padding:14px 18px;margin:15px 0}}summary{{cursor:pointer;font-weight:600}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:7px;border-bottom:1px solid #dce2e8}}.scope{{color:#52616b}}</style>
<h1>Ensemble diagnostics</h1><p class="scope">{html.escape(context["case"])} · {context["n"]} saved outputs · {context["region_area_km2"]:.4f} km² selected region · no new LGCNN calls</p>
<nav><a href="#sensitivity">Input dependence</a><a href="#bands">Spatial bands</a><a href="context.json">Case and provenance</a></nav>
{"".join(sections)}<footer><p class="scope">Retained source arrays remain unchanged. Temperature maps use blue–red, spread uses sequential blue, and dependence/probability quantities use distinct scales.</p>
<p>Method references: <a href="https://arxiv.org/abs/1311.2483">Dependence-based sensitivity</a>; <a href="https://arxiv.org/abs/2106.01792">Simultaneous functional conformal bands</a>.</p></footer></html>"""
    (output / "report.html").write_text(page, encoding="utf8")
