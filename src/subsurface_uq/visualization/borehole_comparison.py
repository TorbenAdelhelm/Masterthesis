"""Report measured-well validation, native temperature predictions and paired differences."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import AsinhNorm, Normalize
from matplotlib.patches import Rectangle

from ..io import sha256_file

INK = "#14394a"
MUTED = "#496574"
ARMS = ("exact", "residual")
LABELS = ("Exact boreholes", "Fitted residual")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_record(path):
    return json.loads(path.read_text(encoding="utf-8"))


def site_data(exact_root, study, name):
    input_dirs = [exact_root / name, study / "inputs" / name]
    records = [read_record(d / "result.json") for d in input_dirs]
    exact, residual = records
    if residual["parent_sha256"] != sha256_file(input_dirs[0] / "result.json"):
        raise ValueError(f"{name} exact and residual records disagree")
    predictions = []
    diagnostics = []
    rows = []
    observed = exact["measured_law"]
    scores = residual["blocked_holdout"]["scores"]
    for arm, directory, source in zip(ARMS, input_dirs, records, strict=False):
        thermal_dir = study / "temperatures" / name / arm
        record = read_record(thermal_dir / "temperature.json")
        settings = record["settings"]
        if (
            settings["source_result_sha256"] != sha256_file(directory / "result.json")
            or settings["seeds"] != exact["seeds"]
            or settings["site"] != name
            or settings["arm"] != arm
        ):
            raise ValueError(f"Unmatched thermal run for {name} {arm}")
        for f, digest in record["outputs_sha256"].items():
            if sha256_file(thermal_dir / f) != digest:
                raise ValueError(f"Thermal output changed at {thermal_dir / f}")
        model = settings["model"]
        labels_file = Path(model["paths"]["cnn2_dir"]) / "info.yaml"
        if model["files_sha256"][str(labels_file)] != sha256_file(labels_file):
            raise ValueError("Temperature checkpoint metadata changed")
        labels = yaml.safe_load(labels_file.read_text())["Labels"]["Temperature [C]"]
        lo, hi = labels["min"], labels["max"]
        draws = np.load(thermal_dir / "draws_C.npy", mmap_mode="r")
        baseline = np.load(thermal_dir / "baseline_C.npy", mmap_mode="r")
        data = np.asarray(draws, dtype=float)
        if data.shape[0] != len(exact["seeds"]) or data.shape[1:] != baseline.shape or not np.isfinite(data).all():
            raise ValueError("Incomplete temperature ensemble")
        kfile = directory / "conditional_draws_m2.npy"
        if sha256_file(kfile) != source["outputs_sha256"][kfile.name]:
            raise ValueError(f"Permeability draws changed at {kfile}")
        predictions.append(
            dict(
                k=np.load(kfile, mmap_mode="r")[0],
                first=draws[0],
                mean=data.mean(0),
                sd=data.std(0, ddof=1),
                baseline=baseline,
                draws=draws,
            )
        )
        diagnostics.append(model)
        s = scores[arm]
        outside = [r["cnn1"]["fraction_below"] + r["cnn1"]["fraction_above"] for r in record["input_normalization"][1:]]
        law = observed["covariance"] if arm == "exact" else residual["law"]["correlation"]
        rows.append(
            dict(
                site=name,
                arm=arm,
                n_well_cells=exact["eligible_cells"],
                n_draws=len(data),
                residual_variance_fraction=0.0 if arm == "exact" else residual["law"]["residual_fraction"],
                short_length_m=law["ell_row_m"],
                long_length_m=law["ell_col_m"],
                rmse_log10_k=s["rmse_log10"],
                covered_90=s["covered_90"],
                interval_width90_log10_k=s["mean_interval_width_log10"],
                training_mean_rmse_log10=observed["blocked_holdout"]["training_mean_rmse_log10"],
                avg_input_fraction_outside_k_range=np.mean(outside),
                avg_temperature_C=data.mean(),
                mean_cell_temperature_sd_C=predictions[-1]["sd"].mean(),
                raw_draw_min_C=data.min(),
                raw_draw_max_C=data.max(),
                fraction_T_above_label_max=np.mean(data > hi),
                label_min_C=lo,
                label_max_C=hi,
                baseline_min_C=baseline.min(),
                baseline_max_C=baseline.max(),
            )
        )
    if diagnostics[0] != diagnostics[1] or exact["sampler"]["embedding_shape"] != residual["sampler"].get(
        "embedding_shape", exact["sampler"]["embedding_shape"]
    ):
        raise ValueError(f"Unmatched models or spectral draw geometry at {name}")
    paired = predictions[1]["draws"].astype(float) - predictions[0]["draws"]
    delta = dict(
        site=name,
        mean_paired_difference_C=paired.mean(),
        mean_absolute_paired_difference_C=np.abs(paired).mean(),
        max_absolute_paired_difference_C=np.abs(paired).max(),
    )
    return rows, delta, predictions, records


def header(fig, title, sub):
    fig.text(0.055, 0.945, title, fontsize=23, color=INK, weight="bold")
    fig.text(0.056, 0.903, sub, fontsize=10, color=MUTED)


def table(fig, y, cols, rows, widths, height):
    ax = fig.add_axes([0.055, y, 0.89, height])
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, colWidths=widths, cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    for (r, _c), item in t.get_celld().items():
        item.set_linewidth(0.5)
        item.set_edgecolor("#ffffff")
        item.set_facecolor(INK if r == 0 else ("#eaf1f3" if r % 2 else "#f5f8f8"))
        item.get_text().set_color("white" if r == 0 else INK)


def pooled(rows):
    n = sum(r["n_well_cells"] for r in rows)
    return (
        np.sqrt(sum(r["rmse_log10_k"] ** 2 * r["n_well_cells"] for r in rows) / n),
        sum(r["covered_90"] for r in rows) / n,
    )


def summary_page(pdf, results):
    fig = plt.figure(figsize=(12, 8.5))
    header(
        fig,
        "Borehole conditioning and heat-plume predictions",
        "Five Munich study windows  /  Gaussian spatial covariance  /  Frozen release25 LGCNN",
    )
    fig.text(0.055, 0.836, "What changes between the two runs?", color=INK, fontsize=14, weight="bold")
    fig.text(
        0.055,
        0.757,
        "Both models use the same measured log-permeability mean and total variance within each fit. The exact model pins the\n"
        "field to every occupied borehole cell. The alternative fits an independent residual and refits the spatial lengths and\n"
        "orientation. Only the resolved field enters the temperature model. The residual may include error or subgrid variability.",
        fontsize=10.5,
        linespacing=1.5,
        color=INK,
    )
    rows = []
    for a, b in results:
        rows.append(
            [
                a["site"],
                str(a["n_well_cells"]),
                f"{b['residual_variance_fraction']:.1%}",
                f"{a['rmse_log10_k']:.3f}  /  {b['rmse_log10_k']:.3f}",
                f"{a['covered_90'] / a['n_well_cells']:.0%}  /  {b['covered_90'] / b['n_well_cells']:.0%}",
                f"{a['raw_draw_max_C']:,.1f}  /  {b['raw_draw_max_C']:,.1f}",
            ]
        )
    table(
        fig,
        0.437,
        ["Site", "Cells", "Residual share", "Held-out RMSE¹", "90% coverage¹", "Peak draw T (°C)¹"],
        rows,
        [0.105, 0.075, 0.16, 0.215, 0.19, 0.255],
        0.255,
    )
    e, r = (pooled([p[i] for p in results]) for i in range(2))
    fig.text(
        0.055,
        0.397,
        f"¹ Exact / fitted residual. Pooled held-out RMSE {e[0]:.3f} / {r[0]:.3f} log₁₀ units. "
        f"Coverage {e[1]:.1%} / {r[1]:.1%}.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(0.055, 0.322, "How to read the temperatures", color=INK, fontsize=14, weight="bold")
    fig.text(
        0.055,
        0.232,
        "Each arm evaluates the conditional median permeability and four full-field draws per site. The pressure is prescribed\n"
        "at 740,000 Pa at the origin with a 1 Pa/m gradient toward increasing rows. A single pump sits at the center. Each\n"
        "12.8 km input square gives a central 5.14 km temperature square. The operating scenario is hypothetical.",
        fontsize=10.5,
        linespacing=1.5,
        color=INK,
    )
    fig.text(
        0.055,
        0.129,
        "The checkpoint’s temperature labels span 10.60–14.62 °C. Several exact-conditioning draws produce extreme outputs.\n"
        "The maps retain the full numerical predictions. No observed temperature fields were used to validate either arm.\n"
        "Four draws illustrate the effect of the input model and give only a rough estimate of temperature spread.",
        fontsize=10.5,
        linespacing=1.5,
        color=INK,
    )
    fig.text(
        0.055,
        0.055,
        "Validation used 3 spatial folds of 2 km blocks. Each fold fits its own marginal and spatial parameters. "
        "Intervals predict withheld borehole readings.",
        fontsize=9,
        color=MUTED,
    )
    pdf.savefig(fig)
    plt.close(fig)


def maps_page(pdf, study, name, predictions, records, rows):
    fig = plt.figure(figsize=(12, 8.5))
    header(
        fig,
        name.replace("_", " ") + "   |   Permeability and temperature",
        f"{rows[0]['n_well_cells']} measured cells   /   Fitted residual share {rows[1]['residual_variance_fraction']:.1%}   /   Paired draw 1 shown",
    )
    gs = fig.add_gridspec(2, 4, left=0.064, right=0.967, bottom=0.245, top=0.81, hspace=0.3, wspace=0.10)
    specs = [
        ("k", "Draw 1 · log₁₀(k / m²)", "viridis"),
        ("first", "Draw 1 · T (°C)", "inferno"),
        ("mean", "Four-draw mean · T (°C)", "inferno"),
        ("sd", "Four-draw SD · T (°C)", "magma"),
    ]
    # Use one temperature scale for both arms and both absolute-temperature columns.
    ceiling = max(max(p["first"].max(), p["mean"].max()) for p in predictions)
    floor = min(min(p["first"].min(), p["mean"].min()) for p in predictions)
    tnorm = AsinhNorm(linear_width=0.12, vmin=0, vmax=max(0.01, ceiling - floor))
    snorm = AsinhNorm(linear_width=0.03, vmin=0, vmax=max(0.01, max(p["sd"].max() for p in predictions)))
    kmin = np.floor(min(np.log10(p["k"].min()) for p in predictions))
    kmax = np.ceil(max(np.log10(p["k"].max()) for p in predictions))
    knorm = Normalize(kmin, kmax)
    for j, (key, label, cmap) in enumerate(specs):
        for i, p in enumerate(predictions):
            ax = fig.add_subplot(gs[i, j])
            if key == "k":
                field = np.log10(p[key][::3, ::3])
                norm = knorm
                span = 6.4
            else:
                field = p[key]
                norm = snorm if key == "sd" else tnorm
                if key != "sd":
                    field = field - floor
                span = p[key].shape[0] * 0.005 / 2
            im = ax.imshow(
                field, cmap=cmap, norm=norm, extent=(-span, span, span, -span), interpolation="nearest", rasterized=True
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if key == "k":
                xy = np.asarray(records[0]["measured_law"]["indices_rc"]) * 0.005 - span
                ax.scatter(xy[:, 1], xy[:, 0], s=4, facecolors="none", edgecolors="white", linewidths=0.35)
                half = p["mean"].shape[0] * 0.005 / 2
                ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, fill=False, color="white", lw=0.8))
            else:
                ax.plot(0, 0, "+", ms=7, mew=0.7, color="#47dbe0")
            if i == 0:
                ax.set_title(label, fontsize=11, loc="left", color=INK, pad=8, weight="bold")
            if j == 0:
                ax.set_ylabel(LABELS[i], fontsize=11, color=INK)
        pos = ax.get_position()
        bar = fig.colorbar(im, cax=fig.add_axes([pos.x0, 0.197, pos.width, 0.012]), orientation="horizontal")
        if key in ("first", "mean"):
            ticks = [t for t in (10.65, 11, 12, 15, 30, 100, 500, 2000) if floor < t <= ceiling]
            bar.set_ticks([t - floor for t in ticks], labels=[f"{t:g}" for t in ticks])
        elif key == "sd":
            ticks = [t for t in (0, 0.05, 0.2, 1, 5, 20, 100, 500, 2000) if t <= snorm.vmax]
            bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        bar.ax.tick_params(labelsize=8, length=2)
    fig.text(
        0.064,
        0.128,
        "White dots mark boreholes. The square outlines the temperature crop. A cyan cross marks the pump. "
        "North is up. Thermal colors use a nonlinear scale shared within this site.",
        fontsize=9,
        color=MUTED,
    )
    a, b = rows
    fig.text(
        0.064,
        0.086,
        f"Peak across all four draws: {a['raw_draw_max_C']:,.2f} / {b['raw_draw_max_C']:,.2f} °C (exact / residual).   "
        f"Fraction above 14.62 °C: {a['fraction_T_above_label_max']:.2%} / {b['fraction_T_above_label_max']:.2%}.",
        fontsize=11,
        color=INK,
    )
    pdf.savefig(fig, dpi=150)
    if name == "SITE_2":
        fig.savefig(study / "SITE_2_comparison.png", dpi=150)
    plt.close(fig)


def pump_page(pdf, study, datasets):
    fig = plt.figure(figsize=(12, 7.2))
    header(
        fig,
        "Temperature around the prescribed pump",
        "Four-draw mean in the central 1 km square of each site   /   Identical physical color scale for all ten maps",
    )
    grid = fig.add_gridspec(2, len(datasets), left=0.07, right=0.97, bottom=0.235, top=0.81, wspace=0.10, hspace=0.14)
    cmap = plt.get_cmap("inferno").with_extremes(over="#5db5d4")
    # Keep a readable range around the scenario background. Mark overflow explicitly.
    norm = Normalize(10.6, 12.0)
    for j, (name, predictions, _, _) in enumerate(datasets):
        for i, p in enumerate(predictions):
            ax = fig.add_subplot(grid[i, j])
            r, c = (v // 2 for v in p["mean"].shape)
            crop = p["mean"][r - 100 : r + 100, c - 100 : c + 100]
            im = ax.imshow(crop, cmap=cmap, norm=norm, interpolation="nearest", extent=(-500, 500, 500, -500))
            ax.plot(0, 0, "+", color="white", mew=0.8, ms=7)
            ax.set(xticks=[], yticks=[])
            if i == 0:
                ax.set_title(name.replace("_", " "), fontsize=12, color=INK, weight="bold")
            if j == 0:
                ax.set_ylabel(LABELS[i], fontsize=11, color=INK)
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.27, 0.17, 0.46, 0.022]),
        orientation="horizontal",
        extend="max",
        ticks=[10.6, 10.8, 11.0, 11.2, 11.4, 11.6, 11.8, 12.0],
    )
    bar.set_label("Mean predicted temperature (°C)", fontsize=10, color=INK)
    fig.text(
        0.07,
        0.061,
        "Blue cells exceed the 12 °C display ceiling. Each cross marks the pump. The site pages show the entire 5.14 km crop and the full thermal range.",
        fontsize=10,
        color=MUTED,
    )
    pdf.savefig(fig, dpi=150)
    fig.savefig(study / "Temperature_At_The_Pump.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    pairs, differences, datasets, valid = [], [], [], []
    for name in read_record(args.exact / "selection.json")["runs"]:
        rows, delta, predictions, records = site_data(args.exact, args.study, name)
        pairs.append(rows)
        datasets.append((name, predictions, records, rows))
        differences.append(delta)
        measured = records[0]["measured_law"]
        cv = records[1]["blocked_holdout"]
        for i, (rc, log) in enumerate(zip(measured["indices_rc"], measured["observed_log10_k"], strict=False)):
            row = dict(site=name, row=rc[0], column=rc[1], fold=cv["folds"][i], observed_log10_k=log)
            for arm, score in cv["scores"].items():
                row[arm + "_predicted_log10"] = score["predicted_log10"][i]
                row[arm + "_predictive_sd_log10"] = score["predictive_sd_log10"][i]
            valid.append(row)
    with PdfPages(args.study / "Borehole_Temperature_Comparison.pdf") as pdf:
        summary_page(pdf, pairs)
        pump_page(pdf, args.study, datasets)
        for name, predictions, records, rows in datasets:
            maps_page(pdf, args.study, name, predictions, records, rows)
    write_csv(args.study / "site_summary.csv", [r for pair in pairs for r in pair])
    write_csv(args.study / "paired_temperature.csv", differences)
    write_csv(args.study / "held_out_boreholes.csv", valid)
    with ZipFile(args.study / "Temperature_Fields.zip", "w", ZIP_DEFLATED, compresslevel=5) as zipfile:
        zipfile.writestr(
            "README.txt",
            "Temperatures are in degrees Celsius on a north-up central 1028 x 1028 grid with 5 m cells. "
            "Each site and arm contains draws_C.npy (draw, row, column) and baseline_C.npy "
            "(row, column). The baseline is the temperature from the conditional median permeability. "
            "Draw indices use the seed order in temperature.json. The residual arm feeds the resolved spatial "
            "field to the surrogate. Site peaks can greatly exceed the checkpoint temperature range. "
            "Read the report for the assumed operating conditions and limitations.",
        )
        for f in ["site_summary.csv", "paired_temperature.csv", "held_out_boreholes.csv"]:
            zipfile.write(args.study / f, f)
        for name, _, _, _ in datasets:
            for arm in ARMS:
                for f in ("temperature.json", "draws_C.npy", "baseline_C.npy"):
                    rel = Path(name) / arm / f
                    zipfile.write(args.study / "temperatures" / rel, rel.as_posix())


if __name__ == "__main__":
    main()
