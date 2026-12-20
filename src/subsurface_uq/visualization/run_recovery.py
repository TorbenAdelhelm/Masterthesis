"""Plot release25 temperature recovery on four registered, labelled RUN grids."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from ..experiments.legacy.run_recovery import RUNS
from ..experiments.legacy.run_recovery_scores import write_csv

INK = "#173747"
TEAL = "#17746a"
ORANGE = "#b55626"
BLUE = "#1765a6"


def number(value):
    return f"{value:,.1f}" if abs(value) >= 10 else f"{value:.3f}"


def header(fig, title, sub):
    fig.text(0.055, 0.939, title, size=21, color=INK, weight="bold")
    fig.text(0.056, 0.886, sub, size=10, color="#506778")


def report(args):
    out = args.out
    rows = list(csv.DictReader((out / "field_scores.csv").open()))
    summaries = []
    for run in RUNS:
        case = [r for r in rows if r["run"] == run]
        for arm in ("reference", "exact", "residual"):
            block = [r for r in case if r["arm"] == arm and r["field"] != "median"]
            summary = dict(run=run, arm=arm, n_fields=len(block), well_cells=int(block[0]["observed_cells"]))
            for key in [
                "rmse_C",
                "plume_rmse_C",
                "plume_iou",
                "peak_C",
                "label_peak_C",
                "logk_rmse",
                "roughness_ratio",
                "near_pump_logk_rmse",
                "plume_km2",
                "label_plume_km2",
            ]:
                arr = [float(r[key]) for r in block]
                summary[key + "_median"] = float(np.median(arr))
                summary[key + "_min"] = min(arr)
                summary[key + "_max"] = max(arr)
            summaries.append(summary)
    write_csv(out / "run_summary.csv", summaries)
    with PdfPages(out / "Historical_RUN_Recovery.pdf") as pdf:
        fig = plt.figure(figsize=(12, 8.5))
        header(
            fig,
            "Recovering historical heat plumes from boreholes",
            "Four Munich RUNs   /   5 m grid   /   27.5-year PFLOTRAN temperature labels",
        )
        fig.text(
            0.055,
            0.782,
            "The original permeability, historical pressure and 100 pump locations establish the baseline for each RUN. Two alternative\n"
            "permeability models use only the eligible workbook values. They compare exact Gaussian conditioning with a Gaussian field and a fitted\n"
            "local observation residual. Both use the archived spatial registration to assign boreholes to native grid cells.",
            size=11,
            linespacing=1.5,
            color=INK,
        )
        groups = [summaries[i : i + 3] for i in range(0, len(summaries), 3)]
        data = []
        for a, b, c in groups:

            def triple(key, trio=(a, b, c)):
                return "  /  ".join(number(g[key + "_median"]) for g in trio)

            data.append([a["run"], str(a["well_cells"]), triple("rmse_C"), triple("plume_rmse_C"), triple("plume_iou")])
        ax = fig.add_axes([0.055, 0.459, 0.89, 0.23])
        ax.axis("off")
        table = ax.table(
            cellText=data,
            colLabels=["RUN", "Boreholes¹", "Crop RMSE (°C)", "Plume RMSE (°C)", "Plume overlap (IoU)"],
            colLoc="left",
            cellLoc="left",
            colWidths=[0.09, 0.12, 0.25, 0.27, 0.27],
            bbox=[0, 0, 1, 1],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (r, _c), cell in table.get_celld().items():
            cell.set_facecolor(INK if r == 0 else ["#eef4f4", "#f8fbfb"][r % 2])
            cell.set_edgecolor("white")
            cell.get_text().set_color("white" if r == 0 else INK)
        fig.text(
            0.055,
            0.406,
            "Each cell lists original / exact boreholes / fitted residual. Reconstruction entries are medians of four draw scores.",
            size=10,
            color=INK,
        )
        fig.text(
            0.055,
            0.354,
            "¹ Occupied eligible cells per RUN. Overlapping RUN footprints can share a borehole.",
            size=10,
            color=INK,
        )
        fig.text(0.055, 0.284, "What the errors measure", size=14, weight="bold", color=INK)
        fig.text(
            0.055,
            0.170,
            "Every comparison uses the central 1,028 × 1,028 cells on the original RUN grid. Plume RMSE covers PFLOTRAN cells at\n"
            "or above 11.1 °C (0.5 °C above background). Intersection over union (IoU) compares the full areas above this threshold.\n"
            "Each reconstructed prediction is compared with the historical RUN label. Its error includes changes in both permeability\n"
            "and surrogate response. Accuracy for a new permeability field requires a PFLOTRAN result for that same input.",
            size=10.5,
            linespacing=1.45,
            color=INK,
        )
        fig.text(
            0.055,
            0.078,
            "Three additional simulation decks were prepared under common RUN_4 conditions. The new PFLOTRAN simulations are pending.",
            size=10,
            color="#506778",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(12, 7.2))
        fig.subplots_adjust(left=0.085, right=0.97, bottom=0.22, top=0.75, wspace=0.27)
        header(
            fig,
            "Which permeability differences track plume error?",
            "Each marker represents one reconstructed field. Both observation models contribute four draws per RUN.",
        )
        colors = dict(zip(RUNS, [BLUE, TEAL, ORANGE, "#694990"], strict=False))
        for r in rows:
            if not r["field"].isdigit():
                continue
            for ax, key in zip(axes, ("roughness_ratio", "near_pump_logk_rmse"), strict=False):
                ax.scatter(
                    float(r[key]),
                    float(r["plume_rmse_C"]),
                    color=colors[r["run"]],
                    marker="o" if r["arm"] == "exact" else "^",
                    s=44,
                    edgecolors="white",
                    linewidth=0.4,
                    alpha=0.86,
                )
        axes[0].set_xscale("log")
        axes[0].axvline(1, color="#87949b", lw=0.8, ls="--")
        axes[0].set_xlabel("5 m roughness / original RUN roughness")
        axes[1].set_xlabel("Log₁₀ permeability RMSE within 100 m of pumps")
        for ax in axes:
            ax.set_yscale("log")
            ax.set_ylabel("Historical plume temperature RMSE (°C)")
            ax.grid(alpha=0.22)
        handles = [Line2D([], [], marker="s", ls="", color=color, label=run) for run, color in colors.items()]
        handles.extend(
            Line2D([], [], marker=m, ls="", color=INK, label=text) for m, text in [("o", "Exact"), ("^", "Residual")]
        )
        fig.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.092), frameon=False)
        fig.text(
            0.055,
            0.055,
            "Roughness is the RMS difference of log permeability between adjacent cells, averaged over both grid axes.",
            size=10,
            color=INK,
        )
        pdf.savefig(fig)
        plt.close(fig)

        for run in RUNS:
            folder = out / run
            fig = plt.figure(figsize=(12, 8))
            header(
                fig,
                run + "   |   Permeability and temperature",
                "Draw 1 for both reconstructions. Each column uses the original pressure and source locations.",
            )
            grid = fig.add_gridspec(2, 4, left=0.06, right=0.97, bottom=0.233, top=0.786, hspace=0.22, wspace=0.15)
            inp = json.loads((folder / "inputs/manifest.json").read_text())
            wells = np.asarray(inp["cells_rc"])
            ref = np.load(args.root / "data/reference_cases" / run / f"{run}.reference.npy", mmap_mode="r")
            kfields = [
                ref,
                ref,
                *[
                    np.load(folder / "inputs" / a / "conditional_draws_m2.npy", mmap_mode="r")[0]
                    for a in ("exact", "residual")
                ],
            ]
            temps = [np.load(folder / "baseline" / f) for f in ("label_C.npy", "prediction_C.npy")]
            temps.extend(np.load(folder / "predictions" / f"{a}_1_C.npy") for a in ("exact", "residual"))
            knorm = Normalize(
                np.floor(min(np.log10(k.min()) for k in kfields)), np.ceil(max(np.log10(k.max()) for k in kfields))
            )
            cmap = plt.get_cmap("inferno").with_extremes(over="#55b5ca", under="#eeeeee")
            for j, (k, t, label) in enumerate(
                zip(
                    kfields,
                    temps,
                    ["PFLOTRAN", "Original input · LGCNN", "Exact boreholes · LGCNN", "Fitted residual · LGCNN"],
                    strict=False,
                )
            ):
                kax = fig.add_subplot(grid[0, j])
                tax = fig.add_subplot(grid[1, j])
                img = kax.imshow(
                    np.log10(k[::4, ::4]),
                    cmap="viridis",
                    norm=knorm,
                    interpolation="nearest",
                    extent=(-0.5, 2559.5, 2559.5, -0.5),
                )
                kax.scatter(wells[:, 1], wells[:, 0], s=7, edgecolor="white", facecolor="none", lw=0.55)
                kax.add_patch(plt.Rectangle((765.5, 765.5), 1028, 1028, color="white", fill=False, lw=0.8))
                tim = tax.imshow(t, cmap=cmap, vmin=10.6, vmax=14.0, interpolation="nearest")
                truth = temps[0]
                tax.contour(truth, levels=[11.1], colors=["#73cf99"], linewidths=0.32)
                kax.set_title(label, fontsize=10, color=INK, loc="left", weight="bold")
                for ax in [kax, tax]:
                    ax.set(xticks=[], yticks=[])
                if j == 0:
                    kax.set_ylabel("Native permeability")
                    tax.set_ylabel("Temperature crop")
                tax.set_xlabel(f"Peak {t.max():,.2f} °C", fontsize=9)
            fig.colorbar(img, cax=fig.add_axes([0.095, 0.138, 0.32, 0.014]), orientation="horizontal").set_label(
                "Log₁₀ permeability (m²)"
            )
            fig.colorbar(
                tim, cax=fig.add_axes([0.585, 0.138, 0.32, 0.014]), orientation="horizontal", extend="both"
            ).set_label("Temperature (°C)")
            fig.text(
                0.06,
                0.046,
                "White circles mark boreholes. Green outlines the historical PFLOTRAN plume. Blue marks predictions above the displayed 14 °C ceiling.",
                size=9,
                color=INK,
            )
            pdf.savefig(fig, dpi=140)
            if run == "RUN_4":
                fig.savefig(out / "RUN_4_recovery.png", dpi=150)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    report(parser.parse_args())


if __name__ == "__main__":
    main()
