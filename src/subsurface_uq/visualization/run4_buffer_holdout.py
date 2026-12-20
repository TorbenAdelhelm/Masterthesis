"""Plot the measured locations, spatial folds and predictive scores for the RUN_4 buffer study."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def render(folder):
    predictions = read_rows(folder / "predictions.csv")
    wells = read_rows(folder / "wells.csv")
    scores = {(int(r["guard_m"]), r["model"], r["pool"], r["group"]): r for r in read_rows(folder / "scores.csv")}
    settings = json.loads((folder / "fits.json").read_text())
    block_km = settings["block_m"] / 1000
    folds = {int(r["excel_row"]): int(r["fold"]) for r in predictions}
    assignments = {(int(r["block_row"]), int(r["block_col"])): int(r["fold"]) for r in predictions}
    palette = ["#16697a", "#b75b21", "#6d5596"]
    ink = "#163844"
    fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
    fig.text(0.055, 0.935, "Do exterior boreholes improve RUN_4 predictions?", size=21, weight="bold", color=ink)
    fig.text(
        0.055,
        0.891,
        "55 interior sites, 13 additional sites within 1 km outside the domain. Every interior reading is held out once per design.",
        size=10.4,
    )

    ax = fig.add_axes([0.075, 0.23, 0.365, 0.55])
    for (r, c), fold in assignments.items():
        ax.add_patch(
            Rectangle(
                (c * block_km, r * block_km),
                block_km,
                block_km,
                facecolor=palette[fold - 1],
                edgecolor="white",
                alpha=0.13,
                zorder=0,
            )
        )
    for w in wells:
        inside = w["interior"] == "True"
        row = int(w["excel_row"])
        ax.scatter(
            float(w["local_col_m"]) / 1000,
            float(w["local_row_m"]) / 1000,
            marker="o" if inside else "D",
            color=palette[folds[row] - 1] if inside else ink,
            edgecolors="white",
            linewidths=0.5,
            s=35 if inside else 30,
        )
    ax.add_patch(Rectangle((-0.0025, -0.0025), 12.8, 12.8, fill=False, lw=1.2, edgecolor=ink))
    ax.set(aspect="equal", xlim=(-1.5, 14.3), ylim=(14.3, -1.5), xlabel="Native column (km)", ylabel="Native row (km)")
    ax.set_title("Sites and held-out 2 km blocks", fontsize=13, loc="left")
    handles = [Line2D([], [], lw=0, marker="o", color=c, label=f"Fold {i}") for i, c in enumerate(palette, 1)]
    handles.append(Line2D([], [], lw=0, marker="D", color=ink, label="Exterior"))
    ax.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        handletextpad=0.2,
        columnspacing=0.7,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        fontsize=8.5,
    )

    right = 0.50
    fig.text(right, 0.80, "Pooled error on the same 55 wells", weight="bold", size=13, color=ink)
    tab_ax = fig.add_axes([right, 0.565, 0.45, 0.197])
    tab_ax.axis("off")
    data = []
    for guard in settings["guard_m"]:
        for model in ("exact", "residual"):
            values = [float(scores[guard, model, pool, "all"]["rmse"]) for pool in ("interior", "plus_exterior")]
            data.append(
                [f"{guard} m", model.capitalize(), *[f"{v:.3f}" for v in values], f"{values[1] - values[0]:+.3f}"]
            )
    table = tab_ax.table(
        cellText=data, colLabels=["Guard", "Model", "55 pool", "68 pool", "Change"], cellLoc="center", bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.7)
    for (r, _c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(ink if r == 0 else ["#f1f5f6", "#e7eeef"][r % 2])
        cell.get_text().set_color("white" if r == 0 else ink)
    fig.text(right, 0.530, "RMSE in log₁₀ permeability. A negative change favors the 68-well pool.", size=9)
    fig.text(right, 0.484, "Fold-level change with the 0 m guard", weight="bold", size=13, color=ink)
    bars = fig.add_axes([right + 0.052, 0.225, 0.382, 0.213])
    pos = np.arange(3)
    for j, model in enumerate(("exact", "residual")):
        changes = [
            float(scores[0, model, "plus_exterior", f"fold_{k}"]["rmse"])
            - float(scores[0, model, "interior", f"fold_{k}"]["rmse"])
            for k in range(1, 4)
        ]
        bars.bar(
            pos + (j - 0.5) * 0.32,
            changes,
            width=0.32,
            color=[ink, "#bb682e"][j],
            label=["Exact", "Fitted residual"][j],
        )
    bars.axhline(0, color="black", lw=0.65)
    bars.set(xticks=pos, xticklabels=["Fold 1", "Fold 2", "Fold 3"], ylabel="Change in RMSE")
    bars.spines[["top", "right"]].set_visible(False)
    bars.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
    fig.text(
        0.055,
        0.079,
        "Both models refit the log-permeability distribution and Gaussian covariance using training readings. "
        "Entire test blocks are excluded from both pools.\nThe 500 m check also excludes wells around those blocks. "
        "The map supplies the RUN footprint. All permeability targets and training values come from the workbook.",
        fontsize=9.4,
        linespacing=1.5,
    )
    fig.savefig(folder / "RUN_4_Borehole_Holdout.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("run_output/run4_buffer_holdout"))
    render(parser.parse_args().out)
