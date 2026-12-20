"""Report temperature tolerances along reference-anchored permeability paths."""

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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ..experiments.legacy.run_recovery import RUNS
from ..experiments.legacy.run_recovery_scores import PLUME_C, rms, write_csv
from ..io import sha256_file
from ..sampling.controlled_fields import physical_permeability
from ..validation.temperature import center_crop_2d

INK = "#173747"
COLORS = ("#12677c", "#ba572a", "#62529d", "#42884a")
ARMS = ("exact", "residual")


def load_results(folder, historical_label):
    detail = folder / "refined_scores.csv"
    refinement = json.loads((folder / "refined_complete.json").read_text())
    with detail.open(newline="", encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    setup = json.loads((folder / "setup.json").read_text())
    complete = json.loads((folder / "complete.json").read_text())
    if sha256_file(detail) != refinement["scores_sha256"] or len(raw) != refinement["n_rows"]:
        raise ValueError(f"Incomplete or changed table for {folder}")
    baseline = np.load(folder / "reference_C.npy").astype(float)
    plume = np.load(historical_label).astype(float) >= PLUME_C
    shifts = {}
    rows = []
    for row in raw:
        for key in ("draw", "seed"):
            row[key] = int(row[key])
        row["accepted"] = row["accepted"] == "True"
        for key in list(row):
            if key not in {"draw", "seed", "accepted", "run", "arm", "temperature_file", "temperature_sha256"}:
                row[key] = float(row[key])
        assert row["accepted"] == all(
            row[k] <= limit for k, limit in zip(("rmse_C", "plume_rmse_C"), setup["thresholds_C"], strict=False)
        )
        filename = row["temperature_file"]
        if filename not in shifts:
            shift = np.load(folder / filename).astype(float) - baseline
            shifts[filename] = rms(shift), rms(shift[plume])
        row["temperature_shift_from_baseline_C"], row["plume_shift_from_baseline_C"] = shifts[filename]
        rows.append(row)
    return rows, setup, complete["reference"]


def summarize(run, rows, limits):
    paths, brackets = [], []
    for arm in ARMS:
        for draw in sorted({r["draw"] for r in rows if r["arm"] == arm}):
            pts = sorted((r for r in rows if r["arm"] == arm and r["draw"] == draw), key=lambda r: r["alpha"])
            good = [r for r in pts if r["accepted"]]
            best = max(good, key=lambda r: r["logk_rmse"]) if good else None
            paths.append(
                dict(
                    run=run,
                    arm=arm,
                    draw=draw,
                    seed=pts[0]["seed"],
                    n_tested=len(pts),
                    n_passing=len(good),
                    first_passing_alpha=good[0]["alpha"] if good else None,
                    **{
                        k: best[k] if best else None
                        for k in (
                            "alpha",
                            "logk_rmse",
                            "roughness_5m",
                            "rmse_C",
                            "plume_rmse_C",
                            "plume_iou",
                            "borehole_rmse",
                            "temperature_file",
                            "temperature_shift_from_baseline_C",
                            "plume_shift_from_baseline_C",
                        )
                    },
                )
            )
            for a, b in zip(pts, pts[1:], strict=False):
                for metric, key, threshold in (
                    ("crop", "rmse_C", limits[0]),
                    ("plume", "plume_rmse_C", limits[1]),
                    ("joint", "accepted", None),
                ):
                    left = a[key] if threshold is None else a[key] <= threshold
                    right = b[key] if threshold is None else b[key] <= threshold
                    if left != right:
                        brackets.append(
                            dict(
                                run=run,
                                arm=arm,
                                draw=draw,
                                criterion=metric,
                                alpha_left=a["alpha"],
                                alpha_right=b["alpha"],
                                left_pass=left,
                                right_pass=right,
                                D_left=a["logk_rmse"],
                                D_right=b["logk_rmse"],
                                crop_left_C=a["rmse_C"],
                                crop_right_C=b["rmse_C"],
                                plume_left_C=a["plume_rmse_C"],
                                plume_right_C=b["plume_rmse_C"],
                            )
                        )
    return paths, brackets


def header(fig, title, subtitle):
    fig.text(0.055, 0.939, title, size=21, weight="bold", color=INK)
    fig.text(0.055, 0.885, subtitle, size=10, color="#506778")


def max_path(paths, arm):
    passed = [r for r in paths if r["arm"] == arm and r["n_passing"]]
    return max(passed, key=lambda r: r["logk_rmse"]) if passed else None


def summary_page(pdf, studies):
    fig = plt.figure(figsize=(12, 8.5))
    _, _, setup, _ = next(iter(studies.values()))
    limits = setup["thresholds_C"]
    header(
        fig,
        "How far can permeability depart from the RUN map?",
        f"Historical temperature recovery   /   Crop RMSE ≤ {limits[0]:.2f} °C and plume RMSE ≤ {limits[1]:.2f} °C",
    )
    fig.text(
        0.055,
        0.785,
        "Each of four measured-well draws per observation model moves toward a reference map corrected using the same boreholes.\n"
        "We vary the blend in log permeability, apply the frozen LGCNN with the RUN’s original pressure and pumps, and compare\n"
        "the resulting temperature to the published PFLOTRAN simulation at 27.5 years.",
        size=10.5,
        linespacing=1.5,
        color=INK,
    )
    data = []
    for run, (_, paths, _, ref) in studies.items():
        best = [max_path(paths, a) for a in ARMS]

        def disp(p):
            return f"{p['logk_rmse']:.3f}   (α = {p['alpha']:.3f})" if p else "None passed"

        counts = [sum(r["n_passing"] > 0 for r in paths if r["arm"] == a) for a in ARMS]
        data.append(
            [
                run,
                f"{ref['rmse_C']:.3f} / {ref['plume_rmse_C']:.3f}",
                disp(best[0]),
                disp(best[1]),
                f"{counts[0]} / {counts[1]}",
            ]
        )
    ax = fig.add_axes([0.055, 0.482, 0.89, 0.212])
    ax.axis("off")
    tab = ax.table(
        cellText=data,
        colLabels=["RUN", "Raw map RMSE¹", "Largest D · exact", "Largest D · residual", "Paths passing²"],
        colWidths=[0.09, 0.205, 0.26, 0.26, 0.185],
        bbox=[0, 0, 1, 1],
        cellLoc="left",
        colLoc="left",
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    for (r, _c), cell in tab.get_celld().items():
        cell.set_facecolor(INK if r == 0 else ["#eef4f4", "#f7fafb"][r % 2])
        cell.set_edgecolor("white")
        cell.get_text().set_color("white" if r == 0 else INK)
    fig.text(
        0.055,
        0.411,
        "¹ Crop / historical plume, in °C.   ² Draw paths containing any passing point, exact / residual (four paths per arm).",
        size=9.5,
        color=INK,
    )
    fig.text(0.055, 0.329, "Reading the distance", size=14, weight="bold", color=INK)
    fig.text(
        0.055,
        0.218,
        "D is the full-grid RMS difference in log₁₀ permeability from the original, uncorrected RUN map. Each entry is the largest D\n"
        "observed among passing fields in that arm. At α = 0 the field is the original borehole-only draw. At α = 1 it is the corrected\n"
        "map. Exact paths preserve each registered borehole value. Residual paths allow local differences under the fitted model.",
        size=10.5,
        linespacing=1.5,
        color=INK,
    )
    fig.text(
        0.055,
        0.095,
        "The historical plume consists of label cells at or above 11.1 °C. Acceptance uses the two RMSE limits. The figures and data\n"
        "also report footprint overlap (IoU). These exploratory limits and the sampled paths constrain the scope of the result.",
        size=10.5,
        linespacing=1.5,
        color=INK,
    )
    pdf.savefig(fig)
    plt.close(fig)


def path_page(pdf, run, rows, paths, setup, inputs, reference):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.3))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.17, top=0.79, hspace=0.41, wspace=0.31)
    header(
        fig,
        run + "   |   Temperature response along the blend",
        "Colored points show every evaluated field. Lines link adjacent observations. Large circles mark the largest passing D on each path.",
    )
    keys = ("rmse_C", "plume_rmse_C", "logk_rmse")
    for i, arm in enumerate(ARMS):
        for j, (key, label) in enumerate(
            zip(keys, ("Crop RMSE (°C)", "Plume RMSE (°C)", "Distance D (log₁₀ units)"), strict=False)
        ):
            ax = axes[i, j]
            for p in (v for v in paths if v["arm"] == arm):
                pts = [r for r in rows if r["arm"] == arm and r["draw"] == p["draw"]]
                color = COLORS[(p["draw"] - 1) % len(COLORS)]
                ax.plot([r["alpha"] for r in pts], [r[key] for r in pts], ".-", color=color, lw=1, ms=5)
                if p["n_passing"]:
                    ax.scatter(p["alpha"], p[key], s=56, edgecolor=color, facecolor="none", lw=1.3, zorder=3)
            if j < 2:
                ax.axhline(setup["thresholds_C"][j], ls="--", color="#263f47", lw=1)
                ax.axhline(reference[key], ls=":", color="#666666", lw=1.2)
                ax.set_yscale("log")
            ax.set(xlim=(-0.035, 1.035), xticks=[0, 0.25, 0.5, 0.75, 1.0])
            if i == 0:
                ax.set_title(label, fontsize=11, color=INK)
            if i == 1:
                ax.set_xlabel("Blend α")
            if j == 0:
                ax.set_ylabel("Exact boreholes" if i == 0 else "Fitted residual")
            ax.grid(alpha=0.21)
    handles = [Line2D([], [], marker="o", color=color, lw=1, label=f"Draw {j + 1}") for j, color in enumerate(COLORS)]
    handles.extend(
        [
            Line2D([], [], ls="--", color=INK, label="RMSE limit"),
            Line2D([], [], ls=":", color="#666666", label="Original map RMSE"),
        ]
    )
    fig.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.055), frameon=False)
    exact = inputs["arms"]["exact"]["law"]
    soft = inputs["arms"]["residual"]["law"]
    fig.text(
        0.085,
        0.028,
        f"{len(inputs['cells_rc'])} borehole cells. Fitted Gaussian row scales: "
        f"{exact['correlation']['ell_row_m']:,.1f} m (exact), {soft['correlation']['ell_row_m']:,.1f} m (residual). "
        f"Independent residual share of log-permeability variance: {soft['residual_fraction']:.1%}.",
        size=9,
        color=INK,
    )
    pdf.savefig(fig)
    plt.close(fig)


def map_page(pdf, root, studies, recovery):
    fig, axes = plt.subplots(len(studies), 4, figsize=(10.5, 11), squeeze=False)
    fig.subplots_adjust(left=0.087, right=0.968, top=0.846, bottom=0.12, wspace=0.08, hspace=0.2)
    header(
        fig,
        "Temperatures of the most distant passing fields",
        "Historical 5.14 km crop   /   Green contour marks the PFLOTRAN plume at 11.1 °C",
    )
    cmap = plt.get_cmap("inferno").with_extremes(over="#6cc8d2", under="#dddddd")
    for i, (run, (_, paths, _, _)) in enumerate(studies.items()):
        label = np.load(recovery / run / "baseline/label_C.npy")
        baseline = np.load(recovery / run / "baseline/prediction_C.npy")
        winners = [max_path(paths, a) for a in ARMS]
        images = [label, baseline, *[np.load(root / run / r["temperature_file"]) if r else None for r in winners]]
        for j, t in enumerate(images):
            ax = axes[i, j]
            ax.set(xticks=[], yticks=[])
            if i == 0:
                ax.set_title(
                    ["PFLOTRAN", "Original k · LGCNN", "Exact · LGCNN", "Residual · LGCNN"][j], fontsize=10, color=INK
                )
            if t is None:
                ax.text(0.5, 0.5, "None passed", ha="center", va="center", transform=ax.transAxes)
                continue
            im = ax.imshow(t, cmap=cmap, vmin=10.6, vmax=14.0, interpolation="nearest")
            ax.contour(label, levels=[11.1], colors=["#70d095"], linewidths=0.35)
            if j == 0:
                ax.set_ylabel(run)
            if j >= 2:
                p = winners[j - 2]
                ax.set_xlabel(f"D {p['logk_rmse']:.3f}  ·  IoU {p['plume_iou']:.3f}", fontsize=8)
    fig.colorbar(im, cax=fig.add_axes([0.32, 0.052, 0.39, 0.012]), orientation="horizontal", extend="both").set_label(
        "Temperature (°C)"
    )
    pdf.savefig(fig, dpi=130)
    fig.savefig(root / "passing_temperature_fields.png", dpi=135)
    plt.close(fig)


def winner_field(out, recovery, run, arm, choice):
    draws = np.load(recovery / run / "inputs" / arm / "conditional_draws_m2.npy", mmap_mode="r")
    field = draws[choice["draw"] - 1]
    alpha = choice["alpha"]
    if alpha == 0:
        return field
    anchor = np.load(out / run / (arm + "_anchor_log10.npy"), mmap_mode="r")
    return physical_permeability((1 - alpha) * np.log10(field.astype(float)) + alpha * anchor)


def permeability_page(pdf, args, summaries):
    fig, axes = plt.subplots(2, len(RUNS), figsize=(12, 8.5), squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.79, bottom=0.22, wspace=0.12, hspace=0.36)
    header(
        fig,
        "Where do the passing permeability fields differ?",
        "Color shows the signed log₁₀ permeability difference from the original map. Rings mark borehole cells. The box marks the temperature crop.",
    )
    for col, run in enumerate(RUNS):
        source = args.root / "data/reference_cases" / run / f"{run}.reference.npy"
        baseline = json.loads((args.recovery / run / "baseline/manifest.json").read_text())
        if sha256_file(source) != baseline["reference_sha256"]:
            raise ValueError(f"Changed reference map for {run}")
        reference = np.log10(np.load(source).astype(float))
        label = np.load(args.recovery / run / "baseline/label_C.npy")
        # Match the double-precision temperature comparison for float32 label values.
        plume = label.astype(float) >= PLUME_C
        measurements = json.loads((args.recovery / run / "inputs/manifest.json").read_text())
        cells = np.asarray(measurements["cells_rc"])
        top, left = (np.array(reference.shape) - label.shape) // 2
        for i, arm in enumerate(ARMS):
            ax = axes[i, col]
            ax.set(xticks=[], yticks=[], aspect="equal")
            if i == 0:
                ax.set_title(run, fontsize=11, color=INK)
            if col == 0:
                ax.set_ylabel("Exact boreholes" if i == 0 else "Fitted residual")
            winner = next(s for s in summaries if (s["run"], s["arm"]) == (run, arm))
            winner.update(crop_logk_rmse=None, historical_plume_logk_rmse=None)
            if winner["draw"] is None:
                ax.text(0.5, 0.5, "None passed", ha="center", va="center", transform=ax.transAxes)
                continue
            k = winner_field(args.out, args.recovery, run, arm, winner)
            diff = np.log10(k.astype(float)) - reference
            if not np.isclose(rms(diff), winner["logk_rmse"], rtol=1e-8, atol=1e-12):
                raise ValueError(f"Reconstructed field differs from scored field: {run} {arm}")
            crop = center_crop_2d(diff, label.shape)
            winner["crop_logk_rmse"] = rms(crop)
            winner["historical_plume_logk_rmse"] = rms(crop[plume])
            # Downsample the display only. All distances above use the native grid.
            ax.imshow(
                diff[::4, ::4],
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
                interpolation="antialiased",
                extent=(-0.5, reference.shape[1] - 0.5, reference.shape[0] - 0.5, -0.5),
            )
            ax.scatter(cells[:, 1], cells[:, 0], s=7, facecolors="none", edgecolors="#263740", linewidths=0.4)
            ax.add_patch(
                Rectangle((left - 0.5, top - 0.5), label.shape[1], label.shape[0], ec="#141d28", fill=False, lw=0.9)
            )
            ax.set_xlabel(f"Full {winner['logk_rmse']:.3f}   /   Crop {winner['crop_logk_rmse']:.3f}", fontsize=9)
    scale = plt.cm.ScalarMappable(norm=plt.Normalize(-1, 1), cmap="RdBu_r")
    fig.colorbar(
        scale, cax=fig.add_axes([0.32, 0.109, 0.39, 0.016]), orientation="horizontal", extend="both"
    ).set_label("log₁₀(k / k_reference)")
    fig.text(
        0.085,
        0.042,
        "A difference of +1 means tenfold higher permeability. Full and crop labels give RMS log₁₀ differences.",
        size=10,
        color=INK,
    )
    pdf.savefig(fig, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("run_output/gradual_matching"))
    parser.add_argument("--recovery", type=Path, default=Path("run_output/run_recovery"))
    args = parser.parse_args()
    studies = {}
    scores = []
    paths = []
    brackets = []
    arm_summary = []
    for run in RUNS:
        rows, setup, ref = load_results(args.out / run, args.recovery / run / "baseline/label_C.npy")
        if studies and setup["thresholds_C"] != next(iter(studies.values()))[2]["thresholds_C"]:
            raise ValueError("Thresholds differ across RUNs")
        cases, intervals = summarize(run, rows, setup["thresholds_C"])
        studies[run] = (rows, cases, setup, ref)
        scores.extend(rows)
        paths.extend(cases)
        brackets.extend(intervals)
        for arm in ARMS:
            choice = max_path(cases, arm)
            p = [v for v in cases if v["arm"] == arm]
            arm_summary.append(
                dict(
                    run=run,
                    arm=arm,
                    draw_paths=len(p),
                    passing_paths=sum(i["n_passing"] > 0 for i in p),
                    **{
                        k: choice[k] if choice else None
                        for k in (
                            "draw",
                            "alpha",
                            "logk_rmse",
                            "roughness_5m",
                            "rmse_C",
                            "plume_rmse_C",
                            "plume_iou",
                            "temperature_file",
                            "temperature_shift_from_baseline_C",
                            "plume_shift_from_baseline_C",
                        )
                    },
                )
            )
    write_csv(args.out / "all_points.csv", scores)
    write_csv(args.out / "maximum_by_draw.csv", paths)
    with (args.out / "threshold_brackets.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=(
                "run",
                "arm",
                "draw",
                "criterion",
                "alpha_left",
                "alpha_right",
                "left_pass",
                "right_pass",
                "D_left",
                "D_right",
                "crop_left_C",
                "crop_right_C",
                "plume_left_C",
                "plume_right_C",
            ),
        )
        writer.writeheader()
        writer.writerows(brackets)
    with PdfPages(args.out / "Gradual_Field_Matching.pdf") as pdf:
        summary_page(pdf, studies)
        map_page(pdf, args.out, studies, args.recovery)
        permeability_page(pdf, args, arm_summary)
        for run, (pts, p, setup, reference) in studies.items():
            inputs = json.loads((args.recovery / run / "inputs/manifest.json").read_text())
            path_page(pdf, run, pts, p, setup, inputs, reference)
    write_csv(args.out / "maximum_by_run.csv", arm_summary)
    with ZipFile(args.out / "Matching_Results.zip", "w", ZIP_DEFLATED, compresslevel=2) as z:
        z.write(args.root / "docs/gradual_field_matching.md", "study_method.md")
        for f in ("all_points.csv", "maximum_by_draw.csv", "maximum_by_run.csv", "threshold_brackets.csv"):
            z.write(args.out / f, f)
        for run in RUNS:
            for name in ("setup.json", "refinement_setup.json", "refined_complete.json"):
                z.write(args.out / run / name, f"{run}/{name}")
            z.write(args.out / run / "complete.json", f"{run}/complete.json")
            z.write(args.root / "data/reference_cases" / run / f"{run}.reference.npy", f"{run}/original_field_m2.npy")
            inputs = json.loads((args.recovery / run / "inputs/manifest.json").read_text())
            assumptions = {
                "borehole_cells_row_column": inputs["cells_rc"],
                "borehole_log10_m2": inputs["logs"],
                "seeds": inputs["seeds"],
                "laws": {arm: inputs["arms"][arm]["law"] for arm in ARMS},
                "grid_spacing_m": 5,
            }
            z.writestr(f"{run}/conditioning.json", json.dumps(assumptions, indent=2))
            z.write(args.recovery / run / "baseline/label_C.npy", f"{run}/historical_label_C.npy")
            z.write(args.out / run / "reference_C.npy", f"{run}/original_lgcnn_C.npy")
            for arm in ARMS:
                p = max_path(studies[run][1], arm)
                if p is None:
                    continue
                z.write(args.out / run / p["temperature_file"], f"{run}/{arm}_winner_C.npy")
                k = winner_field(args.out, args.recovery, run, arm, p)
                with z.open(f"{run}/{arm}_winner_m2.npy", "w") as stream:
                    np.lib.format.write_array(stream, k, allow_pickle=False)


if __name__ == "__main__":
    main()
