"""Native variance-response maps, with registered fixed-background streamlines."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

from .spatial_explorer import selection_geometry
from .spatial_region import GridGeometry


def _target(ax, selection, offset=(0, 0)):
    """Display canonical edge coordinates on imshow's integer cell centers."""
    points = np.asarray(selection["vertices"]) + np.asarray(offset)[::-1] - 0.5
    if selection["type"] == "point":
        ax.plot(*points[0], marker="+", color="seagreen", markersize=8)
    elif selection["type"] == "rectangle":
        ax.add_patch(
            Rectangle(
                points[0], *(points[1] - points[0]), fill=False, edgecolor="seagreen", linestyle="--", linewidth=1.4
            )
        )
    else:
        ax.add_patch(Polygon(points, closed=True, fill=False, edgecolor="seagreen", linestyle="--", linewidth=1.4))


def _outline(ax, box, offset=(0, 0), color="cyan"):
    r0, r1, c0, c1 = box
    ax.add_patch(
        Rectangle(
            (c0 - offset[1] - 0.5, r0 - offset[0] - 0.5), c1 - c0, r1 - r0, fill=False, edgecolor=color, linewidth=1.1
        )
    )


def plot_responses(folder, experiment, rows):
    base = experiment["source_plan"]
    ids = experiment["patch_ids"]
    patches = {p["id"]: p for p in base["scan"]["patches"]}
    levels = experiment["variance_levels"][1:]
    h, w = base["output_shape"]
    ih, iw = base["input_shape"]
    grid = GridGeometry((ih, iw), (h, w), base["cell_size_m"])
    selection, _, _ = selection_geometry(base["selection"], grid, "output")
    input_max = 0.0
    for key in ids:
        with np.load(Path(folder) / f"{key}-input.npz") as data:
            input_max = max(input_max, float(data["unit_variance_log10"].max()))
    for b in range(experiment["backgrounds"]):
        directory = Path(folder) / f"background-{b:02}"
        with np.load(directory / "reference.npz") as data:
            central, outer = data["stage2_streamlines"]
        sh, sw = central.shape
        sr, sc = (ih - sh) // 2, (iw - sw) // 2
        r, c = (sh - h) // 2, (sw - w) // 2
        # Fading streamer values carry path information; any nonzero cell belongs to a path.
        channels = (central != 0) | (outer != 0)
        crop_lines = channels[r : r + h, c : c + w]
        outline = np.zeros((h, w, 4), dtype=np.uint8)
        outline[crop_lines] = (48, 48, 48, 90)
        crop_offset = (sr + r, sc + c)
        # All compared patches and levels share ranges within this background.
        vmax, dmax = 0.0, 0.0
        for key in ids:
            for j in range(len(levels)):
                with np.load(directory / key / f"level-{j:02}.npz") as data:
                    vmax = max(vmax, float(data["variance_C2"].max()))
                    dmax = max(dmax, float(np.abs(data["mean_change_C"]).max()))
        for key in ids:
            target = directory / key
            overview = Figure(figsize=(12.8, 4.1), constrained_layout=True)
            FigureCanvasAgg(overview)
            domain, input_ax, curve = overview.subplots(1, 3)
            domain.imshow(
                channels,
                cmap="Greys",
                vmin=0,
                vmax=1,
                interpolation="nearest",
                extent=(sc - 0.5, sc + sw - 0.5, sr + sh - 0.5, sr - 0.5),
            )
            _outline(
                domain, [crop_offset[0], crop_offset[0] + h, crop_offset[1], crop_offset[1] + w], color="steelblue"
            )
            _outline(domain, patches[key]["bbox"], color="darkorange")
            _target(domain, selection, crop_offset)
            pr0, pr1, pc0, pc1 = patches[key]["bbox"]
            row_lo, row_hi = min(pr0, crop_offset[0]), max(pr1, crop_offset[0] + h)
            col_lo, col_hi = min(pc0, crop_offset[1]), max(pc1, crop_offset[1] + w)
            pad = max(row_hi - row_lo, col_hi - col_lo) * 0.08
            domain.set(
                xlim=(max(0, col_lo - pad) - 0.5, min(iw, col_hi + pad) - 0.5),
                ylim=(min(ih, row_hi + pad) - 0.5, max(0, row_lo - pad) - 0.5),
                xlabel="Input column",
                ylabel="Input row",
                title="Reference streamlines",
            )
            domain.set_xlabel("Orange patch · blue crop · green target", fontsize=9)
            with np.load(Path(folder) / f"{key}-input.npz") as data:
                im = input_ax.imshow(
                    data["unit_variance_log10"],
                    cmap="viridis",
                    vmin=0,
                    vmax=max(input_max, 1e-15),
                    interpolation="nearest",
                    extent=(pc0 - 0.5, pc1 - 0.5, pr1 - 0.5, pr0 - 0.5),
                )
            overview.colorbar(im, ax=input_ax, shrink=0.74)
            input_ax.set(title="Patch variance at unit multiplier", xlabel="Input column", ylabel="Input row")
            response = [v for v in rows if v["background"] == b and v["patch"] == key]
            for col, label in [
                ("roi_mean_cell_variance_C2", "Mean of cell variances"),
                ("variance_of_roi_mean_C2", "Variance of regional mean"),
            ]:
                x = np.array([v["multiplier"] for v in response])
                y = np.array([v[col] for v in response])
                (line,) = curve.plot(x, y, "o-", label=label)
                curve.plot(x, x * (x @ y) / (x @ x), "--", color=line.get_color(), linewidth=1)
            curve.set(
                xlabel="Log-permeability variance multiplier",
                ylabel="Temperature variance (°C²)",
                title="Regional response and linear fits",
            )
            curve.legend(fontsize=8)
            overview.savefig(target / "response.png", dpi=130)
            overview.clear()
            # One image per level keeps maps legible for any number of requested levels.
            for j, a in enumerate(levels):
                fig = Figure(figsize=(8.6, 4.1), constrained_layout=True)
                FigureCanvasAgg(fig)
                with np.load(target / f"level-{j:02}.npz") as data:
                    panels = [
                        (data["variance_C2"], "magma", 0.0, max(vmax, 1e-15), "Variance (°C²)"),
                        (data["mean_change_C"], "RdBu_r", -max(dmax, 1e-12), max(dmax, 1e-12), "Mean change (°C)"),
                    ]
                for ax, (v, palette, low, high, label) in zip(fig.subplots(1, 2), panels, strict=False):
                    im = ax.imshow(v, cmap=palette, vmin=low, vmax=high, interpolation="nearest")
                    ax.imshow(outline, interpolation="nearest")
                    _outline(ax, patches[key]["bbox"], crop_offset, color="darkorange")
                    _target(ax, selection)
                    ax.set(
                        xlim=(-0.5, w - 0.5),
                        ylim=(h - 0.5, -0.5),
                        xlabel="Output column",
                        ylabel="Output row",
                        title=label,
                    )
                    fig.colorbar(im, ax=ax, shrink=0.78)
                fig.suptitle(f"{key} · background {b} · variance multiplier {a:g}")
                fig.savefig(target / f"level-{j:02}.png", dpi=130)
                fig.clear()


def write_report(folder, experiment, rows):
    from html import escape

    case = experiment["source_plan"]["case"]
    sections = []
    for b in range(experiment["backgrounds"]):
        for patch in experiment["patch_ids"]:
            directory = f"background-{b:02}/{patch}"
            selected = [r for r in rows if r["background"] == b and r["patch"] == patch]
            table = []
            for j, r in enumerate(selected):
                link = (
                    "Fixed reference"
                    if j == 0
                    else f'<a href="{directory}/level-{j - 1:02}.png">Variance and mean-change maps</a>'
                )
                table.append(
                    f"<tr><td>{r['multiplier']:g}</td><td>{r['roi_mean_cell_variance_C2']:.5g}</td>"
                    f"<td>{r['variance_of_roi_mean_C2']:.5g}</td><td>{r['roi_mean_change_C']:.5g}</td><td>{link}</td></tr>"
                )
            sections.append(
                f"<section><h2>Background {b} · {escape(patch)}</h2>"
                f'<img src="{directory}/response.png" loading="lazy" alt="Reference paths, patch location and regional variance curves">'
                "<table><thead><tr><th>Variance multiplier</th><th>Mean cell variance (°C²)</th>"
                "<th>Variance of regional mean (°C²)</th><th>Mean change (°C)</th><th>Native crop</th>"
                "</tr></thead><tbody>" + "".join(table) + "</tbody></table></section>"
            )
    title = "Temperature response to localized permeability variance"
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>body{{max-width:64rem;margin:auto;padding:2rem;font:1rem/1.5 system-ui;color:#18353e}}
h1,h2{{line-height:1.2}}img{{max-width:100%}}section{{margin-top:2.5rem;overflow-x:auto}}
td,th{{text-align:left;padding:.45rem .65rem;border-bottom:1px solid #cfdbde}}table{{border-collapse:collapse}}
a{{color:#066174}}</style><main><h1>{title}</h1>
<p>{escape(experiment["source_plan"]["reference_id"])} · {escape(case["profile"])} · {case["observations"]} exact readings ·
{experiment["draws"]} paired residual draws per fixed background.</p>
<p>The multiplier scales variance in tapered log permeability. Temperature variance is centered within each background.
Dashed curves are least-squares fits through zero. Orange outlines mark the input patch, blue the temperature crop, and green the selected output region. The input heatmap shows variance in squared log10-permeability units at multiplier one.</p>
<p><a href="variance_response.csv">Regional quantities</a> · <a href="scaling.csv">Fits and paired bootstrap intervals</a>
 · <a href="experiment.json">Experiment definition</a></p>{"".join(sections)}</main></html>"""
    (Path(folder) / "report.html").write_text(page, encoding="utf8")
