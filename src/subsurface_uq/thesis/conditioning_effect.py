"""General effect of borehole conditioning, separated from one particular set of borehole values.

One conditional ensemble answers "what do *these* boreholes imply?". Its centre moves with
the borehole values, so a shift against the unconditional ensemble says nothing about
conditioning in general. This module compares ensembles for several hidden fields, each with
the same borehole layouts:

* **Shift:** conditional minus unconditional median. Averaged over the hidden fields, the
  conditional *means* must return the unconditional mean (law of total expectation), because
  the hidden fields come from the same prior. ``mean_check`` tests this.
* **Spread:** conditional SD divided by the unconditional SD.
* **Explained share:** ``1 - mean(Var_conditional) / Var_unconditional``, the part of the
  output variance that boreholes of this layout remove on average (law of total variance).
* **Layout effect:** paired difference between two layouts on the same hidden fields.

The hidden field is the unit of replication. Intervals are therefore t or bootstrap intervals
over hidden fields; the runs within an ensemble only add Monte Carlo noise.
"""

from __future__ import annotations

import csv
import json
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

Array = np.ndarray

QOIS = {
    "area_dT1_m2": "area > 1 °C above background [m²]",
    "max_dT_C": "maximum warming [°C]",
    "window_mean_dT_C": "mean warming in the window [°C]",
}
WINDOW = (104, 184, 74, 138)  # output grid, as in uq_report
CELL_AREA_M2 = 25.0


def ensemble_qois(
    folder: Path, *, background: float = 10.6, threshold: float = 1.0, max_runs: int | None = None
) -> dict[str, Array]:
    """Scalar QoIs of every stored run of one workflow output folder."""
    files = sorted(f for f in (folder / "ensemble").glob("[0-9]*.npz") if not f.name.endswith(".tmp.npz"))[:max_runs]
    if len(files) < 2:
        raise ValueError(f"{folder}/ensemble holds fewer than two runs")
    r0, r1, c0, c1 = WINDOW
    rows = []
    for f in files:
        with np.load(f) as d:
            dt = np.asarray(d["T"], dtype=np.float64) - background
        rows.append((np.count_nonzero(dt > threshold) * CELL_AREA_M2, dt.max(), dt[r0:r1, c0:c1].mean()))
    return dict(zip(QOIS, np.asarray(rows, dtype=float).T, strict=True))


def t_interval(values: Array) -> tuple[float, float, float]:
    """Mean and 95 % t interval over hidden fields."""
    v = np.asarray(values, dtype=float)
    half = float(stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    mean = float(v.mean())
    return mean, mean - half, mean + half


def compare(
    cases: Mapping[str, Mapping[int, Mapping[str, Array]]], baseline: Mapping[str, Array], *, seed: int = 0
) -> dict[str, Any]:
    """Statistics for ``cases[layout][truth_seed][qoi]`` against the unconditional ``baseline``."""
    seeds = sorted(next(iter(cases.values())))
    if len(seeds) < 3 or any(sorted(c) != seeds for c in cases.values()):
        raise ValueError("every layout needs the same hidden fields, at least three")
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, len(seeds), (2000, len(seeds)))
    out: dict[str, Any] = dict(truth_seeds=seeds, layouts=list(cases), per_case=[], layout_summary=[], paired=[])
    table: dict[tuple[str, str, str], Array] = {}
    for layout, fields in cases.items():
        for qoi in QOIS:
            base = np.asarray(baseline[qoi])
            values = [np.asarray(fields[s][qoi]) for s in seeds]
            mean = np.array([v.mean() for v in values])
            shift = np.array([np.median(v) for v in values]) - np.median(base)
            var = np.array([v.var(ddof=1) for v in values])
            ratio = np.sqrt(var / base.var(ddof=1))
            table[layout, qoi, "shift of the median"] = shift
            table[layout, qoi, "SD ratio"] = ratio
            for i, s in enumerate(seeds):
                q50, q95 = np.quantile(values[i], [0.5, 0.95])
                out["per_case"].append(
                    dict(layout=layout, truth_seed=s, qoi=qoi, n=values[i].size, mean=float(mean[i]),
                         sd=float(np.sqrt(var[i])), q50=float(q50), q95=float(q95),
                         shift_median=float(shift[i]), sd_ratio=float(ratio[i]))
                )  # fmt: skip
            explained = 1.0 - var[boot].mean(axis=1) / base.var(ddof=1)
            # Standard error: hidden fields (which already contain the noise within them) plus the baseline.
            gap = float(mean.mean() - base.mean())
            se = float(np.sqrt(mean.var(ddof=1) / len(seeds) + base.var(ddof=1) / base.size))
            shift_ci, ratio_ci = t_interval(shift), t_interval(ratio)
            out["layout_summary"].append(
                dict(
                    layout=layout,
                    qoi=qoi,
                    shift_mean=shift_ci[0],
                    shift_lo=shift_ci[1],
                    shift_hi=shift_ci[2],
                    shift_min=float(shift.min()),
                    shift_max=float(shift.max()),
                    fields_shifted_down=int((shift < 0).sum()),
                    sd_ratio_mean=ratio_ci[0],
                    sd_ratio_lo=ratio_ci[1],
                    sd_ratio_hi=ratio_ci[2],
                    fields_with_smaller_sd=int((ratio < 1).sum()),
                    explained_share=float(1.0 - var.mean() / base.var(ddof=1)),
                    explained_lo=float(np.quantile(explained, 0.025)),
                    explained_hi=float(np.quantile(explained, 0.975)),
                    mean_check_gap=gap,
                    mean_check_z=gap / se if se > 0 else 0.0,
                )
            )
    layouts = list(cases)
    for other in layouts[1:]:
        for qoi in QOIS:
            for statistic in ("shift of the median", "SD ratio"):
                diff = table[other, qoi, statistic] - table[layouts[0], qoi, statistic]
                centre, lo, hi = t_interval(diff)
                out["paired"].append(
                    dict(comparison=f"{other} - {layouts[0]}", qoi=qoi, statistic=statistic, mean=centre, lo=lo, hi=hi)
                )
    return out


def borehole_dependence(result: Mapping[str, Any], log10k: Mapping[str, Mapping[int, float]]) -> list[dict[str, Any]]:
    """Spearman correlation over hidden fields between k at the first borehole and the median output."""
    rows = []
    for layout in result["layouts"]:
        for qoi in QOIS:
            cases = [r for r in result["per_case"] if r["layout"] == layout and r["qoi"] == qoi]
            x = [log10k[layout][r["truth_seed"]] for r in cases]
            test = stats.spearmanr(x, [r["q50"] for r in cases])
            rows.append(dict(layout=layout, qoi=qoi, spearman=float(test.statistic), p_value=float(test.pvalue)))
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    out: Path,
    folders: Mapping[str, Mapping[int, Path]],
    baseline: Path,
    *,
    descriptions: Mapping[str, str],
    max_runs: int | None = None,
    note: str = "",
) -> Path:
    """Evaluate all cases and write JSON, CSV, a PDF and the ZIP for download."""
    cases = {name: {s: ensemble_qois(p, max_runs=max_runs) for s, p in f.items()} for name, f in folders.items()}
    base = ensemble_qois(baseline)
    result = compare(cases, base)
    design = {
        name: {s: json.loads((p / "ensemble" / "boreholes.json").read_text(encoding="utf-8")) for s, p in f.items()}
        for name, f in folders.items()
    }
    log10k = {name: {s: float(d["log10k"][0]) for s, d in by_seed.items()} for name, by_seed in design.items()}
    result["first_borehole"] = borehole_dependence(result, log10k)
    result["first_borehole_log10k"] = log10k
    result["cells_rc"] = {name: next(iter(by_seed.values()))["cells_rc"] for name, by_seed in design.items()}
    result["baseline"] = dict(folder=str(baseline), n=int(base["max_dT_C"].size))
    result["descriptions"], result["note"] = dict(descriptions), note
    out.mkdir(parents=True, exist_ok=True)
    (out / "conditioning_effect.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for name in ("per_case", "layout_summary", "paired", "first_borehole"):
        _write_csv(out / f"{name}.csv", result[name])
    arrays: dict[str, Any] = {
        f"{name}|{s}|{q}": v for name, f in cases.items() for s, qois in f.items() for q, v in qois.items()
    }
    arrays.update({f"unconditional||{q}": v for q, v in base.items()})
    np.savez_compressed(out / "run_values.npz", **arrays)
    _pdf(out / "conditioning_effect.pdf", result, cases, base, log10k)
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(p for p in out.iterdir() if p.suffix in (".json", ".csv", ".npz", ".pdf")):
            z.write(path, Path(out.name) / path.name)
    return archive


def _pdf(path: Path, result: dict, cases: Mapping, base: Mapping[str, Array], log10k: Mapping) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    seeds, layouts = result["truth_seeds"], result["layouts"]
    colours = dict(zip(layouts, ("tab:blue", "tab:orange", "tab:green", "tab:purple"), strict=False))
    plt.rcParams.update({"font.size": 8})
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.95, "Effect of borehole conditioning over several hidden fields", fontsize=13)
        n = [r["n"] for r in result["per_case"]]
        lines = [
            f"{len(seeds)} hidden fields (seeds {seeds}), {min(n)} runs per case; "
            f"unconditional baseline with {result['baseline']['n']} runs.",
            *(f"{name}: {result['descriptions'][name]}, cells {result['cells_rc'][name]}" for name in layouts),
            "Intervals are 95 % intervals over the hidden fields.",
        ]
        for k, line in enumerate(lines):
            fig.text(0.06, 0.92 - 0.018 * k, line, fontsize=7.5)
        if result["note"]:
            fig.text(0.06, 0.92 - 0.018 * len(lines), result["note"], fontsize=9, color="red")

        def table(box, title, header, text, widths):
            ax = fig.add_axes(box)
            ax.axis("off")
            ax.set_title(title, loc="left", fontsize=9)
            tab = ax.table(cellText=text, colLabels=header, colWidths=widths, loc="upper center")
            tab.auto_set_font_size(False)
            tab.set_fontsize(6.5)
            tab.scale(1, 1.8)

        def ci(row, key):
            return f"{row[f'{key}_mean']:.3g}\n[{row[f'{key}_lo']:.3g}, {row[f'{key}_hi']:.3g}]"

        table(
            (0.05, 0.53, 0.9, 0.29),
            "Against the unconditional ensemble",
            [
                "layout",
                "QoI",
                "SD ratio",
                "variance\nexplained",
                "shift of median",
                "shift range",
                "down",
                "mean check z",
            ],
            [
                [
                    r["layout"],
                    QOIS[r["qoi"]],
                    ci(r, "sd_ratio"),
                    f"{r['explained_share']:.2f}\n[{r['explained_lo']:.2f}, {r['explained_hi']:.2f}]",
                    ci(r, "shift"),
                    f"{r['shift_min']:.3g} to {r['shift_max']:.3g}",
                    f"{r['fields_shifted_down']}/{len(seeds)}",
                    f"{r['mean_check_z']:.1f}",
                ]
                for r in result["layout_summary"]
            ],
            [0.09, 0.27, 0.12, 0.11, 0.15, 0.15, 0.06, 0.1],
        )
        table(
            (0.05, 0.27, 0.9, 0.22),
            "Effect of moving the borehole (paired over hidden fields)",
            ["comparison", "QoI", "statistic", "mean difference", "95 % interval"],
            [
                [r["comparison"], QOIS[r["qoi"]], r["statistic"], f"{r['mean']:.3g}", f"{r['lo']:.3g} to {r['hi']:.3g}"]
                for r in result["paired"]
            ],
            [0.13, 0.32, 0.2, 0.15, 0.2],
        )
        for k, line in enumerate(
            (
                "SD ratio below 1: conditioning reduces the spread. Variance explained: average share of the output "
                "variance removed by the boreholes.",
                "Mean check: the average of the conditional means must return the unconditional mean. "
                "|z| above 2 to 3 points to an inconsistency",
                "or to too few hidden fields. 'down': hidden fields whose median lies below the unconditional median.",
            )
        ):
            fig.text(0.06, 0.22 - 0.017 * k, line, fontsize=7.5)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(len(QOIS), 2, figsize=(8.27, 10.5), width_ratios=(2, 1))
        for row, (qoi, label) in zip(axes, QOIS.items(), strict=True):
            q05, q50, q95 = np.quantile(base[qoi], [0.05, 0.5, 0.95])
            row[0].axhspan(q05, q95, color="0.9", label="unconditional 5-95 %")
            row[0].axhline(q50, color="0.4", lw=1, label="unconditional median")
            for j, layout in enumerate(layouts):
                x = np.arange(len(seeds)) + 0.25 * (j - (len(layouts) - 1) / 2)
                q = np.array([np.quantile(cases[layout][s][qoi], [0.05, 0.5, 0.95]) for s in seeds])
                row[0].errorbar(
                    x, q[:, 1], yerr=np.array([q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]]), fmt="o", ms=4, lw=1.2,
                    color=colours[layout], label=f"{layout}: median, 5-95 %",
                )  # fmt: skip
                row[1].plot([log10k[layout][s] for s in seeds], q[:, 1], "o", ms=4, color=colours[layout], label=layout)
            row[0].set_xticks(np.arange(len(seeds)), [str(s) for s in seeds])
            row[0].set(xlabel="hidden field (seed)", ylabel=label)
            row[1].axhline(q50, color="0.4", lw=1)
            row[1].set(xlabel="log10 k at the first borehole", ylabel="conditional median")
        axes[0, 0].legend(fontsize=6.5, frameon=False)
        axes[0, 1].legend(fontsize=6.5, frameon=False)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
