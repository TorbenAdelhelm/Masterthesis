"""E2 variants: output spread against correlation length and borehole count (thesis 11.2).

Input: several ensemble folders written by ``examples/qrf_5080/workflow.py
--stage ensemble`` that differ only in ``--scales`` or ``--boreholes`` (the
two-pump site, input law and LGCNN of E4). No LGCNN run happens here.

For each folder, from the first ``--max-runs`` realizations:

* input spread: mean SD of log10 k inside the borehole region;
* output spread: mean and 95th percentile of the per-pixel SD of T in the E4
  window, and the mean SD inside the plume (ensemble-mean warming > 0.1 °C);
* risk: area with ``P(dT > threshold) >= 0.5`` and the uncertain area with
  ``0.05 < P < 0.95`` in m²;
* plume length (connected region, ``--threshold``): 5 %, 50 % and 95 % quantiles.

The 25 m correlation length is left out on purpose: the E3 pair check showed
that LGCNN 5080 errors there are 2-5 times the ensemble spread, so its output
spread would describe the surrogate's failure, not the input uncertainty.

Example (after the ensembles listed in docs/thesis_map.md):

    python -m subsurface_uq.thesis.e2_variants --out run_output/thesis/e2_variants \\
        --ensemble cl250_b4=run_output/qrf_5080 --ensemble cl150_b4=run_output/e2_variants/cl150_b4 \\
        --ensemble cl250_b0=run_output/e2_variants/cl250_b0 ...
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..statistics.pixel_qrf import PixelGrid
from ..statistics.plume import plume_length_connected
from .e4_pixel_qrf import BACKGROUND_C, FLOW_DIRECTION, OUTPUT_ORIGIN, PUMP, WINDOW

Array = np.ndarray
BOREHOLE_REGION = (188, 388, 172, 372)


def _load(folder: Path, grid: PixelGrid, max_runs: int, region_rc) -> tuple[Array, Array, dict]:
    files = sorted(f for f in (folder / "ensemble").glob("[0-9]*.npz") if not f.name.endswith(".tmp.npz"))
    files = files[:max_runs]
    if len(files) < 2:
        raise SystemExit(f"{folder}: fewer than two realizations in ensemble/")
    region = []
    windows = []
    r0, r1, c0, c1 = region_rc
    for f in files:
        with np.load(f) as d:
            region.append(np.asarray(d["log10k"], dtype=np.float32)[r0:r1, c0:c1])
            windows.append(grid.output_window(np.asarray(d["T"], dtype=np.float64)))
    meta_path = folder / "ensemble" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return np.stack(region), np.stack(windows), meta


def summarize_variant(
    label: str,
    region_log10k: Array,
    windows: Array,
    meta: dict,
    *,
    grid: PixelGrid,
    background: float,
    threshold: float,
) -> dict:
    """Spread and risk summaries of one ensemble (see module docstring)."""
    sd_t = windows.std(axis=0, ddof=1)
    plume = windows.mean(axis=0) - background > 0.1
    p = np.mean(windows - background > threshold, axis=0)
    cell_area = grid.cell_size_m**2
    pump = (grid.pump[0] - grid.window[0], grid.pump[1] - grid.window[2])
    lengths = np.array(
        [
            plume_length_connected(
                w,
                pump,
                background=background,
                threshold=threshold,
                cell_size_m=grid.cell_size_m,
                flow_direction=grid.flow_direction,
            )
            for w in windows
        ]
    )
    boreholes = meta.get("boreholes") or {}
    return dict(
        variant=label,
        n_runs=int(len(windows)),
        scales_m=meta.get("scales_m"),
        boreholes=len(boreholes.get("cells_rc", [])) if meta else None,
        input_sd_log10k_region=float(region_log10k.std(axis=0, ddof=1).mean()),
        output_sd_mean_C=float(sd_t.mean()),
        output_sd_p95_C=float(np.quantile(sd_t, 0.95)),
        output_sd_plume_C=float(sd_t[plume].mean()) if plume.any() else 0.0,
        area_p50_m2=float((p >= 0.5).sum() * cell_area),
        area_uncertain_m2=float(((p > 0.05) & (p < 0.95)).sum() * cell_area),
        plume_length_q05_m=float(np.quantile(lengths, 0.05)),
        plume_length_q50_m=float(np.quantile(lengths, 0.5)),
        plume_length_q95_m=float(np.quantile(lengths, 0.95)),
    )


def _figure(rows: list[dict], sd_maps: dict[str, Array], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["variant"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    x = np.arange(len(rows))
    axes[0].bar(x, [r["output_sd_plume_C"] for r in rows], color="tab:red")
    axes[0].set(ylabel="mean SD of T in plume [°C]", title="Output spread")
    axes[1].bar(x, [r["area_uncertain_m2"] / 1e4 for r in rows], color="tab:purple")
    axes[1].set(ylabel="area with 0.05 < P < 0.95 [ha]", title="Uncertain area")
    q05, q50, q95 = (np.array([r[f"plume_length_q{q}_m"] for r in rows]) for q in ("05", "50", "95"))
    axes[2].errorbar(x, q50, yerr=[q50 - q05, q95 - q50], fmt="o", capsize=4)
    axes[2].set(ylabel="plume length [m]", title="Plume length, 5-50-95 %")
    for ax in axes:
        ax.set_xticks(x, labels, rotation=30, ha="right")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "variants_summary.png", dpi=170)
    plt.close(fig)

    vmax = max(float(m.max()) for m in sd_maps.values())
    fig, axes = plt.subplots(1, len(sd_maps), figsize=(2.6 * len(sd_maps), 3.6), squeeze=False)
    for ax, (label, sd) in zip(axes[0], sd_maps.items(), strict=True):
        im = ax.imshow(sd, vmin=0, vmax=vmax, cmap="viridis")
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="SD of T [°C]")
    fig.savefig(out / "variants_sd_maps.png", dpi=170)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--ensemble",
        action="append",
        required=True,
        metavar="LABEL=FOLDER",
        help="One ensemble folder per variant; repeat the option",
    )
    p.add_argument("--out", type=Path, default=Path("run_output/thesis/e2_variants"))
    p.add_argument("--max-runs", type=int, default=300, help="Realizations read per ensemble")
    p.add_argument("--threshold", type=float, default=1.0, help="Warming threshold in °C")
    p.add_argument("--background", type=float, default=BACKGROUND_C)
    p.add_argument("--window", type=int, nargs=4, default=list(WINDOW), metavar=("R0", "R1", "C0", "C1"))
    p.add_argument("--pump", type=int, nargs=2, default=list(PUMP))
    p.add_argument("--output-origin", type=int, nargs=2, default=list(OUTPUT_ORIGIN))
    p.add_argument("--cell-size-m", type=float, default=5.0)
    p.add_argument(
        "--borehole-region",
        type=int,
        nargs=4,
        default=list(BOREHOLE_REGION),
        metavar=("R0", "R1", "C0", "C1"),
        help="Input cells for the input-spread summary (the workflow's default borehole region)",
    )
    args = p.parse_args(argv)
    variants = []
    for item in args.ensemble:
        label, sep, folder = item.partition("=")
        if not sep or not label or not folder:
            p.error(f"--ensemble expects LABEL=FOLDER, got {item!r}")
        variants.append((label, Path(folder)))
    if len({label for label, _ in variants}) != len(variants):
        p.error("variant labels must be unique")
    grid = PixelGrid(
        window=tuple(args.window),
        pump=tuple(args.pump),
        output_origin=tuple(args.output_origin),
        cell_size_m=args.cell_size_m,
        flow_direction=FLOW_DIRECTION,
    )
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows, sd_maps = [], {}
    for label, folder in variants:
        region, windows, meta = _load(folder, grid, args.max_runs, args.borehole_region)
        rows.append(
            summarize_variant(
                label, region, windows, meta, grid=grid, background=args.background, threshold=args.threshold
            )
        )
        sd_maps[label] = windows.std(axis=0, ddof=1)
        print(
            f"{label}: n={rows[-1]['n_runs']}, SD in plume {rows[-1]['output_sd_plume_C']:.3f} °C, "
            f"uncertain area {rows[-1]['area_uncertain_m2'] / 1e4:.2f} ha",
            flush=True,
        )
    with (out / "variants.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "variants.json").write_text(
        json.dumps(dict(threshold_C=args.threshold, max_runs=args.max_runs, variants=rows), indent=1),
        encoding="utf-8",
    )
    _figure(rows, sd_maps, out)
    print(f"E2 variants written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
