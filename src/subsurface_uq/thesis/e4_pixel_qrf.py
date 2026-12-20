"""E4/E5: pixel-wise QRF on dT versus per-pixel empirical quantiles (thesis 9.4-9.6, 11.4-11.5).

Question: does one QRF per borehole layout, pooled over grid points, give stable
marginal quantiles (especially the tails) and exceedance maps with fewer LGCNN
runs than plain per-pixel Monte Carlo statistics?

Input: an LGCNN ensemble folder written by ``examples/qrf_5080/workflow.py``
(``ensemble/NNNN.npz`` with ``log10k`` on the 576 x 544 input grid and ``T`` on
the output grid). No LGCNN or PFLOTRAN run happens here.

Design
  * The last ``--n-truth`` runs give the "truth": per-pixel empirical quantiles
    and exceedance probabilities from a large ensemble.
  * For each budget n and repetition, n runs are drawn from the remaining pool.
    Baseline: per-pixel empirical quantiles of those n runs.
    QRF: reference T_ref = pixel-wise mean (or median) of the same n runs, or a
    given reference field (e.g. LGCNN on the kriging mean); forest on dT; the
    marginal quantiles mix the forest over ``--mixture-fields`` input fields from
    the unused pool (only their k is read, no temperatures).
  * Metrics: RMSE over pixels against the truth per quantile level, for the whole
    window and the plume (truth mean warming above 0.1 °C); RMSE of the
    exceedance map for ``--threshold`` °C warming.

Example (compute machine, after ``workflow.py --stage ensemble --n 1200``):

    python -m subsurface_uq.thesis.e4_pixel_qrf --ensemble run_output/qrf_5080 \\
        --out run_output/thesis/e4_pixel_qrf --budgets 25 50 100 200 --repetitions 5

The result is ``<out>.zip`` with ``results.json``, ``metrics.csv`` and figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from ..statistics.pixel_qrf import PixelGrid, PixelQRF, empirical_quantile_maps, reference_map
from ..statistics.plume import plume_length_connected

# Defaults: synthetic 5080 RUN_4 two-pump layout of examples/qrf_5080 (input cells, 5 m).
PUMP = (278, 272)
OUTPUT_ORIGIN = (166, 166)
WINDOW = (PUMP[0] - 8, PUMP[0] + 72, PUMP[1] - 32, PUMP[1] + 32)
BACKGROUND_C = 10.6
FLOW_DIRECTION = (1.0, 0.0)  # regional flow along increasing rows

Array = np.ndarray


def load_ensemble(folder: Path, grid: PixelGrid) -> tuple[Array, Array, list[str]]:
    files = sorted(f for f in (folder / "ensemble").glob("[0-9]*.npz") if not f.name.endswith(".tmp.npz"))
    if not files:
        raise SystemExit(f"no ensemble/NNNN.npz in {folder}; run examples/qrf_5080/workflow.py --stage ensemble first")
    logk, windows = [], []
    for f in files:
        with np.load(f) as d:
            logk.append(np.asarray(d["log10k"], dtype=np.float32))
            windows.append(grid.output_window(np.asarray(d["T"], dtype=np.float64)))
    return np.stack(logk), np.stack(windows), [f.name for f in files]


def rmse(a: Array, b: Array, mask: Array | None = None) -> float:
    diff = (a - b) if mask is None else (a - b)[..., mask]
    return float(np.sqrt(np.mean(diff**2)))


def run(args) -> dict:
    grid = PixelGrid(
        window=tuple(args.window),
        pump=tuple(args.pump),
        output_origin=tuple(args.output_origin),
        cell_size_m=args.cell_size_m,
        flow_direction=FLOW_DIRECTION,
    )
    logk, windows, names = load_ensemble(args.ensemble, grid)
    n_total = len(windows)
    if n_total < args.n_truth + max(args.budgets) + args.mixture_fields // 4:
        raise SystemExit(
            f"{n_total} runs are too few for --n-truth {args.n_truth} plus budget {max(args.budgets)}; "
            "lower them or extend the ensemble"
        )
    taus = np.asarray(args.taus, dtype=float)
    threshold_T = args.background + args.threshold
    truth_ids = np.arange(n_total - args.n_truth, n_total)
    pool_ids = np.arange(n_total - args.n_truth)
    truth_q = empirical_quantile_maps(windows[truth_ids], taus)
    truth_p = np.mean(windows[truth_ids] > threshold_T, axis=0)
    plume = windows[truth_ids].mean(0) - args.background > 0.1
    external_ref = None if args.reference_field is None else grid.output_window(np.load(args.reference_field))

    rows, examples = [], {}
    rng = np.random.default_rng(args.seed)
    for n in args.budgets:
        for rep in range(args.repetitions):
            perm = rng.permutation(pool_ids)
            train, rest = perm[:n], perm[n:]
            mix = rest[: args.mixture_fields] if len(rest) >= args.mixture_fields else rest
            started = time.perf_counter()
            emp_q = empirical_quantile_maps(windows[train], taus)
            emp_p = np.mean(windows[train] > threshold_T, axis=0)
            ref = external_ref if external_ref is not None else reference_map(windows[train], args.reference)
            model = PixelQRF(
                grid,
                pixels_per_run=args.pixels_per_run,
                n_estimators=args.n_estimators,
                random_state=args.seed + rep,
                n_jobs=args.threads,
            ).fit(logk[train], windows[train], ref)
            qrf_q = model.marginal_quantile_maps(logk[mix], taus, pixel_chunk=args.pixel_chunk)
            qrf_p = model.marginal_exceedance_map(logk[mix], threshold_T, pixel_chunk=args.pixel_chunk)
            seconds = time.perf_counter() - started
            for method, q, p in (("empirical", emp_q, emp_p), ("qrf", qrf_q, qrf_p)):
                for t, tau in enumerate(taus):
                    rows.append(
                        dict(
                            budget=n,
                            repetition=rep,
                            method=method,
                            statistic=f"q{tau:g}",
                            rmse_window=rmse(q[t], truth_q[t]),
                            rmse_plume=rmse(q[t], truth_q[t], plume),
                        )
                    )
                rows.append(
                    dict(
                        budget=n,
                        repetition=rep,
                        method=method,
                        statistic=f"P(dT>{args.threshold:g})",
                        rmse_window=rmse(p, truth_p),
                        rmse_plume=rmse(p, truth_p, plume),
                    )
                )
            if rep == 0:
                examples[n] = dict(empirical_q=emp_q, qrf_q=qrf_q, empirical_p=emp_p, qrf_p=qrf_p)
                if n == max(args.budgets) and model.forest is not None:
                    examples["importance"] = dict(
                        zip(grid.feature_names, model.forest.feature_importances_.round(4).tolist(), strict=True)
                    )
            top = f"q{taus[-1]:g}"
            last = {r["method"]: r["rmse_plume"] for r in rows[-2 * (len(taus) + 1) :] if r["statistic"] == top}
            print(
                f"n={n:4d} rep={rep}  {seconds:6.1f} s  RMSE {top} in plume: "
                f"empirical {last['empirical']:.3f} °C, QRF {last['qrf']:.3f} °C",
                flush=True,
            )

    # The pump position in window coordinates follows --pump, not the module default.
    pump_in_window = (grid.pump[0] - grid.window[0], grid.pump[1] - grid.window[2])
    plume_len = [
        plume_length_connected(
            w,
            pump_in_window,
            background=args.background,
            threshold=args.threshold,
            cell_size_m=args.cell_size_m,
            flow_direction=grid.flow_direction,
        )
        for w in windows[truth_ids]
    ]
    return dict(
        rows=rows,
        examples=examples,
        truth_q=truth_q,
        truth_p=truth_p,
        plume=plume,
        plume_length_m=np.asarray(plume_len),
        taus=taus,
        n_total=n_total,
        files=names,
        reference_gap=None
        if external_ref is None
        else dict(
            rmse_window=rmse(external_ref, windows[truth_ids].mean(0)),
            rmse_plume=rmse(external_ref, windows[truth_ids].mean(0), plume),
            note="given reference field vs pixel-wise mean of the truth runs (nonlinearity gap)",
        ),
    )


def summarize(rows: list[dict]) -> list[dict]:
    keys = sorted({(r["budget"], r["method"], r["statistic"]) for r in rows})
    out = []
    for budget, method, stat in keys:
        sel = [r for r in rows if (r["budget"], r["method"], r["statistic"]) == (budget, method, stat)]
        out.append(
            dict(
                budget=budget,
                method=method,
                statistic=stat,
                repetitions=len(sel),
                rmse_window=float(np.mean([r["rmse_window"] for r in sel])),
                rmse_plume=float(np.mean([r["rmse_plume"] for r in sel])),
            )
        )
    return out


def figures(res: dict, out: Path, args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = summarize(res["rows"])
    stats = sorted({s["statistic"] for s in summary}, key=lambda s: (s.startswith("P"), s))
    fig, axes = plt.subplots(1, len(stats), figsize=(3.2 * len(stats), 3.2), sharex=True)
    for ax, stat in zip(np.atleast_1d(axes), stats, strict=True):
        for method, marker in (("empirical", "o"), ("qrf", "s")):
            sel = sorted(
                (s for s in summary if s["statistic"] == stat and s["method"] == method), key=lambda s: s["budget"]
            )
            ax.plot([s["budget"] for s in sel], [s["rmse_plume"] for s in sel], marker=marker, label=method)
        ax.set(xscale="log", yscale="log", title=stat, xlabel="LGCNN runs n")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("RMSE in plume vs. truth")
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "rmse_vs_runs.png", dpi=170)
    plt.close(fig)

    n_small = min(args.budgets)
    ex = res["examples"][n_small]
    t_hi = len(res["taus"]) - 1
    panels = [
        (res["truth_q"][t_hi], f"truth q{res['taus'][t_hi]:g}"),
        (ex["empirical_q"][t_hi], f"empirical, n={n_small}"),
        (ex["qrf_q"][t_hi], f"QRF, n={n_small}"),
        (res["truth_p"], "truth P"),
        (ex["empirical_p"], "empirical P"),
        (ex["qrf_p"], "QRF P"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9, 8))
    for k, (ax, (img, title)) in enumerate(zip(axes.ravel(), panels, strict=True)):
        vmin, vmax = (0, 1) if k >= 3 else (args.background, float(res["truth_q"][t_hi].max()))
        im = ax.imshow(img, vmin=vmin, vmax=vmax, cmap="magma" if k < 3 else "viridis")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.7, label="°C" if k < 3 else "probability")
    fig.tight_layout()
    fig.savefig(out / "maps_small_budget.png", dpi=170)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ensemble", type=Path, required=True, help="Output folder of examples/qrf_5080/workflow.py")
    p.add_argument("--out", type=Path, default=Path("run_output/thesis/e4_pixel_qrf"))
    p.add_argument("--budgets", type=int, nargs="+", default=[25, 50, 100, 200])
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--n-truth", type=int, default=600, help="Runs reserved for the truth statistics")
    p.add_argument("--mixture-fields", type=int, default=100, help="Input fields (k only) for the QRF mixture")
    p.add_argument("--taus", type=float, nargs="+", default=[0.01, 0.05, 0.5, 0.95, 0.99])
    p.add_argument("--threshold", type=float, default=1.0, help="Warming threshold for exceedance in °C")
    p.add_argument("--background", type=float, default=BACKGROUND_C)
    p.add_argument(
        "--reference", choices=["mean", "median"], default="mean", help="Pixel-wise reference of the training runs"
    )
    p.add_argument(
        "--reference-field",
        type=Path,
        default=None,
        help="Optional .npy output-grid T field used as reference instead, e.g. LGCNN on the kriging mean",
    )
    p.add_argument("--pixels-per-run", type=int, default=400)
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--pixel-chunk", type=int, default=16)
    p.add_argument("--window", type=int, nargs=4, default=list(WINDOW), metavar=("R0", "R1", "C0", "C1"))
    p.add_argument("--pump", type=int, nargs=2, default=list(PUMP))
    p.add_argument("--output-origin", type=int, nargs=2, default=list(OUTPUT_ORIGIN))
    p.add_argument("--cell-size-m", type=float, default=5.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    res = run(args)
    summary = summarize(res["rows"])
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res["rows"][0]))
        w.writeheader()
        w.writerows(res["rows"])
    lengths = res["plume_length_m"]
    (out / "results.json").write_text(
        json.dumps(
            dict(
                question="pixel-wise QRF on dT vs per-pixel empirical quantiles, as a function of LGCNN runs",
                n_runs_total=res["n_total"],
                n_truth=args.n_truth,
                settings={k: str(v) for k, v in vars(args).items()},
                summary=summary,
                reference_gap=res["reference_gap"],
                feature_importance=res["examples"].get("importance"),
                plume_length_truth_m=dict(
                    threshold_C=args.threshold,
                    mean=float(lengths.mean()),
                    q05=float(np.quantile(lengths, 0.05)),
                    q50=float(np.median(lengths)),
                    q95=float(np.quantile(lengths, 0.95)),
                ),
                environment=dict(python=platform.python_version(), numpy=np.__version__, command=sys.argv),
            ),
            indent=1,
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        out / "maps.npz",
        truth_q=res["truth_q"],
        truth_p=res["truth_p"],
        plume_mask=res["plume"],
        taus=res["taus"],
        plume_length_m=lengths,
        **{f"n{n}_{k}": v for n, d in res["examples"].items() if n != "importance" for k, v in d.items()},
    )
    figures(res, out, args)
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                z.write(path, Path(out.name) / path.relative_to(out))
    print("Archive for download:", archive, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
