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
  * Noise floor of the truth: the truth itself is estimated from ``--n-truth``
    runs. ``--truth-bootstrap`` resamples them; the mean RMSE between a bootstrap
    truth and the truth is the error that no method can be shown to beat. It is
    reported per statistic and drawn as a dashed line.
  * E5, plume length: the pixel-wise forest gives marginal laws per grid point,
    which cannot yield the law of the plume length (it depends on all points
    jointly). A separate scalar QRF is therefore fitted per budget on the
    plume lengths of the n training runs, with run-level k features, and mixed
    over the same input fields. It is compared with the empirical quantiles of
    the n plume lengths against the truth runs (absolute error in m).
  * Conditional calibration (thesis 9.6, 11.4): for ``--calibration-runs``
    held-out truth runs and ``--calibration-pixels`` plume pixels each, the
    forest's predictive distribution given that run's own k is scored against
    the run's LGCNN output: coverage of the central 50 % and 90 % intervals,
    PIT histogram and CRPS. The baseline is the per-pixel empirical
    distribution of the n training runs, which ignores k; the CRPS skill score
    ``1 - CRPS_qrf / CRPS_empirical`` says how much the k features sharpen the
    prediction. Pixels of one run are correlated, so spreads are given over runs.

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

from ..statistics.calibration import quantile_forecast_scores
from ..statistics.pixel_qrf import PixelGrid, PixelQRF, empirical_quantile_maps, reference_map
from ..statistics.plume import plume_length_connected
from ..statistics.quantile_forest import QuantileRegressionForest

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


def plume_features(log10_k: Array, grid: PixelGrid) -> Array:
    """Run-level k features for the scalar plume-length QRF, ``[n, F]``.

    k at the pump, square means around it (``grid.radii``), means along the
    downstream centre line over 100, 200 and 400 m, and 4 x 4 patch means of the
    output window on the input grid.
    """
    lk = np.asarray(log10_k, dtype=np.float64)
    if lk.ndim != 3:
        raise ValueError("log10_k must be [n,H,W]")
    pr, pc = grid.pump
    h, w = lk.shape[1:]
    cols = [lk[:, pr, pc]]
    for r in grid.radii:
        cols.append(lk[:, max(pr - r, 0) : pr + r + 1, max(pc - r, 0) : pc + r + 1].mean((1, 2)))
    direction = np.asarray(grid.flow_direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    for length_m in (100.0, 200.0, 400.0):
        steps = np.arange(int(length_m / grid.cell_size_m) + 1)
        rows = np.clip(np.rint(pr + steps * direction[0]).astype(int), 0, h - 1)
        cs = np.clip(np.rint(pc + steps * direction[1]).astype(int), 0, w - 1)
        cols.append(lk[:, rows, cs].mean(1))
    r0, r1, c0, c1 = grid.window
    win = lk[:, r0:r1, c0:c1]
    for rb in np.array_split(np.arange(win.shape[1]), 4):
        for cb in np.array_split(np.arange(win.shape[2]), 4):
            cols.append(win[:, rb][:, :, cb].mean((1, 2)))
    return np.column_stack(cols)


def truth_noise(
    windows: Array, taus: Array, threshold_T: float, plume: Array, lengths: Array, *, n_boot: int, seed: int
) -> dict:
    """Bootstrap noise floor of the truth statistics (mean RMSE of bootstrap vs. full truth)."""
    if n_boot <= 0:
        return {}
    rng = np.random.default_rng(seed)
    truth_q = empirical_quantile_maps(windows, taus)
    truth_p = np.mean(windows > threshold_T, axis=0)
    truth_l = np.quantile(lengths, taus)
    acc: dict[str, list[float]] = {}
    n = len(windows)
    for _ in range(n_boot):
        ids = rng.integers(0, n, n)
        q = empirical_quantile_maps(windows[ids], taus)
        p = np.mean(windows[ids] > threshold_T, axis=0)
        ql = np.quantile(lengths[ids], taus)
        for t, tau in enumerate(taus):
            acc.setdefault(f"q{tau:g}|window", []).append(rmse(q[t], truth_q[t]))
            acc.setdefault(f"q{tau:g}|plume", []).append(rmse(q[t], truth_q[t], plume))
            acc.setdefault(f"plume_length_q{tau:g}|abs", []).append(abs(float(ql[t] - truth_l[t])))
        acc.setdefault("P|window", []).append(rmse(p, truth_p))
        acc.setdefault("P|plume", []).append(rmse(p, truth_p, plume))
    return {key: float(np.mean(values)) for key, values in acc.items()}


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
    if n_total < args.n_truth + max(args.budgets) + args.mixture_fields:
        raise SystemExit(
            f"{n_total} runs are too few for --n-truth {args.n_truth} plus budget {max(args.budgets)} "
            f"plus --mixture-fields {args.mixture_fields}; lower them or extend the ensemble"
        )
    taus = np.asarray(args.taus, dtype=float)
    threshold_T = args.background + args.threshold
    truth_ids = np.arange(n_total - args.n_truth, n_total)
    pool_ids = np.arange(n_total - args.n_truth)
    truth_q = empirical_quantile_maps(windows[truth_ids], taus)
    truth_p = np.mean(windows[truth_ids] > threshold_T, axis=0)
    plume = windows[truth_ids].mean(0) - args.background > 0.1
    external_ref = None if args.reference_field is None else grid.output_window(np.load(args.reference_field))
    # The pump position in window coordinates follows --pump, not the module default.
    pump_in_window = (grid.pump[0] - grid.window[0], grid.pump[1] - grid.window[2])
    lengths = np.asarray(
        [
            plume_length_connected(
                w,
                pump_in_window,
                background=args.background,
                threshold=args.threshold,
                cell_size_m=args.cell_size_m,
                flow_direction=grid.flow_direction,
            )
            for w in windows
        ]
    )
    features = plume_features(logk, grid)
    truth_l = np.quantile(lengths[truth_ids], taus)
    noise = truth_noise(
        windows[truth_ids], taus, threshold_T, plume, lengths[truth_ids], n_boot=args.truth_bootstrap, seed=args.seed
    )
    plume_rows: list[dict] = []
    cal_rows: list[dict] = []
    cal_pit: dict[str, dict[int, list]] = {"empirical": {}, "qrf": {}}
    levels = np.round(np.arange(1, 100) / 100.0, 2)
    cal_runs = truth_ids[: args.calibration_runs]
    plume_pixels = np.flatnonzero(plume.ravel())
    cal_rng = np.random.default_rng(args.seed + 1)
    cal_pix = (
        plume_pixels
        if len(plume_pixels) <= args.calibration_pixels
        else np.sort(cal_rng.choice(plume_pixels, args.calibration_pixels, replace=False))
    )

    rows, examples = [], {}
    rng = np.random.default_rng(args.seed)
    for n in args.budgets:
        for rep in range(args.repetitions):
            perm = rng.permutation(pool_ids)
            train, rest = perm[:n], perm[n:]
            mix = rest[: args.mixture_fields]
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
            scalar = QuantileRegressionForest(
                n_estimators=args.n_estimators, random_state=args.seed + rep, n_jobs=args.threads
            ).fit(features[train], lengths[train])
            qrf_l = scalar.predict_pooled_quantiles(features[mix], np.zeros(len(mix), dtype=int), taus)[0]
            emp_l = np.quantile(lengths[train], taus)
            for method, ql in (("empirical", emp_l), ("qrf", qrf_l)):
                for t, tau in enumerate(taus):
                    plume_rows.append(
                        dict(
                            budget=n,
                            repetition=rep,
                            method=method,
                            statistic=f"plume_length_q{tau:g}",
                            estimate_m=float(ql[t]),
                            truth_m=float(truth_l[t]),
                            abs_error_m=abs(float(ql[t] - truth_l[t])),
                        )
                    )
            if rep == 0 and len(cal_runs) and len(cal_pix):
                for method, scores in conditional_calibration(
                    model, logk[cal_runs], windows[cal_runs], windows[train], cal_pix, levels
                ).items():
                    cal_pit[method][n] = scores["pit"].tolist()
                    cal_rows.append(dict(budget=n, method=method, **scores["summary"]))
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

    return dict(
        rows=rows,
        examples=examples,
        truth_q=truth_q,
        truth_p=truth_p,
        plume=plume,
        plume_length_m=lengths[truth_ids],
        plume_rows=plume_rows,
        calibration_rows=add_crps_skill(cal_rows),
        calibration_pit=cal_pit,
        calibration_design=dict(runs=len(cal_runs), pixels_per_run=len(cal_pix), levels=len(levels)),
        truth_noise=noise,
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


def conditional_calibration(model: PixelQRF, logk_runs, window_runs, train_windows, pixels, levels) -> dict[str, dict]:
    """Score QRF and per-pixel empirical predictions on held-out runs at ``pixels``."""
    forest, reference = model.forest, model.reference
    if forest is None or reference is None:
        raise RuntimeError("PixelQRF must be fitted first")
    ref = reference.ravel()[pixels]
    x = np.concatenate([model.grid.features(k, reference)[pixels] for k in logk_runs])
    observed = np.concatenate([w.ravel()[pixels] - ref for w in window_runs])
    qrf = forest.predict_quantiles(x, levels)
    flat_train = np.asarray(train_windows, dtype=float).reshape(len(train_windows), -1)[:, pixels]
    clim = (np.quantile(flat_train, levels, axis=0) - ref[None]).T
    climatology = np.tile(clim, (len(logk_runs), 1))
    out = {}
    for method, quantiles in (("qrf", qrf), ("empirical", climatology)):
        sc = quantile_forecast_scores(levels, quantiles, observed)
        per_run = {k: v.reshape(len(logk_runs), len(pixels)).mean(axis=1) for k, v in sc.items() if k != "pit"}
        out[method] = dict(
            pit=np.round(sc["pit"], 4),
            summary=dict(
                coverage_50=float(per_run["covered_0.5"].mean()),
                coverage_50_sd_over_runs=float(per_run["covered_0.5"].std(ddof=1)) if len(logk_runs) > 1 else 0.0,
                coverage_90=float(per_run["covered_0.9"].mean()),
                coverage_90_sd_over_runs=float(per_run["covered_0.9"].std(ddof=1)) if len(logk_runs) > 1 else 0.0,
                crps_C=float(per_run["crps"].mean()),
                crps_sd_over_runs_C=float(per_run["crps"].std(ddof=1)) if len(logk_runs) > 1 else 0.0,
            ),
        )
    return out


def add_crps_skill(rows: list[dict]) -> list[dict]:
    base = {r["budget"]: r["crps_C"] for r in rows if r["method"] == "empirical"}
    for r in rows:
        ref = base.get(r["budget"])
        r["crps_skill_vs_empirical"] = None if not ref else float(1.0 - r["crps_C"] / ref)
    return rows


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


def summarize_plume(rows: list[dict]) -> list[dict]:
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
                mean_abs_error_m=float(np.mean([r["abs_error_m"] for r in sel])),
                truth_m=sel[0]["truth_m"],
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
        floor = res["truth_noise"].get(f"{'P' if stat.startswith('P') else stat}|plume")
        if floor:
            ax.axhline(floor, color="grey", ls="--", lw=1, label="truth noise")
        ax.set(xscale="log", yscale="log", title=stat, xlabel="LGCNN runs n")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("RMSE in plume vs. truth")
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "rmse_vs_runs.png", dpi=170)
    plt.close(fig)

    plume_summary = summarize_plume(res["plume_rows"])
    plume_stats = sorted({s["statistic"] for s in plume_summary})
    fig, axes = plt.subplots(1, len(plume_stats), figsize=(3.2 * len(plume_stats), 3.2), sharex=True)
    for ax, stat in zip(np.atleast_1d(axes), plume_stats, strict=True):
        for method, marker in (("empirical", "o"), ("qrf", "s")):
            sel = sorted(
                (s for s in plume_summary if s["statistic"] == stat and s["method"] == method),
                key=lambda s: s["budget"],
            )
            ax.plot([s["budget"] for s in sel], [s["mean_abs_error_m"] for s in sel], marker=marker, label=method)
        floor = res["truth_noise"].get(f"{stat}|abs")
        if floor:
            ax.axhline(floor, color="grey", ls="--", lw=1, label="truth noise")
        ax.set(xscale="log", title=stat.replace("plume_length_", "L "), xlabel="LGCNN runs n")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("mean |error| vs. truth [m]")
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "plume_length_vs_runs.png", dpi=170)
    plt.close(fig)

    if res["calibration_rows"]:
        n_big = max(args.budgets)
        fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
        for ax, method in zip(axes, ("empirical", "qrf"), strict=True):
            pit = res["calibration_pit"][method].get(n_big, [])
            ax.hist(pit, bins=10, range=(0, 1), density=True, color="tab:blue", alpha=0.8)
            ax.axhline(1.0, color="k", ls="--", lw=1)
            ax.set(title=f"PIT, {method}, n={n_big}", xlabel="PIT")
        axes[0].set_ylabel("density")
        fig.tight_layout()
        fig.savefig(out / "pit_histogram.png", dpi=170)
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
    p.add_argument(
        "--truth-bootstrap", type=int, default=100, help="Bootstrap resamples of the truth runs for its noise floor"
    )
    p.add_argument("--calibration-runs", type=int, default=50, help="Held-out truth runs for coverage, PIT and CRPS")
    p.add_argument("--calibration-pixels", type=int, default=200, help="Plume pixels per held-out run")
    args = p.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    res = run(args)
    summary = summarize(res["rows"])
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res["rows"][0]))
        w.writeheader()
        w.writerows(res["rows"])
    if res["calibration_rows"]:
        with (out / "calibration_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res["calibration_rows"][0]))
            w.writeheader()
            w.writerows(res["calibration_rows"])
    with (out / "plume_length_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res["plume_rows"][0]))
        w.writeheader()
        w.writerows(res["plume_rows"])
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
                truth_noise=dict(
                    bootstrap_resamples=args.truth_bootstrap,
                    note="mean RMSE (abs. error for plume length) of a bootstrap truth vs. the truth",
                    values=res["truth_noise"],
                ),
                plume_length_summary=summarize_plume(res["plume_rows"]),
                calibration=dict(
                    design=res["calibration_design"],
                    note=(
                        "QRF given each held-out run's own k vs. per-pixel empirical law of the training runs; "
                        "means over runs of pixel averages; nominal coverage 0.5 and 0.9"
                    ),
                    rows=res["calibration_rows"],
                ),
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
