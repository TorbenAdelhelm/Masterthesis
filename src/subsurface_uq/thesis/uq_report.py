"""PDF report: the conditioned GRF input and every QoI of one LGCNN ensemble.

Input: an ensemble folder of ``examples/qrf_5080/workflow.py --stage ensemble``
(``ensemble/NNNN.npz`` with ``log10k`` and ``T``, plus ``meta.json`` and, when
conditioned, ``boreholes.json``). Fields are streamed, so 1 000+ realizations
fit in memory. No LGCNN run happens here.

Pages
  1. Setup and Monte Carlo accuracy (standard errors at the chosen n).
  2. GRF input: example fields, ensemble mean and SD of log10 k, boreholes.
  3. GRF validation (thesis 11.1): boreholes, histogram against the truncated
     normal target, variogram against the squared-exponential model.
  4. Temperature fields: examples, mean, SD and the 5/50/95 % quantile maps.
  5. Exceedance maps P(dT > 0.1 °C) and P(dT > 1 °C) with their MC error.
  6. Monitoring points: distributions and fan charts (receptors, run budget).
  7. Scalar QoIs: plume length, mean warming in the ROI, maximum warming and
     area above 1 °C, with convergence of their quantiles against n.
  8. Summary table of all QoIs (mean, SD, quantiles, MC standard error).

Example (compute machine, after the ensemble stage with --n 1200):

    python -m subsurface_uq.thesis.uq_report --ensemble run_output/qrf_5080 \\
        --out run_output/thesis/uq_report

Writes ``<out>/uq_report.pdf``, ``<out>/qoi_summary.csv``/``.json`` and
``<out>.zip``.
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np

from ..sampling.ensemble_validation import validate_latent_ensemble
from ..statistics.plume import plume_length_connected

Array = np.ndarray

OUTPUT_ORIGIN = (166, 166)
PUMPS = ((278, 272), (298, 272))
# Output-grid cells of configs/rq1.thesis.yaml: 50, 150, 300 m downstream of the
# second pump and 50 m to the side of the 150 m point.
RECEPTORS = ((142, 106), (162, 106), (192, 106), (162, 116))
ROI = (104, 184, 74, 138)  # output grid, the E4 window
BACKGROUND_C = 10.6
CELL_M = 5.0
# 5080 input law of examples/pflotran_5080/domain_study.py (used when meta.json lacks it).
MU, SD, BOUNDS = -9.634508325645072, 0.5197386150718087, (1.0193679918450561e-11, 5.09683995922528e-9)


def latent_from_log10k(log10k: Array, mu: float, sd: float, bounds: tuple[float, float]) -> Array:
    """Inverse of the truncated-normal transform of the workflow (log10 k -> N(0,1) latent)."""
    from scipy.special import ndtr, ndtri

    lo, hi = ndtr((np.log10(np.asarray(bounds)) - mu) / sd)
    u = ndtr((np.asarray(log10k, dtype=np.float64) - mu) / sd)
    return ndtri(np.clip((u - lo) / (hi - lo), 1e-12, 1 - 1e-12))


class _Moments:
    """Streaming mean and variance (Welford) of equally shaped arrays."""

    def __init__(self) -> None:
        self.n = 0
        self.mean: Array | None = None
        self.m2: Array | None = None

    def add(self, x: Array) -> None:
        x = np.asarray(x, dtype=np.float64)
        if self.mean is None or self.m2 is None:
            self.mean, self.m2 = np.zeros_like(x), np.zeros_like(x)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    @property
    def sd(self) -> Array:
        assert self.m2 is not None
        return np.sqrt(self.m2 / max(self.n - 1, 1))


def collect(folder: Path, args) -> dict:
    files = sorted(f for f in (folder / "ensemble").glob("[0-9]*.npz") if not f.name.endswith(".tmp.npz"))
    if args.max_runs:
        files = files[: args.max_runs]
    if len(files) < 10:
        raise SystemExit(f"{folder}/ensemble holds {len(files)} realizations; at least 10 are needed")
    meta_path = folder / "ensemble" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    pumps = [tuple(p) for p in meta.get("conditions", {}).get("pump_cells_rc", PUMPS)]
    design = meta.get("boreholes")
    orow, ocol = args.output_origin
    pump_out = (pumps[-1][0] - orow, pumps[-1][1] - ocol)
    r0, r1, c0, c1 = args.roi
    logk_m, t_m = _Moments(), _Moments()
    examples_k, examples_t, validation_k, windows, receptors = [], [], [], [], []
    scalars: dict[str, list[float]] = {k: [] for k in ("plume_length_m", "roi_mean_dT_C", "max_dT_C", "area_dT1_m2")}
    exceed = {thr: None for thr in args.thresholds}
    for i, f in enumerate(files):
        with np.load(f) as d:
            lk = np.asarray(d["log10k"], dtype=np.float32)
            t = np.asarray(d["T"], dtype=np.float32)
        logk_m.add(lk)
        t_m.add(t)
        if i < 6:
            examples_k.append(lk)
            examples_t.append(t)
        if i < args.validation_fields:
            validation_k.append(lk)
        dt = t - args.background
        for thr in args.thresholds:
            hit = (dt > thr).astype(np.float64)
            exceed[thr] = hit if exceed[thr] is None else exceed[thr] + hit
        windows.append(t[r0:r1, c0:c1])
        receptors.append([float(t[r, c]) for r, c in args.receptors])
        scalars["plume_length_m"].append(
            plume_length_connected(
                t, pump_out, background=args.background, threshold=1.0, cell_size_m=CELL_M, flow_direction=(1.0, 0.0)
            )
        )
        scalars["roi_mean_dT_C"].append(float(dt[r0:r1, c0:c1].mean()))
        scalars["max_dT_C"].append(float(dt.max()))
        scalars["area_dT1_m2"].append(float((dt > 1.0).sum() * CELL_M**2))
    n = len(files)
    cap_m = (examples_t[0].shape[0] - 1 - pump_out[0]) * CELL_M
    lengths = np.asarray(scalars["plume_length_m"])
    return dict(
        n=n,
        plume_cap_m=float(cap_m),
        plume_at_cap=float(np.mean(lengths >= cap_m - CELL_M)),
        files=[f.name for f in files],
        meta=meta,
        pumps=pumps,
        design=design,
        logk_mean=logk_m.mean,
        logk_sd=logk_m.sd,
        t_mean=t_m.mean,
        t_sd=t_m.sd,
        examples_k=examples_k,
        examples_t=examples_t,
        validation_k=np.stack(validation_k),
        windows=np.stack(windows),
        receptors=np.asarray(receptors),
        scalars={k: np.asarray(v) for k, v in scalars.items()},
        exceed={thr: np.asarray(v) / n for thr, v in exceed.items()},
    )


def qoi_rows(data: dict, args) -> list[dict]:
    series = {f"T at receptor {i + 1} {tuple(rc)} [°C]": data["receptors"][:, i] for i, rc in enumerate(args.receptors)}
    series.update(
        {
            "plume length, 1 °C [m]": data["scalars"]["plume_length_m"],
            "mean warming in ROI [°C]": data["scalars"]["roi_mean_dT_C"],
            "maximum warming [°C]": data["scalars"]["max_dT_C"],
            "area with warming > 1 °C [m²]": data["scalars"]["area_dT1_m2"],
        }
    )
    rows = []
    for name, v in series.items():
        rows.append(
            dict(
                qoi=name,
                n=int(v.size),
                mean=float(v.mean()),
                sd=float(v.std(ddof=1)),
                mc_se_mean=float(v.std(ddof=1) / np.sqrt(v.size)),
                q05=float(np.quantile(v, 0.05)),
                q50=float(np.quantile(v, 0.5)),
                q95=float(np.quantile(v, 0.95)),
            )
        )
    return rows


def build_pdf(data: dict, validation: dict, rows: list[dict], args, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from scipy import stats

    from ..visualization.fan_chart import _draw_fan, fan_quantiles

    plt.rcParams.update({"font.size": 8})
    n = data["n"]
    meta = data["meta"]
    orow, ocol = args.output_origin
    cells = np.asarray(data["design"]["cells_rc"]) if data["design"] else np.zeros((0, 2))
    pumps = np.asarray(data["pumps"])
    mu, sd = meta.get("mu", MU), meta.get("sd", SD)
    bounds = tuple(meta.get("bounds", BOUNDS))
    r0, r1, c0, c1 = args.roi
    A4 = (8.27, 11.69)

    def marks(ax, offset, shape):
        for pts, style in (
            (pumps, dict(marker="^", color="w", ms=4, mec="k", mew=0.5)),
            (cells, dict(marker="+", color="r", ms=7, mew=1.2)),
        ):
            if len(pts):
                rr, cc = pts[:, 0] - offset[0], pts[:, 1] - offset[1]
                inside = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
                ax.plot(cc[inside], rr[inside], ls="", **style)
        ax.set_xlim(-0.5, shape[1] - 0.5)
        ax.set_ylim(shape[0] - 0.5, -0.5)

    def image(ax, img, title, cmap, label, vmin=None, vmax=None, offset=(0, 0)):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        marks(ax, offset, img.shape)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
        plt.colorbar(im, ax=ax, shrink=0.7, label=label)

    out_off = (orow, ocol)
    roi_off = (orow + r0, ocol + c0)

    with PdfPages(path) as pdf:
        # 1 setup
        fig = plt.figure(figsize=A4)
        fig.text(0.08, 0.94, "UQ report: conditioned GRF input and QoIs of the LGCNN 5080 ensemble", fontsize=13)
        p_se = 0.5 / np.sqrt(n)
        lines = [
            f"Ensemble: {n} realizations from {args.ensemble}",
            f"Input law: log10 k truncated normal (mu {mu:.3f}, SD {sd:.3f}, "
            f"bounds {bounds[0]:.2e}-{bounds[1]:.2e} m²)",
            f"  over a Gaussian field, squared-exponential correlation, lengths {meta.get('scales_m', '?')} m",
            f"Conditioning: {len(cells)} synthetic boreholes (kriging of the residual)"
            if len(cells)
            else "Conditioning: none (unconditioned ensemble)",
            f"Surrogate: frozen LGCNN 5080, pumps at input cells {[tuple(int(v) for v in p) for p in pumps]}",
            f"Plume length: connected region above 1 °C from the downstream pump; it cannot exceed "
            f"{data['plume_cap_m']:.0f} m (output edge),",
            f"  reached by {100 * data['plume_at_cap']:.0f} % of the runs",
            f"Background temperature {args.background} °C; exceedance thresholds {args.thresholds} °C",
            "",
            "Monte Carlo accuracy at this n:",
            f"  exceedance probability: standard error at most 0.5/sqrt(n) = {p_se:.3f}",
            "  QoI means: standard error SD/sqrt(n), listed in the summary table (page 8)",
            "  quantiles: see the budget fan charts (pages 6-7); bands that no longer move mean n suffices",
            "",
            "Markers: white triangles = pumps, red crosses = boreholes.",
            "Grid: input 576 x 544 cells of 5 m; output (temperature) crop starts at input cell "
            f"{tuple(args.output_origin)}.",
        ]
        for k, line in enumerate(lines):
            fig.text(0.08, 0.88 - 0.025 * k, line, fontsize=9)
        if args.note:
            fig.text(0.08, 0.30, args.note, fontsize=11, color="red")
        pdf.savefig(fig)
        plt.close(fig)

        # 2 GRF input
        fig, axes = plt.subplots(3, 3, figsize=A4)
        lo_k, hi_k = np.log10(bounds)
        for ax, lk, k in zip(axes.ravel()[:6], data["examples_k"], range(6), strict=False):
            image(ax, lk, f"realization {k}", "viridis", "log10 k [m²]", lo_k, hi_k)
        image(axes[2, 0], data["logk_mean"], f"mean log10 k (n={n})", "viridis", "log10 k [m²]", lo_k, hi_k)
        image(axes[2, 1], data["logk_sd"], "SD of log10 k", "magma", "log10 k [m²]", 0, None)
        axes[2, 2].axis("off")
        if len(cells):
            axes[2, 2].text(0, 0.9, "Boreholes (row, col, log10 k):", fontsize=8)
            for j, (rc, v) in enumerate(zip(data["design"]["cells_rc"], data["design"]["log10k"], strict=True)):
                axes[2, 2].text(0, 0.8 - 0.08 * j, f"{tuple(rc)}  {v:.3f}", fontsize=8)
        fig.suptitle("GRF input ensemble", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 3 validation
        fig, axes = plt.subplots(2, 2, figsize=(A4[0], A4[1] * 0.6))
        sample = data["validation_k"][:, ::4, ::4].ravel()
        axes[0, 0].hist(sample, bins=60, range=(lo_k, hi_k), density=True, alpha=0.7, label="ensemble")
        grid = np.linspace(lo_k, hi_k, 300)
        a, b = (lo_k - mu) / sd, (hi_k - mu) / sd
        axes[0, 0].plot(grid, stats.truncnorm.pdf(grid, a, b, loc=mu, scale=sd), "k", label="target")
        axes[0, 0].set(xlabel="log10 k [m²]", ylabel="density", title="Histogram, all cells")
        axes[0, 0].legend(frameon=False)
        vario = validation["variogram"]
        for name, colour in (("rows", "tab:blue"), ("cols", "tab:orange")):
            axes[0, 1].plot(vario["lag_m"], vario[name]["empirical"], color=colour, label=f"ensemble, {name}")
            axes[0, 1].plot(vario["lag_m"], vario[name]["model"], color=colour, ls="--", label=f"model, {name}")
        axes[0, 1].set(xlabel="lag [m]", ylabel="semivariance (latent)", title="Variogram, far from boreholes")
        axes[0, 1].legend(frameon=False, fontsize=7)
        h = validation["histogram"]
        axes[1, 0].plot(h["target_quantiles"], h["quantiles"], "o-")
        lim = [min(h["target_quantiles"]), max(h["target_quantiles"])]
        axes[1, 0].plot(lim, lim, "k--", lw=1)
        axes[1, 0].set(xlabel="N(0,1) quantile", ylabel="ensemble quantile (latent)", title="Q-Q, far from boreholes")
        axes[1, 1].axis("off")
        bh = validation.get("boreholes")
        text = [
            f"Fields checked: {validation['n_fields']}",
            f"Latent mean {h['mean']:.3f} (target 0), SD {h['sd']:.3f} (target 1)",
            f"KS distance to N(0,1): {h['ks_distance']:.3f} (descriptive)",
            f"Variogram max |deviation|: {vario['max_abs_deviation']:.3f} (sill 1)",
        ]
        if bh:
            text.append(f"Boreholes: max |latent residual| {bh['max_abs_latent_residual']:.1e} -> {bh['status']}")
        for j, line in enumerate(text):
            axes[1, 1].text(0, 0.9 - 0.12 * j, line, fontsize=8)
        fig.suptitle("GRF validation (thesis 11.1)", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 4 temperature fields
        windows = data["windows"]
        q = np.quantile(windows, [0.05, 0.5, 0.95], axis=0)
        tmax = float(np.quantile(windows, 0.99))
        fig, axes = plt.subplots(3, 3, figsize=A4)
        for ax, t, k in zip(axes[0], data["examples_t"], range(3), strict=False):
            image(ax, t[r0:r1, c0:c1], f"T, realization {k}", "inferno", "°C", args.background, tmax, roi_off)
        image(axes[1, 0], data["t_mean"][r0:r1, c0:c1], "mean T", "inferno", "°C", args.background, tmax, roi_off)
        image(axes[1, 1], data["t_sd"][r0:r1, c0:c1], "SD of T", "magma", "°C", 0, None, roi_off)
        image(axes[1, 2], data["t_mean"], "mean T, whole output", "inferno", "°C", args.background, tmax, out_off)
        for ax, qq, name in zip(axes[2], q, ("5 %", "50 %", "95 %"), strict=True):
            image(ax, qq, f"{name} quantile of T", "inferno", "°C", args.background, tmax, roi_off)
        fig.suptitle(f"Temperature: ROI window rows {r0}-{r1}, cols {c0}-{c1} (output grid)", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 5 exceedance
        thresholds = list(args.thresholds)
        fig, axes = plt.subplots(len(thresholds), 2, figsize=(A4[0], 3.6 * len(thresholds)), squeeze=False)
        for row, thr in zip(axes, thresholds, strict=True):
            p = data["exceed"][thr]
            image(row[0], p[r0:r1, c0:c1], f"P(dT > {thr:g} °C), ROI", "viridis", "probability", 0, 1, roi_off)
            se = np.sqrt(p * (1 - p) / n)
            image(
                row[1],
                se[r0:r1, c0:c1],
                f"MC standard error of P (max {se.max():.3f})",
                "magma",
                "probability",
                offset=roi_off,
            )
        fig.suptitle("Exceedance maps", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 6 receptors
        rec = data["receptors"]
        labels = [f"R{i + 1} {tuple(rc)}" for i, rc in enumerate(args.receptors)]
        fig, axes = plt.subplots(3, 2, figsize=A4)
        for ax, i in zip(axes.ravel()[:4], range(rec.shape[1]), strict=False):
            ax.hist(rec[:, i], bins=40, color="tab:red", alpha=0.75)
            ax.axvline(args.background + 1.0, color="k", ls="--", lw=1)
            ax.set(title=f"T at {labels[i]}", xlabel="°C", ylabel="count")
        quant = fan_quantiles(rec)
        _draw_fan(axes[2, 0], np.arange(rec.shape[1], dtype=float), quant, (0.9, 0.5), "tab:red")
        axes[2, 0].set_xticks(np.arange(rec.shape[1]), labels, rotation=20)
        axes[2, 0].set(ylabel="T [°C]", title="Receptor fan chart (50 % and 90 % bands)")
        axes[2, 0].legend(fontsize=7, frameon=False)
        budgets = np.unique(np.geomspace(10, n, 12).astype(int))
        per_budget = [fan_quantiles(rec[:b, 1]) for b in budgets]
        bq = {key: np.array([pq[key][0] for pq in per_budget]) for key in per_budget[0]}
        _draw_fan(axes[2, 1], budgets.astype(float), bq, (0.9, 0.5), "tab:blue")
        axes[2, 1].set(xscale="log", xlabel="runs n", ylabel="T [°C]", title=f"Bands at {labels[1]} against n")
        fig.suptitle("Monitoring points", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 7 scalar QoIs
        names = {
            "plume_length_m": "plume length, 1 °C [m]",
            "roi_mean_dT_C": "mean warming in ROI [°C]",
            "max_dT_C": "maximum warming [°C]",
            "area_dT1_m2": "area with warming > 1 °C [m²]",
        }
        fig, axes = plt.subplots(4, 2, figsize=A4)
        for row, (key, label) in zip(axes, names.items(), strict=True):
            v = data["scalars"][key]
            row[0].hist(v, bins=40, color="tab:green", alpha=0.75)
            row[0].set(xlabel=label, ylabel="count")
            per_budget = [fan_quantiles(v[:b]) for b in budgets]
            bq = {k: np.array([pq[k][0] for pq in per_budget]) for k in per_budget[0]}
            _draw_fan(row[1], budgets.astype(float), bq, (0.9, 0.5), "tab:green")
            row[1].set(xscale="log", xlabel="runs n", ylabel=label)
        fig.suptitle("Scalar QoIs and convergence of their quantiles", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 8 table
        fig = plt.figure(figsize=A4)
        ax = fig.add_axes((0.03, 0.3, 0.94, 0.6))
        ax.axis("off")
        cols = ["qoi", "mean", "sd", "mc_se_mean", "q05", "q50", "q95"]
        cell_text = [[r["qoi"]] + [f"{r[c]:.4g}" for c in cols[1:]] for r in rows]
        table = ax.table(
            cellText=cell_text,
            colLabels=["QoI", "mean", "SD", "MC SE of mean", "5 %", "50 %", "95 %"],
            colWidths=[0.34, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11],
            loc="upper center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.6)
        fig.text(0.05, 0.94, f"Summary of all QoIs (n = {n})", fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ensemble", type=Path, required=True, help="Output folder of examples/qrf_5080/workflow.py")
    p.add_argument("--out", type=Path, default=Path("run_output/thesis/uq_report"))
    p.add_argument("--max-runs", type=int, default=0, help="Use only the first N realizations (0 = all)")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 1.0], help="Exceedance thresholds in °C")
    p.add_argument("--background", type=float, default=BACKGROUND_C)
    p.add_argument("--receptors", type=int, nargs=2, action="append", metavar=("ROW", "COL"), default=None)
    p.add_argument("--roi", type=int, nargs=4, default=list(ROI), metavar=("R0", "R1", "C0", "C1"))
    p.add_argument("--output-origin", type=int, nargs=2, default=list(OUTPUT_ORIGIN))
    p.add_argument("--validation-fields", type=int, default=100, help="Fields used for the GRF validation")
    p.add_argument("--note", default="", help="Remark printed in red on the first page")
    args = p.parse_args(argv)
    args.receptors = [tuple(r) for r in (args.receptors or RECEPTORS)]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    data = collect(args.ensemble, args)
    meta = data["meta"]
    mu, sd, bounds = meta.get("mu", MU), meta.get("sd", SD), tuple(meta.get("bounds", BOUNDS))
    latent = latent_from_log10k(data["validation_k"], mu, sd, bounds).astype(np.float32)
    design = data["design"]
    cells = np.asarray(design["cells_rc"]) if design else np.zeros((0, 2), dtype=int)
    obs: list[float] = latent_from_log10k(np.asarray(design["log10k"]), mu, sd, bounds).tolist() if design else []
    scales = tuple(meta.get("scales_m", (250.0, 250.0)))
    validation = validate_latent_ensemble(latent, cells, obs, cell_size_m=CELL_M, scales_m=scales)
    rows = qoi_rows(data, args)

    build_pdf(data, validation, rows, args, out / "uq_report.pdf")
    with (out / "qoi_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    exceed_area = {
        f"P(dT>{thr:g})>=0.5_area_m2": float((p >= 0.5).sum() * CELL_M**2) for thr, p in data["exceed"].items()
    }
    (out / "qoi_summary.json").write_text(
        json.dumps(
            dict(
                n=data["n"], qois=rows, exceedance=exceed_area, grf_validation=validation, ensemble=str(args.ensemble)
            ),
            indent=1,
        ),
        encoding="utf-8",
    )
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("uq_report.pdf", "qoi_summary.csv", "qoi_summary.json"):
            z.write(out / name, Path(out.name) / name)
    print(f"Report: {out / 'uq_report.pdf'}  (archive {archive})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
