"""Check the input distribution against PFLOTRAN: solve a few ensemble fields and compare with LGCNN 5080.

Run from the repository root after (at least) the ensemble stage of workflow.py:

    python examples/qrf_5080/pflotran_check.py run --out run_output/qrf_5080 --ipvs
    python examples/qrf_5080/pflotran_check.py report --out run_output/qrf_5080

``run`` solves realizations 0-4 (``--indices``) on the same 576 x 544 grid, pump
layout and pressure gradient that LGCNN saw, one after another, with the
repository's PFLOTRAN runner. Verified runs are skipped, so the command can be
repeated. ``--index I`` runs only one realization, e.g. one Slurm array task.
``report`` compares the 80 x 64 pump window at 27.5 years and writes
``pflotran_check/`` plus ``<out>_pflotran_check.zip`` for download.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pflotran_5080"))
import domain_study as study  # noqa: E402
import run as runner  # noqa: E402

ORIGIN, (PR, PC) = 166, (278, 272)
BG, THR = study.BACKGROUND, study.BACKGROUND + 1.0


def field(out, i):
    path = out / "ensemble" / f"{i:04d}.npz"
    if not path.is_file():
        raise SystemExit(f"{path} is missing. Run workflow.py --stage ensemble first.")
    d = np.load(path)
    return d, path


def solver_dir(out, i):
    return out / "pflotran" / f"{i:04d}"


def run(args, out):
    indices = [args.index] if args.index is not None else args.indices
    (out / "pflotran").mkdir(parents=True, exist_ok=True)
    for i in indices:
        d, path = field(out, i)
        k = (10.0 ** d["log10k"].astype(float))
        folder = solver_dir(out, i)
        if folder.exists():
            try:
                study.checked(folder, study.PARENT, k)
                print(f"Realization {i}: verified PFLOTRAN run exists, skipped", flush=True)
                continue
            except (ValueError, KeyError, OSError) as exc:
                failed = folder.with_name(f"{folder.name}.failed-{int(time.time())}")
                folder.rename(failed)
                print(f"Realization {i}: previous attempt not verified ({exc}); kept as {failed.name}, retrying", flush=True)
        k_path = out / "pflotran" / f"{i:04d}_permeability_m2.npy"
        np.save(k_path, k)
        argv = ["--case", "study", "--grid", *map(str, study.PARENT), "--layout", "along",
                "--spacing-m", str(study.SPACING), "--permeability", str(k_path), "--out", str(folder),
                "--launcher", args.launcher, "--ranks", str(args.ranks)]
        argv += [f"--launcher-arg={a}" for a in args.launcher_arg]
        if args.ipvs:
            argv.append("--ipvs")
        if args.exe:
            argv += ["--exe", args.exe]
        print(f"Realization {i}: launching PFLOTRAN in {folder}", flush=True)
        code = runner.main(argv)
        if code:
            raise SystemExit(f"PFLOTRAN failed for realization {i} (exit {code}); see {folder / 'solver.log'}")


def window_lgcnn(t):
    return t[PR-8-ORIGIN:PR+72-ORIGIN, PC-32-ORIGIN:PC+32-ORIGIN].astype(float)


def qois(w):
    return dict(mean_T_C=float(w.mean()), max_T_C=float(w.max()), area_dT1K_m2=float((w > THR).sum()*25.0))


def report(args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = out / "pflotran_check"
    dest.mkdir(exist_ok=True)
    rows, pairs = [], []
    for folder in sorted((out / "pflotran").glob("[0-9][0-9][0-9][0-9]")):
        i = int(folder.name)
        d, _ = field(out, i)
        k = 10.0 ** d["log10k"].astype(float)
        try:
            t_pf, elapsed = study.checked(folder, study.PARENT, k)
        except (ValueError, KeyError, OSError) as exc:
            print(f"Realization {i}: skipped, no verified run ({exc})", flush=True)
            continue
        pf, lg = study.regions(t_pf)["roi"].astype(float), window_lgcnn(d["T"])
        e = lg - pf
        anomaly = pf - BG
        plume = anomaly > 0.1
        row = dict(realization=i, rmse_C=float(np.sqrt(np.mean(e**2))), mae_C=float(np.mean(np.abs(e))),
                   bias_C=float(e.mean()), max_abs_C=float(np.abs(e).max()),
                   rmse_in_plume_C=float(np.sqrt(np.mean(e[plume]**2))) if plume.any() else float("nan"),
                   rel_l2_anomaly=float(np.linalg.norm(e)/max(np.linalg.norm(anomaly), 1e-12)),
                   solver_seconds=float(elapsed))
        for name, v in qois(lg).items():
            row[f"lgcnn_{name}"] = v
        for name, v in qois(pf).items():
            row[f"pflotran_{name}"] = v
        rows.append(row)
        pairs.append((i, d["log10k"][PR-8:PR+72, PC-32:PC+32], lg, pf))
    if not rows:
        raise SystemExit("No verified PFLOTRAN runs found. Run the 'run' stage first.")
    # Ensemble context: spread of the same QoIs across all LGCNN realizations.
    spread = {}
    files = sorted((out / "ensemble").glob("[0-9]*.npz"))
    if files:
        q = [qois(window_lgcnn(np.load(f)["T"])) for f in files if not f.name.endswith(".tmp.npz")]
        spread = {k: float(np.std([x[k] for x in q], ddof=1)) for k in q[0]} if len(q) > 1 else {}
    summary = dict(n_compared=len(rows), mean_rmse_C=float(np.mean([r["rmse_C"] for r in rows])),
                   mean_bias_C=float(np.mean([r["bias_C"] for r in rows])),
                   max_abs_C=float(np.max([r["max_abs_C"] for r in rows])),
                   mean_rel_l2_anomaly=float(np.mean([r["rel_l2_anomaly"] for r in rows])),
                   ensemble_sd_lgcnn=spread)
    for name in ("mean_T_C", "max_T_C", "area_dT1K_m2"):
        err = np.array([r[f"lgcnn_{name}"] - r[f"pflotran_{name}"] for r in rows])
        summary[f"{name}_error_mean"] = float(err.mean())
        summary[f"{name}_error_rms"] = float(np.sqrt(np.mean(err**2)))
        if spread.get(name):
            summary[f"{name}_rms_error_over_ensemble_sd"] = float(np.sqrt(np.mean(err**2)) / spread[name])
    # Input marginal against the 5080 training marginal used by the generator.
    lk = np.concatenate([p[1].ravel() for p in pairs])
    lo, hi = np.log10(study.BOUNDS)
    summary["input_window_log10k"] = dict(mean=float(lk.mean()), sd=float(lk.std()), generator_mu=study.MU,
                                          generator_sd=study.SD, fraction_at_bounds=float(np.mean((lk <= lo+1e-6) | (lk >= hi-1e-6))))
    with (dest / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (dest / "summary.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=1), encoding="utf-8")
    np.savez_compressed(dest / "windows.npz", **{f"{i}_{n}": a for i, lkw, lg, pf in pairs
                                                for n, a in (("log10k", lkw), ("lgcnn", lg), ("pflotran", pf))})
    fig, axes = plt.subplots(len(pairs), 4, figsize=(11, 2.9*len(pairs)), squeeze=False)
    for r, (i, lkw, lg, pf) in enumerate(pairs):
        vmax = max(lg.max(), pf.max())
        for a, arr, title, cmap, kw in ((axes[r, 0], lkw, f"Real. {i}: log10 K", "viridis", {}),
                                        (axes[r, 1], lg, "LGCNN 5080 [°C]", "inferno", dict(vmin=BG-.2, vmax=vmax)),
                                        (axes[r, 2], pf, "PFLOTRAN [°C]", "inferno", dict(vmin=BG-.2, vmax=vmax))):
            im = a.imshow(arr, cmap=cmap, **kw); a.set_title(title, fontsize=8); fig.colorbar(im, ax=a, shrink=.8)
        lim = np.abs(lg-pf).max()
        im = axes[r, 3].imshow(lg-pf, cmap="RdBu_r", vmin=-lim, vmax=lim)
        axes[r, 3].set_title(f"LGCNN − PFLOTRAN, RMSE {rows[r]['rmse_C']:.3f} K", fontsize=8); fig.colorbar(im, ax=axes[r, 3], shrink=.8)
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(dest / "comparison.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, name, label in zip(axes, ("mean_T_C", "max_T_C", "area_dT1K_m2"), ("mittlere T [°C]", "max. T [°C]", "Fläche ΔT>1 K [m²]")):
        x, y = [r[f"pflotran_{name}"] for r in rows], [r[f"lgcnn_{name}"] for r in rows]
        lo_, hi_ = min(x+y), max(x+y); a.plot([lo_, hi_], [lo_, hi_], "k", lw=1); a.scatter(x, y, color="#08519c")
        for r in rows:
            a.annotate(str(r["realization"]), (r[f"pflotran_{name}"], r[f"lgcnn_{name}"]), fontsize=7)
        a.set_xlabel(f"PFLOTRAN {label}"); a.set_ylabel(f"LGCNN {label}"); a.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(dest / "qoi_scatter.png", dpi=150); plt.close(fig)
    build_pdf(dest, summary, rows)
    archive = out.parent / f"{out.name}_pflotran_check.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                z.write(p, Path(dest.name) / p.relative_to(dest))
        for folder in sorted((out / "pflotran").glob("[0-9][0-9][0-9][0-9]")):
            for name in ("run.json", "solver.log"):
                if (folder / name).is_file():
                    z.write(folder / name, Path("pflotran") / folder.name / name)
    print(json.dumps(summary, indent=1))
    print("Archive for download:", archive, flush=True)


def build_pdf(dest, s, rows):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        import matplotlib
    except ImportError:
        print("reportlab missing: PDF skipped, PNG/CSV/JSON written", flush=True)
        return
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DV", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DV-B", str(fonts / "DejaVuSans-Bold.ttf")))
    ss = getSampleStyleSheet()
    for st in ss.byName.values():
        st.fontName = "DV-B" if "Heading" in st.name or st.name == "Title" else "DV"
    from PIL import Image as P

    def img(p, w=17):
        im = P.open(p)
        return Image(str(p), width=w*cm, height=w*cm*im.height/im.width)
    sd = s["ensemble_sd_lgcnn"]
    text = (f"{s['n_compared']} Felder des Input-Ensembles wurden mit PFLOTRAN (576 × 544, 27,5 Jahre, gleiche Pumpen und gleicher "
            f"Druckgradient) gelöst und im 80 × 64-Pumpenfenster mit LGCNN 5080 verglichen. Mittlere RMSE "
            f"{s['mean_rmse_C']:.3f} K, mittlerer Bias {s['mean_bias_C']:+.3f} K, größter Einzelfehler {s['max_abs_C']:.2f} K, "
            f"relativer L2-Fehler der Erwärmung {s['mean_rel_l2_anomaly']:.2f}.")
    tab = [["Zielgröße", "mittl. Fehler", "RMS-Fehler", "Ensemble-SD (LGCNN)", "RMS-Fehler / SD"]]
    for name, label in (("mean_T_C", "mittlere T [°C]"), ("max_T_C", "max. T [°C]"), ("area_dT1K_m2", "Fläche ΔT>1 K [m²]")):
        tab.append([label, f"{s[name+'_error_mean']:.3g}", f"{s[name+'_error_rms']:.3g}", f"{sd.get(name, float('nan')):.3g}",
                    f"{s.get(name+'_rms_error_over_ensemble_sd', float('nan')):.2f}"])
    per = [["Real.", "RMSE [K]", "Bias [K]", "max |e| [K]", "RMSE in Fahne [K]", "rel. L2"]] + [
        [r["realization"], f"{r['rmse_C']:.3f}", f"{r['bias_C']:+.3f}", f"{r['max_abs_C']:.2f}", f"{r['rmse_in_plume_C']:.3f}",
         f"{r['rel_l2_anomaly']:.2f}"] for r in rows]
    from reportlab.platypus import TableStyle
    from reportlab.lib import colors
    style = TableStyle([("FONTNAME", (0, 0), (-1, -1), "DV"), ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("GRID", (0, 0), (-1, -1), .3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#deebf7"))])
    t1, t2 = Table(tab), Table(per)
    t1.setStyle(style); t2.setStyle(style)
    story = [Paragraph("Kompatibilitätsprüfung: Input-Ensemble vs. LGCNN 5080 gegen PFLOTRAN", ss["Heading1"]),
             Paragraph(text, ss["BodyText"]), Spacer(1, 6), t1, Spacer(1, 6),
             Paragraph("Lesart: Ist der RMS-Fehler einer Zielgröße klein gegenüber ihrer Ensemble-Streuung (Verhältnis deutlich unter 1), "
                       "dominiert die Eingangsunsicherheit, und das LGCNN ist für diese Verteilung brauchbar. Verhältnisse nahe oder über 1 "
                       "bedeuten, dass der Surrogatfehler so groß ist wie das zu quantifizierende Signal.", ss["BodyText"]),
             Spacer(1, 6), t2, Spacer(1, 6), img(dest / "qoi_scatter.png"), img(dest / "comparison.png", 16),
             Paragraph(f"Eingangsfenster: Mittel log10 K {s['input_window_log10k']['mean']:.2f} (Generator μ {s['input_window_log10k']['generator_mu']:.2f}), "
                       f"SD {s['input_window_log10k']['sd']:.2f} (σ {s['input_window_log10k']['generator_sd']:.2f}), Anteil an den Normierungsgrenzen "
                       f"{s['input_window_log10k']['fraction_at_bounds']:.4f}. Fünf Felder geben nur eine grobe Fehlerabschätzung.", ss["BodyText"])]
    SimpleDocTemplate(str(dest / "PFLOTRAN_Check.pdf"), pagesize=A4, leftMargin=1.8*cm, rightMargin=1.8*cm,
                      topMargin=1.5*cm, bottomMargin=1.5*cm).build(story)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["run", "report"])
    p.add_argument("--out", type=Path, default=Path("run_output/qrf_5080"), help="Same --out as workflow.py")
    p.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--index", type=int, help="Run only this realization (e.g. $SLURM_ARRAY_TASK_ID)")
    p.add_argument("--ipvs", action="store_true", help="IPVS PFLOTRAN/PETSc defaults of the runner")
    p.add_argument("--exe", help="PFLOTRAN executable")
    p.add_argument("--launcher", choices=["direct", "srun", "mpiexec", "mpirun"], default="direct")
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--launcher-arg", action="append", default=[])
    args = p.parse_args(argv)
    out = args.out.resolve()
    (run if args.stage == "run" else report)(args, out)


if __name__ == "__main__":
    main()
