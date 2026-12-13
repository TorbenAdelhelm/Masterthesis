"""Quantify permeability-induced temperature uncertainty from frozen 5080 draws."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.paired_pce_5080 import error_model, temperature_stats as stats
from examples.paired_pce_5080.coupling_inputs import DIM, load_samples, sha


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matched_design(pilot, plan, x, w):
    """Check that fitting and propagation share physics, generator and posterior."""
    from examples.paired_pce_5080 import conditional_kl as kl

    spec = json.loads((pilot/"study.json").read_text(encoding="utf-8"))
    model = json.loads((pilot/"model.json").read_text(encoding="utf-8"))
    if (sha(pilot/"generator.npz") != plan["generator_sha256"]
            or spec["manifest_sha256"] != plan["source_manifest_sha256"]
            or model["pressure_sha256"] != plan["pressure_sha256"]
            or sorted(model["files_sha256"].values()) != plan["model_file_hashes"]
            or any(spec[k] != plan[k] for k in ("shape_rc", "roi_rc", "pumps_rc", "cell_m", "years"))
            or DIM not in spec["dimensions"] or spec["seed"] == plan["seed"]):
        raise ValueError("Need a matching KL pilot, model and pressure with an independent seed")
    generator, design = kl.load_design(pilot, spec)
    train = design["train"][0][:, :DIM]
    if len(np.unique(np.vstack((train, x)), axis=0)) != len(train)+len(x):
        raise ValueError("Training and benchmark coordinates must be unique and disjoint")
    # Replay full latent well draws. Posterior weights cannot be recovered from x alone.
    proposal, weights = generator.sample(len(w), np.random.SeedSequence(plan["seed"]).spawn(2)[1])
    if not np.array_equal(proposal[:, :DIM], x) or not np.allclose(weights, w, rtol=1e-10, atol=0):
        raise ValueError("Propagation coordinates or weights disagree with the generator")
    return spec, generator, design


def benchmark(dest, pilot, plan, x, t, w, direct):
    """Fit on the KL training cache only. Never tune or train on propagation draws."""
    from examples.paired_pce_5080 import conditional_kl as kl

    spec, _, design = matched_design(pilot, plan, x, w)
    train, wt = design["train"]
    train = train[:, :DIM]
    tt = kl.read_predictions(pilot, "train", DIM, len(train))
    mean, _ = kl.moments(tt, wt)
    result = dict(training_draws=len(train), training_seed=spec["seed"],
                  training_mean_rmse_C=kl.weighted_rmse(t-mean, w), models={})
    for name, degree in (("linear", 1), ("quadratic", 2)):
        indices, coef, pred, condition, loo = kl.fit_hermite(train, tt, wt, x, degree)
        if degree == 2 and (pilot/f"pce-{DIM}.npz").exists():
            with np.load(pilot/f"pce-{DIM}.npz", allow_pickle=False) as rec:
                if (not np.array_equal(rec["indices"], indices)
                        or not np.allclose(rec["coefficients"], coef, atol=1e-9, rtol=1e-8)):
                    raise ValueError("Cached quadratic PCE disagrees with the training predictions")
        maps, samples = stats.fields(pred, w, direct["thresholds_C"], plan["cell_m"])
        metrics = stats.comparison(t, pred, direct, maps, w)
        result["models"][name] = dict(terms=len(indices), condition=float(condition), loo_rmse_C=loo,
                                      beats_training_mean=metrics["rmse_C"] < result["training_mean_rmse_C"],
                                      **metrics, **stats.summary(maps, samples))
        np.savez_compressed(dest/f"pce_{name}.npz", **maps, **samples)
    return result


def validate(dest, root, grid, plan, samples):
    """Score only the random validation split against verified, paired solver fields."""
    from examples.paired_pce_5080 import error_coupling as coupling

    verified, _ = coupling.load_package(root)
    if verified != plan:
        raise ValueError("Package changed during analysis")
    cases, rows = coupling.collect(root, plan, grid)
    write_csv(dest/"solver_status.csv", rows)
    ids = [i for i, task in enumerate(plan["tasks"]) if task["role"] == "validation"]
    missing = [i for i in ids if i not in cases]
    result = dict(grid=grid, expected=len(ids), missing=missing, verified=len(ids)-len(missing),
                  status="incomplete" if missing else "complete")
    if not missing:
        observed = np.stack([cases[i] for i in ids])
        low = samples["lgcnn_C"][ids].astype(float)
        w = error_model.weights_for(samples["validation_weights"], len(ids))
        error = observed-low
        result.update(ess=float(1/(w@w)), sign="PFLOTRAN minus LGCNN 5080",
                      bias_C=float(error_model.average(error, w).mean()),
                      **error_model.score(observed, low, w))
        np.savez_compressed(dest/"validation.npz", task=ids, weights=w,
                            bias_C=error_model.average(error, w),
                            rmse_C=np.sqrt(error_model.average(error**2, w)))
    return result


def analyze(dest, root, thresholds, pilot=None, grid=None):
    plan, data = load_samples(root)
    start = len(plan["tasks"])
    x, k, t = (data[key][start:].astype(float) for key in
               ("coordinates", "permeability_m2", "lgcnn_C"))
    maps, samples = stats.fields(t, data["ensemble_weights"], thresholds, plan["cell_m"])
    w = samples["weights"]
    report = dict(schema=1, draws=len(w), ess=float(1/(w@w)), max_weight=float(w.max()),
                  first_sample_row=start, kl_modes=DIM, source={key: plan[key] for key in (
                      "samples_sha256", "generator_sha256", "source_manifest_sha256", "seed",
                      "pressure_sha256", "model_file_hashes", "shape_rc", "cell_m", "years",
                      "pumps_rc", "roi_rc")}, direct=stats.summary(maps, samples))
    np.savez_compressed(dest/"temperature.npz", **maps)
    np.savez_compressed(dest/"distributions.npz", **samples, thresholds_C=maps["thresholds_C"],
                        sample_row=np.arange(start, start+len(w)))
    convergence = stats.convergence(t, maps, samples)
    write_csv(dest/"convergence.csv", convergence)
    sensitivity, r = stats.sensitivity(k, t, x, samples)
    np.savez_compressed(dest/"sensitivity.npz", **sensitivity, thresholds_C=maps["thresholds_C"],
                        kl_peak_r=r[:, 0], kl_area_r=r[:, 1:])
    rows = []
    for mode, correlations in enumerate(sensitivity["kl_temperature_r"]):
        finite = correlations[np.isfinite(correlations)]
        for j, limit in enumerate(thresholds):
            rows.append(dict(mode=mode+1, temperature_rms_r=stats.rms(finite) if finite.size else None,
                             peak_r=r[mode, 0], threshold_C=limit, area_r=r[mode, j+1]))
    write_csv(dest/"kl_sensitivity.csv", rows)
    if pilot is not None:
        report["pce"] = benchmark(dest, pilot, plan, x, t, w, maps)
    if grid is not None:
        report["validation"] = validate(dest, root, grid, plan, data)
    (dest/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                     encoding="utf-8")
    return report, maps, samples, convergence, rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT/"run_output/error_coupling",
                     help="Directory containing coupling.json and samples.npz")
    cli.add_argument("--out", type=Path, help="New report directory (default: unique under --root)")
    cli.add_argument("--thresholds", nargs="+", type=float, default=[11.1, 11.6],
                     help="Absolute temperatures in degrees C, strict greater-than")
    cli.add_argument("--kl-pilot", type=Path, help="Benchmark temperature PCE from a matching KL pilot")
    cli.add_argument("--grid", choices=("448x416", "576x544"),
                     help="Also validate against existing matched PFLOTRAN cases without running them")
    cli.add_argument("--no-plots", action="store_true", help="Skip Matplotlib figures")
    cli.add_argument("--zip", action="store_true", help="Archive the report without the inputs")
    args = cli.parse_args(argv)
    try:
        if args.out is not None and args.out.exists():
            raise ValueError("Use a fresh --out directory")
        if not args.root.is_dir():
            raise ValueError(f"Missing sample directory {args.root}")
        parent = args.out.parent if args.out else args.root
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp)/"report"
            stage.mkdir()
            out = args.out or parent/("permeability-uq-"+Path(tmp).name)
            if args.zip and Path(str(out)+".zip").exists():
                raise ValueError("Report archive already exists")
            result = analyze(stage, args.root, args.thresholds, args.kl_pilot, args.grid)
            from examples.paired_pce_5080.temperature_report import render
            render(stage, *result, plots=not args.no_plots)
            stage.rename(out)
        report = result[0]
        print(f"Direct 5080: {report['draws']} draws, ESS {report['ess']:.1f}, "
              f"mean cell variance {report['direct']['mean_cell_variance_C2']:.6g} C^2")
        if args.kl_pilot:
            for name, info in report["pce"]["models"].items():
                print(f"{name} PCE RMSE {info['rmse_C']:.5g} C, "
                      f"beats training mean: {info['beats_training_mean']}")
        if args.grid:
            print("Matched validation:", report["validation"]["status"])
        print("Report", (out/"report.html").resolve())
        if args.zip:
            print("Archive", shutil.make_archive(str(out.resolve()), "zip", root_dir=out))
    except (OSError, EOFError, BadZipFile, ValueError, KeyError, ImportError, np.linalg.LinAlgError) as exc:
        print(f"Permeability UQ failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
