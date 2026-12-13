"""Prepare conditional 5080 inputs, run matched PFLOTRAN cases and measure prediction risk."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.pflotran_5080 import domain_study as domain
from examples.paired_pce_5080 import error_model as uq

DEFAULT = ROOT/"run_output/error_coupling"
GRIDS = {domain.label(g): g for g in domain.EXTENSION}
DIM = 10
ROI = (80, 64)
PUMPS = domain.runner.pump_cells(domain.PARENT, "along", domain.SPACING)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def geometry():
    return dict(shape_rc=list(domain.PARENT), cell_m=domain.CELL, years=domain.YEARS,
                pumps_rc=[list(p) for p in PUMPS], roi_rc=list(ROI),
                deck_sha256=hashlib.sha256(domain.runner.render_deck(2, domain.YEARS).encode()).hexdigest())


def axis_design(modes, step):
    """First the center, then positive and negative offsets in each selected direction."""
    eye = np.eye(DIM)[np.array(modes)-1]*step
    return np.vstack([np.zeros(DIM), np.stack([eye, -eye], axis=1).reshape(-1, DIM)])


def design(model, modes, step, validation, draws, seed):
    if (not modes or len(set(modes)) != len(modes) or not set(modes) <= set(range(1, DIM+1))
            or not 0 < step < np.inf or seed < 0 or validation < 2 or draws < 2):
        raise ValueError("Check modes 1..10, positive step, seed and sample counts (at least two)")
    # The axis evaluations are design points, never samples from the posterior.
    train = axis_design(modes, step)
    seeds = np.random.SeedSequence(seed).spawn(2)
    holdout, wh = model.sample(validation, seeds[0])
    ensemble, we = model.sample(draws, seeds[1])
    return np.vstack([train, holdout[:, :DIM], ensemble[:, :DIM]]), wh, we


def prepare(args):
    from examples.paired_pce_5080 import conditional_kl as kl
    from threadpoolctl import threadpool_limits

    pilot = args.kl_pilot
    spec = domain.read_json(pilot/"study.json")
    if any(spec[k] != v for k, v in geometry().items() if k != "deck_sha256"):
        raise ValueError("KL pilot geometry differs from the two-pump site")
    if args.seed == spec["seed"]:
        raise ValueError("Use a fresh seed independent of the KL screening draws")
    model = kl.BoundedKL.load(pilot/"generator.npz")
    if model.dimension < DIM or args.threads < 1:
        raise ValueError("Need at least ten KL directions and a positive thread count")
    x, wh, we = design(model, args.modes, args.step, args.validation, args.draws, args.seed)
    nfit = 1+2*len(args.modes)
    npair = nfit+len(wh)
    out = args.root
    if out.exists():
        raise ValueError("Choose a fresh --root or reuse the existing package with run")
    predict, info = kl.frozen_predictor(args.asset_root.resolve(), args.threads)
    if (pilot/"model.json").is_file():
        source = domain.read_json(pilot/"model.json")
        if (info["pressure_sha256"] != source["pressure_sha256"]
                or sorted(info["files_sha256"].values()) != sorted(source["files_sha256"].values())):
            raise ValueError("5080 files or pressure differ from the KL pilot")
    tasks = []
    k_roi = np.empty((len(x), *ROI), dtype=np.float32)
    low = np.empty_like(k_roi)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, threadpool_limits(args.threads):
        stage = Path(tmp)/"inputs"
        (stage/"fields").mkdir(parents=True)
        with (stage/"inference.log").open("w", encoding="utf-8") as log:
            for i, xi in enumerate(x):
                # Store exactly the float32 values seen by 5080. PFLOTRAN promotes them to double.
                k = model.generate(xi).astype(np.float32)
                if k.shape != domain.PARENT or not np.isfinite(k).all() or k.min() <= 0:
                    raise ValueError(f"Bad permeability at sample {i}")
                k_roi[i] = domain.regions(k)["roi"]
                with contextlib.redirect_stderr(log):
                    low[i] = predict(k)
                if i < npair:
                    name = f"fields/{i}.npy"
                    np.save(stage/name, k, allow_pickle=False)
                    tasks.append(dict(scenario="coupling", draw=i, field=name,
                                      role="fit" if i < nfit else "validation", sha256=domain.digest(k)))
                if i == 0 or (i+1) % 16 == 0 or i+1 == len(x):
                    print(f"5080 predictions {i+1}/{len(x)}", flush=True)
        np.savez_compressed(stage/"samples.npz", coordinates=x, permeability_m2=k_roi,
                            lgcnn_C=low, validation_weights=wh, ensemble_weights=we)
        plan = dict(**geometry(), schema=1, modes=args.modes, step=args.step, seed=args.seed,
                    draws=len(we), validation=len(wh), tasks=tasks,
                    generator_sha256=sha(pilot/"generator.npz"), samples_sha256=sha(stage/"samples.npz"),
                    source_manifest_sha256=spec["manifest_sha256"],
                    pressure_sha256=info["pressure_sha256"],
                    model_file_hashes=sorted(info["files_sha256"].values()))
        write_json(stage/"coupling.json", plan)
        (stage/"inference.log").unlink()
        stage.rename(out)
    print(f"Prepared {nfit} fit and {len(wh)} validation cases, {len(we)} propagation draws.")
    print("Inputs", out)
    if args.zip:
        print("Input archive", shutil.make_archive(str(out.resolve()), "zip", root_dir=out))


def load_package(root):
    """Verify every input and split before allowing any expensive run."""
    p = domain.read_json(root/"coupling.json")
    if p["schema"] != 1 or any(p[key] != value for key, value in geometry().items()):
        raise ValueError("Incompatible package, geometry or solver deck")
    path = root/"samples.npz"
    if sha(path) != p["samples_sha256"]:
        raise ValueError("Changed samples.npz")
    with np.load(path, allow_pickle=False) as data:
        samples = {k: v for k, v in data.items()}
    modes = p["modes"]
    x = samples["coordinates"]
    nfit = 1+2*len(modes)
    npair = nfit+p["validation"]
    n = npair+p["draws"]
    if (p["validation"] < 2 or p["draws"] < 2 or len(p["tasks"]) != npair
            or not modes or not 0 < p["step"] < np.inf or len(set(modes)) != len(modes)
            or not set(modes) <= set(range(1, DIM+1)) or x.shape != (n, DIM)
            or not np.array_equal(x[:nfit], axis_design(modes, p["step"]))
            or len(np.unique(x, axis=0)) != n or not all(np.isfinite(v).all() for v in samples.values())
            or samples["lgcnn_C"].shape != (n, *ROI)
            or samples["permeability_m2"].shape != (n, *ROI) or samples["permeability_m2"].min() <= 0):
        raise ValueError("Invalid or overlapping coupling design")
    uq.weights_for(samples["validation_weights"], p["validation"])
    uq.weights_for(samples["ensemble_weights"], p["draws"])
    seen = set()
    for i, t in enumerate(p["tasks"]):
        if (t["field"] != f"fields/{i}.npy" or "reuse" in t or t["scenario"] != "coupling"
                or t["draw"] != i or t["role"] != ("fit" if i < nfit else "validation")
                or t["sha256"] in seen):
            raise ValueError(f"Incorrect task identity or repeated input at {i}")
        k = domain.parent_field(root, t)
        if not np.array_equal(domain.regions(k)["roi"], samples["permeability_m2"][i]):
            raise ValueError(f"Unmatched 5080 input at task {i}")
        seen.add(t["sha256"])
    return p, samples


def collect(root, plan, grid, selected=()):
    shape = GRIDS[grid]
    cases, rows = {}, []
    for i, task in enumerate(plan["tasks"]):
        folder = root/"tasks"/str(i)
        row = dict(task=i, role=task["role"], grid=grid, parent_sha256=task["sha256"],
                   status="missing", attempt="", solver_s=None)
        if (folder/"running").exists():
            if i in selected:
                raise ValueError(f"Task {i} is already running")
            row["status"] = "running"
        else:
            path = domain.result_path(folder, task, shape)
            if path is not None:
                t, seconds = domain.checked(path, shape, domain.parent_field(root, task))
                cases[i] = domain.regions(t)["roi"].copy()
                row.update(status="verified", attempt=path.name, solver_s=seconds)
        rows.append(row)
    return cases, rows


def analyze(dest, plan, samples, cases, limit):
    x, k, low = (samples[key] for key in ("coordinates", "permeability_m2", "lgcnn_C"))
    low = low.astype(float)
    modes = plan["modes"]
    nfit, npair = 1+2*len(modes), len(plan["tasks"])
    ens = slice(npair, None)
    held = slice(nfit, npair)
    w = samples["ensemble_weights"]
    summary = dict(verified=len(cases), expected=npair, fit_required=nfit, modes=modes,
                   threshold_C=limit, sign="PFLOTRAN minus LGCNN 5080",
                   ensemble_ess=float(1/(w@w)), status="incomplete_fit")
    if 0 in cases:
        # A fixed output measures departure from a scenario, never model-error variance.
        reference = cases[0]-low[ens]
        np.savez_compressed(dest/"fixed_reference_deviation.npz", reference_C=cases[0],
                            **uq.error_maps(reference, w, limit))
    if cases:
        ids = sorted(cases)
        high = np.stack([cases[i] for i in ids])
        np.savez_compressed(dest/"paired.npz", task=ids, coordinates=x[ids], lgcnn_C=low[ids],
                            pflotran_C=high, error_C=high-low[ids])
    if not all(i in cases for i in range(nfit)):
        return summary

    high = np.stack([cases[i] for i in range(nfit)])
    residual = high-low[:nfit]
    model = uq.ErrorPCE.fit(x[:nfit], low[:nfit], high, modes)
    estimate = model.predict_error(x[ens])
    maps = uq.coupling_maps(k[ens], low[ens], estimate, w, limit)
    np.savez_compressed(dest/"error_pce.npz", modes=modes, coefficients_C=model.coefficients,
                        gaussian_sobol=model.sobol())
    np.savez_compressed(dest/"uncertainty.npz", **maps)
    np.savez_compressed(dest/"joint_samples.npz", coordinates=x[ens], weights=w, lgcnn_C=low[ens],
                        permeability_m2=k[ens], predicted_error_C=estimate)
    summary.update(status="incomplete_validation", condition_number=model.condition,
                   fit_rmse_C=float(np.mean((model.predict_error(x[:nfit])-residual)**2)**.5),
                   mean_cell_probability_abs_gt=float(maps["probability_abs_gt"].mean()),
                   mean_cell_variance={key: float(maps[key].mean()) for key in (
                       "lgcnn_variance_C2", "variance_C2", "twice_lgcnn_error_covariance_C2",
                       "implied_variance_C2")})
    # Differences between a symmetric pair's midpoint and the center expose curvature.
    energy = np.mean(model.coefficients[1:]**2, axis=(1, 2))
    directions = []
    for j, mode in enumerate(modes):
        plus, minus = residual[2*j+1:2*j+3]
        curvature = .5*(plus+minus)-residual[0]
        directions.append(dict(mode=mode, slope_rms_C=np.sqrt(energy[j]),
                               midpoint_rmse_C=np.sqrt(np.mean(curvature**2)),
                               gaussian_variance_share=energy[j]/energy.sum() if energy.sum() else None))
    domain.write_csv(dest/"directions.csv", directions)
    if not all(i in cases for i in range(nfit, npair)):
        return summary

    observed = np.stack([cases[i] for i in range(nfit, npair)])-low[held]
    predicted = model.predict_error(x[held])
    wh = samples["validation_weights"]
    baselines = dict(zero=np.zeros_like(residual[0]), center=residual[0],
                     fit_mean=residual.mean(axis=0), pce=predicted)
    scores = [dict(estimator=name, **uq.score(observed, y, wh)) for name, y in baselines.items()]
    domain.write_csv(dest/"validation.csv", scores)
    np.savez_compressed(dest/"validation.npz", weights=wh, coordinates=x[held],
                        observed_error_C=observed, predicted_error_C=predicted)
    for row in scores:
        print(f"{row['estimator']:10} held-out error RMSE {row['rmse_C']:.5f} C")
    observed_event = np.abs(observed) > limit
    summary.update(status="complete", validation_ess=float(1/(wh@wh)),
                   validation_mean_cell_probability_abs_gt=float(uq.average(observed_event, wh).mean()),
                   validation_probability_brier=float(uq.average(
                       (observed_event-maps["probability_abs_gt"])**2, wh).mean()))
    return summary


def report(args, plan, samples, cases, rows):
    dest = Path(tempfile.mkdtemp(dir=args.root, prefix="coupling-report-"))
    domain.write_csv(dest/"status.csv", rows)
    shutil.copyfile(args.root/"coupling.json", dest/"coupling.json")
    summary = analyze(dest, plan, samples, cases, args.threshold)
    summary.update(grid=args.grid)
    write_json(dest/"summary.json", summary)
    print(f"{summary['status']}  {len(cases)}/{len(rows)} pairs verified. Report {dest}")
    if args.zip:
        print("Report archive", shutil.make_archive(str(dest.resolve()), "zip",
                                                   root_dir=dest.parent, base_dir=dest.name))


def execute(args):
    if not 0 < args.threshold < np.inf:
        raise ValueError("The absolute-error threshold must be positive and finite")
    plan, samples = load_package(args.root)
    tasks = plan["tasks"]
    if args.action == "run":
        ids = args.task or list(range(len(tasks)))
        if min(ids) < 0 or max(ids) >= len(tasks) or len(set(ids)) != len(ids):
            raise ValueError(f"Select distinct task IDs from 0 to {len(tasks)-1}")
        cases, _ = collect(args.root, plan, args.grid, ids)
        missing = [i for i in ids if i not in cases]
        print(f"{len(missing)} PFLOTRAN launches needed on {args.grid}. Tasks {missing}", flush=True)
        if args.dry_run:
            return
        for i in missing:
            domain.run_task(args, i, tasks[i], grids=[GRIDS[args.grid]])
        if args.run_only:
            return
    cases, rows = collect(args.root, plan, args.grid)
    report(args, plan, samples, cases, rows)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    p = subs.add_parser("prepare", help="Run 5080 and prepare a portable solver package")
    p.add_argument("--kl-pilot", type=Path, default=ROOT/"run_output/kl_pilot")
    p.add_argument("--asset-root", type=Path, default=ROOT)
    p.add_argument("--modes", type=int, nargs="+", default=[1, 2, 3], help="One-based KL directions")
    p.add_argument("--step", type=float, default=1.)
    p.add_argument("--validation", type=int, default=5)
    p.add_argument("--draws", type=int, default=256)
    p.add_argument("--seed", type=int, default=508012)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--zip", action="store_true")
    r = subs.add_parser("run", help="Run missing PFLOTRAN cases on one selected grid")
    r.add_argument("--ipvs", action="store_true")
    r.add_argument("--exe")
    r.add_argument("--task", nargs="+", type=int, help="Restrict launches only")
    group = r.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--run-only", action="store_true", help="Skip report for array jobs")
    s = subs.add_parser("report", help="Verify and analyze existing simulations without solving")
    for sub in (r, s):
        sub.add_argument("--grid", choices=GRIDS, required=True)
        sub.add_argument("--threshold", type=float, default=.2, help="Absolute error in degrees C")
        sub.add_argument("--zip", action="store_true", help="Archive the compact report")
    for sub in (p, r, s):
        sub.add_argument("--root", type=Path, default=DEFAULT)
    args = cli.parse_args(argv)
    if args.action == "run" and (args.dry_run or args.run_only) and args.zip:
        cli.error("--zip requires report generation")
    try:
        if args.action == "prepare":
            prepare(args)
        else:
            execute(args)
    except (OSError, EOFError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Error coupling failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
