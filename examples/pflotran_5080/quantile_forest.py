"""Fit and validate a quantile forest on the paired 5080 permeability-temperature fields."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy.ndimage import uniform_filter

if __package__:
    from . import domain_study as study
    from . import run as runner
else:
    import domain_study as study
    import run as runner

TARGETS = {"reference": study.PARENT, "candidate": study.EXTENSION[0]}
LEVELS = np.linspace(0., 1., 101)
PATH_POINTS = 32
POSITION = ("downstream_m", "cross_flow_m", "distance_m")
LIMITATIONS = [
    "Cells of one realization are strongly correlated. Pooled cell fractions overstate the effective "
    "sample size, so judge calibration by the spread across held-out realizations.",
    "The solver map from permeability to temperature is deterministic. Interval width measures the "
    "information lost by the chosen local covariates, not physical uncertainty.",
    "Forest quantiles never leave the range of the training temperatures.",
    "Three draws per scenario cannot establish rare-event or tail behavior.",
    "Only the fixed 80 x 64 cell window around the first pump is modelled.",
    "The 576 x 544 domain remains a provisional reference.",
]


def design(parent, shape, radii):
    """Covariates of every cell in the fixed pump window, in the cell order of study.regions."""
    row, col = runner.pump_cells(shape, "along", study.SPACING)[0]
    log_k = np.log10(study.crop(parent, shape))
    ii, jj = np.meshgrid(np.arange(row-8, row+72), np.arange(col-32, col+32), indexing="ij")
    if ii.min() < 0 or jj.min() < 0 or ii.max() >= shape[0] or jj.max() >= shape[1]:
        raise ValueError("Domain does not cover the fixed pump region")
    dr, dc = (ii-row)*study.CELL, (jj-col)*study.CELL
    features = [dr, dc, np.hypot(dr, dc), log_k[ii, jj]]
    names = [*POSITION, "log10_k"]
    for r in radii:
        features.append(uniform_filter(log_k, size=2*r+1, mode="nearest")[ii, jj])
        names.append(f"mean_log10_k_{(2*r+1)*study.CELL}m")
    # Arithmetic mean of log10 k along the straight segment from the first pump to the cell.
    s = np.linspace(0., 1., PATH_POINTS)[:, None, None]
    along = log_k[np.rint(row + s*(ii-row)).astype(int), np.rint(col + s*(jj-col)).astype(int)]
    features.append(along.mean(axis=0))
    names.append("path_mean_log10_k")
    return np.stack([f.ravel() for f in features], axis=1), names


def load_pairs(args, selected, shape):
    """Verified permeability-temperature pairs. Applies the checks of validate-pairs."""
    pairs, missing = [], []
    for index, task in selected.items():
        directory = args.root / "tasks" / str(index)
        if (directory / "running").exists():
            raise ValueError(f"Task {index} is running. Check {directory} before retrying")
        parent = study.parent_field(args.root, task)
        path = study.result_path(directory, task, shape)
        state = "missing" if path is None else "verified"
        print(f"Task {index:2} {task['scenario']:8} draw {task['draw']}  {study.label(shape)}: {state}")
        if path is None:
            missing.append(index)
            continue
        temperature = study.checked(path, shape, parent)[0]
        x, names = design(parent, shape, args.radii)
        pairs.append(dict(task=index, scenario=task["scenario"], draw=task["draw"], x=x, names=names,
                          y=study.regions(temperature)["roi"].ravel(), sha256=task["sha256"]))
    return pairs, missing


def cross_validate(pairs, *, holdout="realization", level=.9, stride=2, n_estimators=500,
                   min_samples_leaf=5, seed=0, threads=1, baseline=True, keep_maps=False):
    """Fit on all realizations except the held-out group and score the held-out fields."""
    try:
        from subsurface_uq.statistics.quantile_forest import (
            QuantileRegressionForest, g_statistic, score_quantiles)
    except ImportError as exc:
        raise RuntimeError("Install the package with `python -m pip install -e \".[qrf]\"`") from exc
    if holdout not in ("realization", "scenario") or stride < 1 or threads < 1:
        raise ValueError("Holdout must be realization or scenario, with positive stride and threads")
    if not 0 < level < 1 or abs(level*100 - round(level*100)) > 1e-9:
        raise ValueError("Level must be a multiple of 0.01 in (0,1)")
    keys = [p["task"] if holdout == "realization" else p["scenario"] for p in pairs]
    groups = list(dict.fromkeys(keys))
    if len(groups) < 2:
        raise ValueError("At least two held-out groups are required")
    window = np.zeros((80, 64), bool)
    window[::stride, ::stride] = True
    window = window.ravel()
    column = int(round(level*100))
    models = {"qrf": slice(None)}
    if baseline:
        models["position"] = slice(0, len(POSITION))
    rows, inside, maps = [], {}, {}
    for fold, group in enumerate(groups):
        train = [p for p, k in zip(pairs, keys) if k != group]
        test = [p for p, k in zip(pairs, keys) if k == group]
        x_train = np.concatenate([p["x"][window] for p in train])
        y_train = np.concatenate([p["y"][window] for p in train])
        forests = {}
        for name, columns in models.items():
            print(f"Fold {fold+1}/{len(groups)} ({holdout} {group}): fitting {name} on {len(y_train)} cells",
                  flush=True)
            forests[name] = QuantileRegressionForest(
                n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                random_state=seed+fold, n_jobs=threads).fit(x_train[:, columns], y_train)
        for p in test:
            row = dict(task=p["task"], scenario=p["scenario"], draw=p["draw"], holdout=group, cells=len(p["y"]))
            for name, columns in models.items():
                scores = score_quantiles(forests[name], p["x"][:, columns], p["y"], levels=LEVELS)
                mean = forests[name].predict_mean(p["x"][:, columns])
                lower, upper = scores.limits(level)
                curve = scores.inside.mean(axis=0)
                row.update({f"{name}_me_C": float(np.mean(mean - p["y"])),
                            f"{name}_rmse_C": float(np.sqrt(np.mean((mean - p["y"])**2))),
                            f"{name}_observed_fraction": float(curve[column]),
                            f"{name}_mean_width_C": float(np.mean(upper - lower)),
                            f"{name}_g_statistic": g_statistic(LEVELS, curve),
                            f"{name}_pinball_C": float(scores.pinball.mean())})
                for scope in ("all", p["scenario"]):
                    total = inside.setdefault((name, scope), [np.zeros(len(LEVELS)), 0])
                    total[0] += scores.inside.sum(axis=0)
                    total[1] += len(p["y"])
                if keep_maps and name == "qrf":
                    maps[p["task"]] = dict(temperature_C=p["y"].reshape(80, 64), mean_C=mean.reshape(80, 64),
                                           lower_C=lower.reshape(80, 64), upper_C=upper.reshape(80, 64))
            if baseline:
                row["skill_rmse"] = 1 - row["qrf_rmse_C"] / row["position_rmse_C"]
                row["skill_pinball"] = 1 - row["qrf_pinball_C"] / row["position_pinball_C"]
            rows.append(row)
            print(f"Task {p['task']:2} {p['scenario']:8} draw {p['draw']}  RMSE {row['qrf_rmse_C']:.5f} C  "
                  f"observed {row['qrf_observed_fraction']:.3f}  G {row['qrf_g_statistic']:.3f}"
                  + (f"  pinball skill {row['skill_pinball']:.3f}" if baseline else ""), flush=True)
    curves = {key: total[0] / total[1] for key, total in inside.items()}
    return dict(rows=rows, curves=curves, maps=maps, models=list(models), level=level,
                features=pairs[0]["names"],
                summary=summarize(rows, curves, list(models), level, column, g_statistic))


def summarize(rows, curves, models, level, column, g_statistic):
    out = []
    for scope in ("all", *dict.fromkeys(r["scenario"] for r in rows)):
        group = [r for r in rows if scope in ("all", r["scenario"])]
        record = dict(scenario=scope, realizations=len(group), interval_level=level)
        for name in models:
            fractions = [r[f"{name}_observed_fraction"] for r in group]
            record.update({f"{name}_fraction_pooled": float(curves[name, scope][column]),
                           f"{name}_fraction_min": min(fractions), f"{name}_fraction_max": max(fractions),
                           f"{name}_g_pooled": g_statistic(LEVELS, curves[name, scope]),
                           f"{name}_g_mean": float(np.mean([r[f"{name}_g_statistic"] for r in group])),
                           f"{name}_rmse_mean_C": float(np.mean([r[f"{name}_rmse_C"] for r in group])),
                           f"{name}_pinball_mean_C": float(np.mean([r[f"{name}_pinball_C"] for r in group]))})
        if "position" in models:
            record["skill_pinball_mean"] = float(np.mean([r["skill_pinball"] for r in group]))
        out.append(record)
    return out


def plot_calibration(path, result):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    left.plot([0, 1], [0, 1], color="black", lw=1)
    for (name, scope), curve in result["curves"].items():
        if scope == "all":
            style = dict(color="#08519c", lw=2) if name == "qrf" else dict(color="#969696", lw=1.5, ls="--")
            left.plot(LEVELS, curve, label=f"{name}, pooled", **style)
        elif name == "qrf":
            left.plot(LEVELS, curve, lw=.8, alpha=.6, label=scope)
    left.set(xlabel="nominal interval probability p", ylabel="observed fraction", aspect="equal")
    left.legend(frameon=False, fontsize=8)
    rows = sorted(result["rows"], key=lambda r: r["task"])
    right.axhline(result["level"], color="black", lw=1)
    right.plot([f"{r['task']}" for r in rows], [r["qrf_observed_fraction"] for r in rows], "o", color="#08519c")
    if "position" in result["models"]:
        right.plot([f"{r['task']}" for r in rows], [r["position_observed_fraction"] for r in rows], "s",
                   color="#969696", ms=4, label="position only")
        right.legend(frameon=False, fontsize=8)
    right.set(xlabel="held-out pair (task ID)", ylabel=f"fraction inside {result['level']:.0%} interval")
    for axis in (left, right):
        axis.grid(alpha=.25)
    fig.savefig(path, dpi=150)


def report(args, plan, selected, shape, pairs, result):
    dest = Path(tempfile.mkdtemp(dir=args.root, prefix="qrf-pairs-report-"))
    study.write_csv(dest / "realizations.csv", result["rows"])
    study.write_csv(dest / "summary.csv", result["summary"])
    columns = {"nominal_probability": LEVELS}
    for (name, scope), curve in sorted(result["curves"].items()):
        columns[f"{name}_{scope}"] = curve
    study.write_csv(dest / "accuracy_plot.csv",
                    [dict(zip(columns, values)) for values in zip(*columns.values())])
    if args.maps:
        for task, maps in result["maps"].items():
            np.savez_compressed(dest / f"task-{task}-{study.label(shape)}-qrf.npz", level=result["level"], **maps)
    if args.plot:
        plot_calibration(dest / "calibration.png", result)
    import sklearn
    settings = dict(target_grid_rc=shape, cell_m=study.CELL, final_years=study.YEARS, layout="along",
                    spacing_m=study.SPACING, window_rc=[80, 64], interval_level=args.level,
                    holdout=args.holdout, features=result["features"], radii_cells=args.radii,
                    path_points=PATH_POINTS, stride=args.stride, n_estimators=args.n_estimators,
                    min_samples_leaf=args.min_samples_leaf, seed=args.seed, baseline=not args.no_baseline,
                    pairs_used=[p["task"] for p in pairs], pairs_expected=list(selected),
                    complete=len(pairs) == len(selected),
                    plan_sha256=hashlib.sha256((args.root / "plan.json").read_bytes()).hexdigest(),
                    deck_sha256=plan["deck_sha256"], numpy=np.__version__, sklearn=sklearn.__version__,
                    parent_sha256={p["task"]: p["sha256"] for p in pairs}, limitations=LIMITATIONS)
    (dest / "study.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    for s in result["summary"]:
        base = f"  position-only G {s['position_g_pooled']:.3f}" if "position" in result["models"] else ""
        print(f"{s['scenario']:8} {s['realizations']:2} held out  inside {args.level:.0%} interval: "
              f"pooled {s['qrf_fraction_pooled']:.3f} (per realization {s['qrf_fraction_min']:.3f}"
              f"-{s['qrf_fraction_max']:.3f})  G {s['qrf_g_pooled']:.3f}{base}")
    print("QRF report:", dest, flush=True)
    if args.zip:
        archive = shutil.make_archive(str(dest), "zip", root_dir=dest.parent, base_dir=dest.name)
        print("Report archive:", archive, flush=True)


def fit_pairs(args, plan):
    selected = study.pair_tasks(plan)
    shape = TARGETS[args.target]
    pairs, missing = load_pairs(args, selected, shape)
    print(f"{len(pairs)} of {len(selected)} pairs usable, {len(missing)} missing; "
          f"{80*64} cells per pair, every {args.stride}th row and column used for fitting.", flush=True)
    if args.dry_run:
        return
    if len(pairs) < 4:
        raise ValueError("At least four verified pairs are required. Run validate-pairs first")
    result = cross_validate(pairs, holdout=args.holdout, level=args.level, stride=args.stride,
                            n_estimators=args.n_estimators, min_samples_leaf=args.min_samples_leaf,
                            seed=args.seed, threads=args.threads, baseline=not args.no_baseline,
                            keep_maps=args.maps)
    report(args, plan, selected, shape, pairs, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    p = subs.add_parser("fit-pairs", help="Leave-one-out quantile forest on the 12 validate-pairs fields")
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--target", choices=sorted(TARGETS), default="reference",
                   help="Temperatures of the 576x544 reference or the 448x416 candidate grid")
    p.add_argument("--holdout", choices=["realization", "scenario"], default="realization",
                   help="Leave one field out, or one whole correlation scenario out")
    p.add_argument("--level", type=float, default=.9, help="Prediction-interval probability, a multiple of 0.01")
    p.add_argument("--radii", nargs="+", type=int, default=[2, 7, 22], help="Window radii in cells")
    p.add_argument("--stride", type=int, default=2, help="Use every nth row and column for fitting")
    p.add_argument("--n-estimators", type=int, default=500)
    p.add_argument("--min-samples-leaf", type=int, default=5)
    p.add_argument("--seed", type=int, default=5080)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--no-baseline", action="store_true", help="Skip the position-only comparison forest")
    p.add_argument("--maps", action="store_true", help="Save held-out mean and interval limits")
    p.add_argument("--plot", action="store_true", help="Render the accuracy plot as PNG (matplotlib)")
    p.add_argument("--zip", action="store_true", help="Package only this report for transfer")
    p.add_argument("--dry-run", action="store_true", help="Verify the pairs without fitting")
    args = parser.parse_args(argv)
    if args.dry_run and (args.maps or args.plot or args.zip):
        parser.error("--maps, --plot and --zip require fitting")
    if any(r < 1 for r in args.radii):
        parser.error("Window radii must be positive")
    try:
        data = study.read_json(args.root / "plan.json")
        if (data["grids_rc"] != [list(g) for g in study.GRIDS] or
                data["deck_sha256"] != hashlib.sha256(runner.render_deck(2, study.YEARS).encode()).hexdigest()):
            raise ValueError("Grids or simulation deck changed since planning")
        if args.plot:
            try:
                import matplotlib.figure  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("Install matplotlib for --plot or omit this flag") from exc
        fit_pairs(args, data)
    except (OSError, ValueError, RuntimeError, KeyError, EOFError) as exc:
        print(f"Quantile forest study failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
