"""Plan, run and compare nested 5080 PFLOTRAN domains at a fixed two-pump site."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
import sys
import tempfile

import numpy as np

if __package__:
    from . import run as runner
else:
    import run as runner

ROOT = Path(__file__).resolve().parents[2] / "run_output/pflotran_5080/domain_study"
GRIDS = ((128, 96), (160, 128), (192, 160), (256, 224), (384, 320))
PARENT = (576, 544)  # Keep context outside the largest PFLOTRAN domain for 5080.
# Fitted truncated log10(k) marginal from the 82 RUN_1 patches in the paired pilot.
BOUNDS = (1.0193679918450561e-11, 5.09683995922528e-9)
MU, SD = -9.634508325645072, 0.5197386150718087
YEARS, SPACING, BACKGROUND = 27.5, 100, 10.6
CELL = runner.CELL_M


def crop(a, shape):
    margins = np.subtract(a.shape, shape)
    if np.any(margins < 0) or np.any(margins % 2):
        raise ValueError(f"Cannot center {shape} in {a.shape}")
    r, c = margins // 2
    return a[r:r+shape[0], c:c+shape[1]]


def gaussian(shape, scales, rng):
    """Separable Gaussian convolution on extra white noise, retaining only valid cells."""
    kernels = []
    for ell in scales:
        # Convolution of two Gaussian kernels doubles their variance in distance.
        sigma = ell / (CELL * np.sqrt(2))
        radius = int(np.ceil(6 * sigma))
        weights = np.exp(-0.5 * (np.arange(-radius, radius+1) / sigma)**2)
        kernels.append(weights / np.linalg.norm(weights))
    extended = tuple(n + len(w)-1 for n, w in zip(shape, kernels))
    z = rng.standard_normal(extended)
    for axis, weights in enumerate(kernels):
        n = z.shape[axis]
        spectrum = np.fft.rfft(weights, n=n)
        if axis == 0:
            spectrum = spectrum[:, None]
        z = np.fft.irfft(np.fft.rfft(z, axis=axis) * spectrum, n=n, axis=axis)
        # Discard every circularly wrapped output, including the corner halos.
        z = z[len(weights)-1:, :] if axis == 0 else z[:, len(weights)-1:]
    return z


def permeability(scales, seed):
    z = gaussian(PARENT, scales, np.random.default_rng(seed))
    normal = NormalDist()
    lo, hi = [normal.cdf((x-MU)/SD) for x in np.log10(BOUNDS)]
    scores = np.fromiter((normal.inv_cdf(lo + (hi-lo)*normal.cdf(x))
                          for x in z.flat), dtype=float, count=z.size)
    return np.clip(10**(MU + SD*scores.reshape(PARENT)), *BOUNDS)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def label(shape):
    return f"{shape[0]}x{shape[1]}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(folder, shape, parent):
    """Reject stale, shifted or unrelated cases, even if saved as verified."""
    m = read_json(folder / "run.json")
    cells = runner.pump_cells(shape, "along", SPACING)
    expected = dict(status="verified", returncode=0, case="study", layout="along",
                    spacing_m=SPACING, shape_rc=list(shape), cell_m=CELL, final_years=YEARS,
                    pump_cells_rc=[list(c) for c in cells])
    for key, value in expected.items():
        if m.get(key) != value:
            raise ValueError(f"{folder}: expected {key}={value}")
    if (folder / "pflotran.in").read_text(encoding="ascii") != runner.render_deck(2, YEARS):
        raise ValueError(f"{folder}: different simulation deck")
    k = runner.saved_permeability(folder, m)
    if not np.array_equal(k, crop(parent, shape)):
        raise ValueError(f"{folder}: permeability does not match the parent crop")
    _, temperature = runner.checked_snapshot(folder, YEARS, k, cells)
    return temperature.astype(float, copy=False), m["elapsed_s"]


def plan(args):
    if args.draws < 1 or args.seed < 0 or not 0 < args.short_m < args.long_m <= 1000:
        raise ValueError("Choose positive draws, a nonnegative seed and 0 < short < long <= 1000 m")
    short, long = args.short_m, args.long_m
    scenarios = {"short": (short, short), "long": (long, long),
                 "along": (long, short), "across": (short, long)}
    baseline = np.full(PARENT, 2.4e-10)
    reuse = {}
    for folder in args.reuse:
        shape = tuple(read_json(folder / "run.json")["shape_rc"])
        if shape not in GRIDS or label(shape) in reuse:
            raise ValueError(f"Unexpected or duplicate grid for reuse: {shape}")
        checked(folder, shape, baseline)
        reuse[label(shape)] = str(folder.resolve())
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    if (root / "plan.json").exists() or (root / "tasks").exists():
        raise ValueError("Plan already exists. Use run/report or choose a fresh --root")
    tasks = [dict(scenario="homogeneous", draw=0, reuse=reuse, sha256=digest(baseline))]
    (root / "tasks").mkdir()
    (root / "fields").mkdir()
    for draw in range(args.draws):
        for index, (name, scales) in enumerate(scenarios.items()):
            seed = [args.seed, draw, index]
            k = permeability(scales, seed)
            path = f"fields/{name}-{draw:03d}.npy"
            np.save(root / path, k, allow_pickle=False)
            tasks.append(dict(scenario=name, draw=draw, lengths_rc_m=scales,
                              seed=seed, field=path, sha256=digest(k)))
        print(f"Generated draw {draw+1}/{args.draws}", flush=True)
    data = dict(grids_rc=GRIDS, parent_rc=PARENT, spacing_m=SPACING, cell_m=CELL,
                parent_pump_cells_rc=runner.pump_cells(PARENT, "along", SPACING),
                final_years=YEARS, bounds_m2=BOUNDS, log10_mu=MU, log10_sd=SD,
                deck_sha256=hashlib.sha256(runner.render_deck(2, YEARS).encode()).hexdigest(),
                numpy=np.__version__, tasks=tasks)
    (root / "plan.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    print(f"Tasks 0..{len(tasks)-1}, {len(tasks)*len(GRIDS)-len(reuse)} launches after reuse. "
          "No solver launched.")


def parent_field(root, task):
    if task["scenario"] == "homogeneous":
        k = np.full(PARENT, 2.4e-10)
    else:
        k = np.load(root / task["field"], allow_pickle=False)
    if k.shape != PARENT or digest(k) != task["sha256"]:
        raise ValueError("Saved parent field differs from the study plan")
    return k


def result_path(directory, task, shape):
    key = label(shape)
    if key in task.get("reuse", {}):
        return Path(task["reuse"][key])
    for path in sorted(directory.glob(key+"-*"), reverse=True):
        if (path / "run.json").is_file() and read_json(path / "run.json")["status"] == "verified":
            return path
    return None


def run_task(args, index, task):
    parent = parent_field(args.root, task)
    directory = args.root / "tasks" / str(index)
    directory.mkdir(exist_ok=True)
    lock = directory / "running"
    lock.mkdir()  # One writer per realization, including on a Slurm array.
    try:
        # Establish the reference first so partial results can already be compared.
        for shape in reversed(GRIDS):
            key = label(shape)
            path = result_path(directory, task, shape)
            if path is not None:
                checked(path, shape, parent)
                print(f"Reused {key} from {path}", flush=True)
                continue
            attempt = len(list(directory.glob(key+"-*")))
            path = directory / f"{key}-{attempt:03d}"
            cmd = ["--case", "study", "--layout", "along", "--spacing-m", str(SPACING),
                   "--grid", *map(str, shape), "--out", str(path)]
            if "field" in task:
                cmd.extend(["--permeability", str(args.root / task["field"])])
            if args.ipvs:
                cmd.append("--ipvs")
            if args.exe:
                cmd.extend(["--exe", args.exe])
            if runner.main(cmd):
                raise RuntimeError(f"Task {index} failed at {key}. Inspect {path} before retrying")
            checked(path, shape, parent)
    finally:
        lock.rmdir()


def regions(t):
    row, col = runner.pump_cells(t.shape, "along", SPACING)[0]
    roi = t[row-8:row+72, col-32:col+32]
    if roi.shape != (80, 64):
        raise ValueError("Domain does not cover the fixed pump region")
    return {"common": t, "roi": roi, "axis": roi[8:, 32]}


def compare(t, reference):
    ref = crop(reference, t.shape)
    out = {}
    for name, delta in regions(t-ref).items():
        out[name+"_rmse_C"] = float(np.sqrt(np.mean(delta**2)))
        out[name+"_max_C"] = float(np.max(np.abs(delta)))
    for threshold, tag in ((0.5, "05"), (1., "10")):
        mask = t > BACKGROUND+threshold
        target = ref > BACKGROUND+threshold
        out[f"area_{tag}_m2"] = int(mask.sum())*CELL**2
        out[f"ref_area_{tag}_m2"] = int(target.sum())*CELL**2
        out[f"disagreement_{tag}_m2"] = int((mask != target).sum())*CELL**2
    return out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(path, title, t, ref, k):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    fig = Figure(figsize=(13, 5), layout="constrained")
    axes = fig.subplots(1, 4, sharex=True, sharey=True)
    row, col = runner.pump_cells(t.shape, "along", SPACING)[0]
    extent = np.array([-col-.5, t.shape[1]-col-.5, -row-.5, t.shape[0]-row-.5])*CELL
    limit = max(.001, float(np.max(np.abs(t-ref))))
    high = max(15.6, float(t.max()), float(ref.max()))
    layers = [
        (np.log10(k), "log₁₀ k (m²)", "viridis", *np.log10(BOUNDS)),
        (t, "Candidate (°C)", "coolwarm", BACKGROUND, high),
        (ref, "Reference crop (°C)", "coolwarm", BACKGROUND, high),
        (t-ref, "Candidate − reference (°C)", "RdBu_r", -limit, limit),
    ]
    for ax, (values, name, cmap, low, high) in zip(axes, layers):
        image = ax.imshow(values, origin="lower", extent=extent, interpolation="none",
                          vmin=low, vmax=high, cmap=cmap)
        ax.add_patch(Rectangle((-32.5*CELL, -8.5*CELL), 64*CELL, 80*CELL,
                               fill=False, edgecolor="black", linewidth=.9, linestyle="--"))
        ax.scatter([0, 0], [0, SPACING], color="white", edgecolor="black", s=18)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Cross-flow (m)")
        fig.colorbar(image, ax=ax, orientation="horizontal", pad=.06, shrink=.94)
    axes[0].set_ylabel("Downstream from first pump (m)")
    fig.suptitle(title)
    fig.savefig(path, dpi=150)


def summarize(rows, tasks, rmse_limit, max_limit):
    records = []
    for name in [*dict.fromkeys(task["scenario"] for task in tasks), "all"]:
        expected = sum(name in ("all", t["scenario"]) for t in tasks)
        for shape in GRIDS[:-1]:
            group = [r for r in rows if r["grid"] == label(shape) and name in ("all", r["scenario"])]
            passed = sum(r["roi_rmse_C"] < rmse_limit and r["roi_max_C"] < max_limit for r in group)
            decision = "incomplete" if len(group) < expected else "pass" if passed == expected else "fail"
            records.append(dict(scenario=name, grid=label(shape), expected=expected, compared=len(group),
                                passed=passed, decision=decision, rmse_limit_C=rmse_limit,
                                max_limit_C=max_limit,
                                worst_roi_rmse_C=max((r["roi_rmse_C"] for r in group), default=None),
                                worst_roi_max_C=max((r["roi_max_C"] for r in group), default=None)))
    return records


def report(args, tasks):
    if not 0 < args.rmse_limit < np.inf or not 0 < args.max_limit < np.inf:
        raise ValueError("Both temperature tolerances must be finite and positive")
    if args.plot:
        try:
            import matplotlib.figure
        except ImportError as exc:
            raise RuntimeError("Install matplotlib for --plot or omit this flag") from exc
    rows, timings, profiles = [], [], []
    dest = Path(tempfile.mkdtemp(dir=args.root, prefix="report-"))
    for index, task in enumerate(tasks):
        directory = args.root / "tasks" / str(index)
        if (directory / "running").exists():
            continue
        parent = parent_field(args.root, task)
        info = dict(task=index, scenario=task["scenario"], draw=task["draw"])
        reference = None
        for shape in reversed(GRIDS):
            path = result_path(directory, task, shape)
            if path is None:
                continue
            t, seconds = checked(path, shape, parent)
            item = dict(**info, grid=label(shape))
            timings.append(dict(**item, solver_s=seconds, path=str(path.resolve())))
            if shape == GRIDS[-1]:
                reference = t
            elif reference is not None:
                row = dict(**item, reference=label(GRIDS[-1]), **compare(t, reference))
                rows.append(row)
                print(f"{index:3d} {task['scenario']:12s} {label(shape)} ROI RMSE "
                      f"{row['roi_rmse_C']:.6f} max {row['roi_max_C']:.6f} C")
                if args.maps or args.plot:
                    ref = crop(reference, shape)
                    base = dest / f"task-{index}-{label(shape)}"
                if args.maps:
                    np.savez_compressed(base.with_suffix(".npz"),
                                        temperature_C=t, reference_C=ref, difference_C=t-ref,
                                        permeability_m2=crop(parent, shape))
                if args.plot:
                    title = (f"{task['scenario']} · draw {task['draw']} · {label(shape)} vs "
                             f"{label(GRIDS[-1])} · {YEARS} years · dashed box marks pump region")
                    plot_comparison(base.with_suffix(".png"), title, t, ref, crop(parent, shape))
            for offset, temp in enumerate(regions(t)["axis"]):
                profiles.append(dict(**item, downstream_m=offset*CELL, temperature_C=temp))
    summary = summarize(rows, tasks, args.rmse_limit, args.max_limit)
    for filename, records in (("comparisons", rows), ("runs", timings), ("profiles", profiles),
                              ("summary", summary)):
        if records:
            write_csv(dest / (filename+".csv"), records)
    for r in summary:
        if r["scenario"] == "all":
            print(f"{r['grid']} {r['decision']} ({r['compared']}/{r['expected']} compared, "
                  f"{r['passed']} passed)")
    print("Report:", dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    p = subs.add_parser("plan", help="Save all permeability fields without launching the solver")
    p.add_argument("--draws", type=int, default=10, help="Draws per heterogeneous scenario")
    p.add_argument("--seed", type=int, default=5080)
    p.add_argument("--short-m", type=float, default=25.)
    p.add_argument("--long-m", type=float, default=150.)
    p.add_argument("--reuse", nargs="+", type=Path, default=[], help="Verified homogeneous run directories")
    r = subs.add_parser("run", help="Run missing domains for one or more task IDs")
    r.add_argument("--task", nargs="+", type=int, required=True)
    r.add_argument("--ipvs", action="store_true")
    r.add_argument("--exe")
    s = subs.add_parser("report", help="Compare verified cases against the largest grid")
    s.add_argument("--maps", action="store_true", help="Include aligned field and signed difference arrays")
    s.add_argument("--plot", action="store_true", help="Render field comparisons as PNGs (matplotlib)")
    s.add_argument("--rmse-limit", type=float, default=0.05)
    s.add_argument("--max-limit", type=float, default=0.2)
    for sub in (p, r, s):
        sub.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        if args.action == "plan":
            plan(args)
            return 0
        data = read_json(args.root / "plan.json")
        if (data["grids_rc"] != [list(g) for g in GRIDS] or
                data["deck_sha256"] != hashlib.sha256(runner.render_deck(2, YEARS).encode()).hexdigest()):
            raise ValueError("Grids or simulation deck changed since planning")
        tasks = data["tasks"]
        if args.action == "report":
            report(args, tasks)
        else:
            if any(i < 0 or i >= len(tasks) for i in args.task):
                raise ValueError(f"Use task IDs 0..{len(tasks)-1}")
            for i in args.task:
                run_task(args, i, tasks[i])
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Domain study failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
