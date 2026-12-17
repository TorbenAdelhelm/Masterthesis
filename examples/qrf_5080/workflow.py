"""Input ensemble -> frozen LGCNN 5080 -> quantile regression forest -> PDF report and ZIP.

Run from the repository root on the compute machine, for example

    python examples/qrf_5080/workflow.py --n 300 --device auto --out run_output/qrf_5080

Model paths default to the repository layout used by the other 5080 studies
(models/LGCNN_step1_randomK, models/LGCNN_step3_randomK and
external/release25-repo/Heat-Plume-Prediction); relative paths
resolve against --asset-root (for example run_output/gaussian-assets).
Override single folders with --cnn1-dir, --cnn2-dir and --release25-repo.

The ensemble stage writes one ``ensemble/NNNN.npz`` per realization and skips
existing files, so an interrupted run continues where it stopped. The final
``<out>.zip`` contains the report, numerical results and the 80 x 64 window of
every realization; add ``--zip-fields`` to include the full fields as well.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pflotran_5080"))
sys.path.insert(0, str(HERE))
import domain_study as study  # noqa: E402
import run as runner  # noqa: E402

SHAPE = study.PARENT                      # 576 x 544 input cells, 5 m
OUTPUT_ORIGIN = 166                       # 5080 output crop in input coordinates
# Synthetic 5080 RUN_4: head gradient -0.003 along rows (147.06 Pa per 5 m cell),
# p(0,0) of the full 2560 grid 910258.625 Pa; the 576 x 544 parent starts at row 992.
PRESSURE_00_PA = 910258.625 - 147.06 * 992
GRADIENT_RC_PA_PER_M = [-147.06 / 5.0, 0.0]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def conditions():
    cells = runner.pump_cells(SHAPE, "along", study.SPACING)
    return dict(source="5080 synthetic RUN_4 pressure (head gradient -0.003 along rows), central 576x544 parent, "
                       "two pumps 100 m apart along the flow",
                pressure_at_00_pa=PRESSURE_00_PA, gradient_rc_pa_per_m=GRADIENT_RC_PA_PER_M,
                pump_cells_rc=[[int(r), int(c)] for r, c in cells])


def write_model_yaml(args, out):
    import yaml
    config = {"release25": {"repo": str(Path(args.release25_repo).resolve()),
                            "cnn1_dir": str(Path(args.cnn1_dir).resolve()),
                            "cnn2_dir": str(Path(args.cnn2_dir).resolve()),
                            "fixed_run_id": "TWO_PUMP", "device": args.device, "cell_size_m": 5.0,
                            "background_temperature": study.BACKGROUND, "random_k": True},
              # Output-grid QoI definitions are required by the loader; the analysis uses its own window.
              "qoi": {"receptors": [[132, 106]], "mean_anomaly_roi": [104, 184, 74, 138]},
              "streamlines": {"mode": "bounded", "method": "RK45", "max_nfev": 100000}}
    path = out / "model.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def check_assets(args):
    """Fail early with the expected layout instead of a traceback deep in the loader."""
    problems = []
    repo = Path(args.release25_repo)
    if not (repo / "code").is_dir() and not list(repo.glob("**/unetVariants.py")):
        problems.append(f"--release25-repo {repo.resolve()} does not contain the release25 code "
                        "(clone heat-plume-prediction, branch release25)")
    for flag, folder in (("--cnn1-dir", args.cnn1_dir), ("--cnn2-dir", args.cnn2_dir)):
        root = Path(folder)
        if not root.is_dir():
            problems.append(f"{flag} {root.resolve()} does not exist")
            continue
        for name in ("model.pt", "info.yaml", "HPS_options.yaml"):
            if not list(root.rglob(name)):
                problems.append(f"{flag}: {name} missing in {root.resolve()}")
    if problems:
        raise SystemExit("Missing model assets:\n  " + "\n  ".join(problems) +
                         "\nCopy the folders BEST_predict_v_v4 (Step 1) and BEST_predict_T_add_s_outer (Step 3) "
                         "of the 5080 release, each with model.pt, info.yaml and HPS_options.yaml, and pass their paths.")


def run_ensemble(args, out):
    from subsurface_uq.surrogates.frozen_temperature import load_frozen_temperature_model
    from subsurface_uq.surrogates.release25_runtime import _checkpoint
    folder = out / "ensemble"
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(n=args.n, scales_m=list(args.scales), seed_offset=args.seed_offset, mu=study.MU, sd=study.SD,
                    bounds=list(study.BOUNDS), shape=list(SHAPE), conditions=conditions(),
                    cnn1_model_sha256=sha256(_checkpoint(Path(args.cnn1_dir))),
                    cnn2_model_sha256=sha256(_checkpoint(Path(args.cnn2_dir))))
    meta_path = folder / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        keys = ("scales_m", "seed_offset", "mu", "sd", "bounds", "shape", "conditions",
                "cnn1_model_sha256", "cnn2_model_sha256")
        if any(old.get(k) != settings[k] for k in keys):
            raise ValueError(f"{folder} belongs to a different ensemble; choose a new --out")
    missing = [i for i in range(args.n) if not (folder / f"{i:04d}.npz").exists()]
    if missing:
        model = load_frozen_temperature_model(write_model_yaml(args, out), torch_threads=args.threads,
                                              reference_id="TWO_PUMP", operating_conditions=settings["conditions"],
                                              scenario_shape=SHAPE)
        settings["model_metadata"] = model.metadata
        meta_path.write_text(json.dumps(settings, indent=1, default=str), encoding="utf-8")
        started = time.perf_counter()
        for done, i in enumerate(missing, 1):
            k = study.permeability(tuple(args.scales), args.seed_offset + i)
            t = np.asarray(model.predict_temperature(k), dtype=np.float32)
            tmp = folder / f"{i:04d}.tmp.npz"
            np.savez(tmp, log10k=np.log10(k).astype(np.float32), T=t, seed=args.seed_offset + i)
            tmp.replace(folder / f"{i:04d}.npz")
            rate = (time.perf_counter() - started) / done
            print(f"realization {i:4d}  max T {t.max():6.2f} C  ({done}/{len(missing)}, "
                  f"{rate:.1f} s each, ~{rate*(len(missing)-done)/60:.0f} min left)", flush=True)
    print(f"Ensemble complete: {args.n} realizations in {folder}", flush=True)


def package(args, out):
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if not path.is_file() or path.suffix == ".zip":
                continue
            rel = path.relative_to(out)
            if rel.parts[0] == "ensemble" and path.suffix == ".npz" and not args.zip_fields:
                continue
            z.write(path, Path(out.name) / rel)
    print("Archive for download:", archive, flush=True)
    return archive


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Defaults follow docs/release25_darus.md and configs/frozen_temperature.random_k.by_reference.yaml.
    p.add_argument("--asset-root", type=Path, default=Path("."),
                   help="Folder holding models/ and external/ as in the other 5080 studies (default: repository root)")
    p.add_argument("--release25-repo", default="external/release25-repo/Heat-Plume-Prediction",
                   help="Heat-Plume-Prediction checkout, branch release25")
    p.add_argument("--cnn1-dir", default="models/LGCNN_step1_randomK", help="5080 Step 1 folder (BEST_predict_v_v4)")
    p.add_argument("--cnn2-dir", default="models/LGCNN_step3_randomK", help="5080 Step 3 folder (BEST_predict_T_add_s_outer)")
    p.add_argument("--out", type=Path, default=Path("run_output/qrf_5080"))
    p.add_argument("--n", type=int, default=300, help="Number of realizations")
    p.add_argument("--scales", type=float, nargs=2, default=[250., 250.], metavar=("ROW_M", "COL_M"),
                   help="Correlation lengths of the Gaussian log-permeability field")
    p.add_argument("--seed-offset", type=int, default=1000)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--threads", type=int, default=4, help="Torch and forest threads")
    p.add_argument("--stage", choices=["all", "ensemble", "analyze", "report"], default="all")
    p.add_argument("--zip-fields", action="store_true", help="Also put the full fields into the ZIP (~2.5 MB each)")
    args = p.parse_args(argv)
    for name in ("release25_repo", "cnn1_dir", "cnn2_dir"):
        value = Path(getattr(args, name))
        if not value.is_absolute():
            setattr(args, name, str(args.asset_root / value))
    if args.n < 1 or (args.stage in ("all", "analyze") and args.n < 50):
        raise SystemExit("--n must be at least 1, and at least 50 when the QRF analysis runs")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "ensemble"):
        check_assets(args)
        run_ensemble(args, out)
    if args.stage in ("all", "analyze"):
        import qrf_analysis
        qrf_analysis.analyze(out, threads=args.threads)
    if args.stage in ("all", "report"):
        import qrf_report
        qrf_report.build(out)
        (out / "environment.json").write_text(json.dumps(dict(
            python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
            command=sys.argv), indent=1), encoding="utf-8")
        package(args, out)


if __name__ == "__main__":
    main()
