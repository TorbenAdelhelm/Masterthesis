"""Input ensemble -> frozen LGCNN 5080 -> quantile regression forest -> PDF report and ZIP.

Run from the repository root on the compute machine, for example

    python examples/qrf_5080/workflow.py --n 300 --device auto --out run_output/qrf_5080

Model paths default to the repository layout used by the other 5080 studies
(models/LGCNN_step1_randomK, models/LGCNN_step3_randomK and
external/release25-repo/Heat-Plume-Prediction); relative paths
resolve against --asset-root (for example run_output/gaussian-assets).
Override single folders with --cnn1-dir, --cnn2-dir and --release25-repo.

Input model: log10 K is a truncated normal over a Gaussian field (250 m by default).
By default every realization is conditioned on synthetic boreholes: ``--boreholes``
cells are drawn from one hidden "true" field of the same prior (seed
``--borehole-seed``) inside ``--borehole-region`` around the pumps, and each
unconditional field is conditioned on them by kriging the residual
(``subsurface_uq.sampling.conditional_gaussian``). ``--boreholes 0`` reproduces the
earlier unconditioned ensemble. The ensemble stage also writes
``ensemble/boreholes.json`` and ``ensemble/reference_kriging_mean_T.npy`` (LGCNN on
the kriging-mean field), the reference for ``subsurface-uq-thesis run E4
--reference-field``.

``--stage validate`` (also run after the ensemble stage) checks the stored fields
against the input law without LGCNN (thesis 11.1): borehole values, histogram and
variogram on the latent scale, in ``validation/sampling_validation.{json,png}``.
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


def latent_to_permeability(z):
    """Truncated-normal log10 K from a standard normal latent field (as domain_study.permeability)."""
    from scipy.special import ndtr, ndtri
    lo, hi = ndtr((np.log10(study.BOUNDS) - study.MU) / study.SD)
    scores = ndtri(lo + (hi - lo) * ndtr(z))
    return np.clip(10 ** (study.MU + study.SD * scores), *study.BOUNDS)


def permeability_to_latent(k):
    """Inverse of latent_to_permeability, used to map borehole values to the latent scale."""
    from scipy.special import ndtr, ndtri
    lo, hi = ndtr((np.log10(study.BOUNDS) - study.MU) / study.SD)
    u = ndtr((np.log10(k) - study.MU) / study.SD)
    return ndtri(np.clip((u - lo) / (hi - lo), 1e-12, 1 - 1e-12))


def borehole_design(args):
    """Synthetic boreholes: cells of one hidden field drawn from the same prior, or None."""
    if args.boreholes == 0:
        return None
    from subsurface_uq.sampling.boreholes import sample_borehole_observations
    truth = study.permeability(tuple(args.scales), args.borehole_seed)
    r0, r1, c0, c1 = args.borehole_region
    obs = sample_borehole_observations(truth[r0:r1, c0:c1], n_boreholes=args.boreholes, seed=args.borehole_seed,
                                       min_spacing_cells=args.borehole_spacing / study.CELL)
    cells = obs.indices + np.array([r0, c0])
    return dict(truth_seed=args.borehole_seed, region_rc=list(args.borehole_region),
                min_spacing_m=args.borehole_spacing, cells_rc=cells.astype(int).tolist(),
                log10k=[float(v) for v in np.log10(truth[cells[:, 0], cells[:, 1]])])


def make_conditioner(args, design):
    from subsurface_uq.sampling.conditional_gaussian import KrigingConditioner
    cells = np.asarray(design["cells_rc"])
    return KrigingConditioner(SHAPE, study.CELL, tuple(args.scales), cells,
                              permeability_to_latent(10 ** np.asarray(design["log10k"])))


def realization(args, conditioner, seed):
    """One permeability field; the latent draw for a seed is the same with and without conditioning."""
    if conditioner is None:
        return study.permeability(tuple(args.scales), seed)
    z = study.gaussian(SHAPE, tuple(args.scales), np.random.default_rng(seed))
    return latent_to_permeability(conditioner.condition(z))


def git_commit(folder):
    """Commit of a git checkout (for the release25 code), or None."""
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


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
    design = borehole_design(args)
    settings = dict(n=args.n, scales_m=list(args.scales), seed_offset=args.seed_offset, mu=study.MU, sd=study.SD,
                    bounds=list(study.BOUNDS), shape=list(SHAPE), conditions=conditions(), boreholes=design,
                    cnn1_model_sha256=sha256(_checkpoint(Path(args.cnn1_dir))),
                    cnn2_model_sha256=sha256(_checkpoint(Path(args.cnn2_dir))))
    meta_path = folder / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        keys = ("scales_m", "seed_offset", "mu", "sd", "bounds", "shape", "conditions", "boreholes",
                "cnn1_model_sha256", "cnn2_model_sha256")
        if any(old.get(k) != settings[k] for k in keys):
            raise ValueError(f"{folder} belongs to a different ensemble; choose a new --out")
    conditioner = None if design is None else make_conditioner(args, design)
    if design is not None:
        (folder / "boreholes.json").write_text(json.dumps(design, indent=1), encoding="utf-8")
    reference_path = folder / "reference_kriging_mean_T.npy"
    missing = [i for i in range(args.n) if not (folder / f"{i:04d}.npz").exists()]
    if missing or (conditioner is not None and not reference_path.exists()):
        model = load_frozen_temperature_model(write_model_yaml(args, out), torch_threads=args.threads,
                                              reference_id="TWO_PUMP", operating_conditions=settings["conditions"],
                                              scenario_shape=SHAPE)
        settings["model_metadata"] = model.metadata
        settings["release25_commit"] = git_commit(args.release25_repo)
        meta_path.write_text(json.dumps(settings, indent=1, default=str), encoding="utf-8")
        if conditioner is not None and not reference_path.exists():
            k_mean = latent_to_permeability(conditioner.kriging_mean())
            np.save(reference_path, np.asarray(model.predict_temperature(k_mean), dtype=np.float32))
            np.save(folder / "kriging_mean_log10k.npy", np.log10(k_mean).astype(np.float32))
            np.save(folder / "kriging_std_latent.npy", conditioner.kriging_std().astype(np.float32))
        started = time.perf_counter()
        for done, i in enumerate(missing, 1):
            k = realization(args, conditioner, args.seed_offset + i)
            t = np.asarray(model.predict_temperature(k), dtype=np.float32)
            tmp = folder / f"{i:04d}.tmp.npz"
            np.savez(tmp, log10k=np.log10(k).astype(np.float32), T=t, seed=args.seed_offset + i)
            tmp.replace(folder / f"{i:04d}.npz")
            rate = (time.perf_counter() - started) / done
            print(f"realization {i:4d}  max T {t.max():6.2f} C  ({done}/{len(missing)}, "
                  f"{rate:.1f} s each, ~{rate*(len(missing)-done)/60:.0f} min left)", flush=True)
    print(f"Ensemble complete: {args.n} realizations in {folder}", flush=True)


def validate_ensemble(args, out):
    """Thesis 11.1: boreholes, histogram and variogram of the stored fields on the latent scale (no LGCNN)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats
    from subsurface_uq.sampling.ensemble_validation import validate_latent_ensemble
    folder = out / "ensemble"
    files = sorted(folder.glob("[0-9][0-9][0-9][0-9].npz"))
    if len(files) < 2:
        raise SystemExit(f"{folder} holds fewer than two realizations; run --stage ensemble first")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8")) if (folder / "meta.json").exists() else {}
    scales = tuple(meta.get("scales_m", args.scales))
    design = meta.get("boreholes")
    files = files[: args.validation_fields]
    log10k = np.stack([np.load(f)["log10k"] for f in files]).astype(np.float64)
    latent = permeability_to_latent(10 ** log10k).astype(np.float32)
    cells = np.zeros((0, 2), dtype=int) if not design else np.asarray(design["cells_rc"])
    obs = [] if not design else permeability_to_latent(10 ** np.asarray(design["log10k"])).tolist()
    report = validate_latent_ensemble(latent, cells, obs, cell_size_m=study.CELL, scales_m=scales)
    report["log10k"] = dict(mean=float(log10k.mean()), sd=float(log10k.std(ddof=1)), target_mu=study.MU,
                            target_sd=study.SD, target_bounds_log10=np.log10(study.BOUNDS).tolist(),
                            files=[f.name for f in files])
    target = out / "validation"
    target.mkdir(exist_ok=True)
    (target / "sampling_validation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    lo, hi = np.log10(study.BOUNDS)
    axes[0].hist(log10k[:, ::4, ::4].ravel(), bins=60, range=(lo, hi), density=True, alpha=0.7, label="ensemble")
    grid = np.linspace(lo, hi, 300)
    a, b = (lo - study.MU) / study.SD, (hi - study.MU) / study.SD
    axes[0].plot(grid, stats.truncnorm.pdf(grid, a, b, loc=study.MU, scale=study.SD), "k", label="target")
    axes[0].set(xlabel="log10 k [m²]", ylabel="density", title="Histogram (all cells)")
    axes[0].legend(frameon=False)
    vario = report["variogram"]
    for name, colour in (("rows", "tab:blue"), ("cols", "tab:orange")):
        axes[1].plot(vario["lag_m"], vario[name]["empirical"], color=colour, label=f"ensemble, {name}")
        axes[1].plot(vario["lag_m"], vario[name]["model"], color=colour, ls="--", label=f"model, {name}")
    axes[1].set(xlabel="lag [m]", ylabel="semivariance (latent)", title="Variogram (far from boreholes)")
    axes[1].legend(frameon=False, fontsize=7)
    if design:
        sd_map = latent.std(axis=0)
        im = axes[2].imshow(sd_map, cmap="viridis", vmin=0, vmax=1)
        axes[2].plot(cells[:, 1], cells[:, 0], "r+", ms=8)
        fig.colorbar(im, ax=axes[2], shrink=0.8, label="latent SD")
        axes[2].set_title(f"SD; boreholes max |residual| {report['boreholes']['max_abs_latent_residual']:.1e}")
    axes[2].axis("off")
    fig.tight_layout()
    fig.savefig(target / "sampling_validation.png", dpi=170)
    plt.close(fig)
    status = report.get("boreholes", {}).get("status", "no boreholes")
    print(f"Sampling validation ({len(files)} fields): boreholes {status}, KS {report['histogram']['ks_distance']:.3f}, "
          f"variogram max |dev| {vario['max_abs_deviation']:.3f} -> {target}", flush=True)
    return report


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
    p.add_argument("--boreholes", type=int, default=4,
                   help="Synthetic boreholes to condition on (0 = unconditioned ensemble as before)")
    p.add_argument("--borehole-seed", type=int, default=1, help="Seed of the hidden true field and borehole draw")
    p.add_argument("--borehole-region", type=int, nargs=4, default=[188, 388, 172, 372],
                   metavar=("R0", "R1", "C0", "C1"), help="Input-grid cells where boreholes may lie (1 km square around the pumps)")
    p.add_argument("--borehole-spacing", type=float, default=150.0, help="Minimum distance between boreholes in m")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--threads", type=int, default=4, help="Torch and forest threads")
    p.add_argument("--stage", choices=["all", "ensemble", "validate", "analyze", "report"], default="all")
    p.add_argument("--validation-fields", type=int, default=100,
                   help="Realizations read by the sampling validation (thesis 11.1)")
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
    if args.stage in ("all", "ensemble", "validate"):
        validate_ensemble(args, out)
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
