"""Input ensemble -> frozen LGCNN 5080 -> quantile regression forest -> PDF report and ZIP.

Run from the repository root on the compute machine, for example

    python examples/qrf_5080/workflow.py --n 300 --device auto --out run_output/qrf_5080

Model paths default to the repository layout used by the other 5080 studies
(models/LGCNN_step1_randomK, models/LGCNN_step3_randomK and
external/release25-repo/Heat-Plume-Prediction); relative paths
resolve against --asset-root (for example run_output/gaussian-assets).
Override single folders with --cnn1-dir, --cnn2-dir and --release25-repo.

Input model: ``subsurface_uq.sampling.prior.PermeabilityPrior``. By default log10 K is
the truncated normal of the 5080 data over a Gaussian field with 250 m length. A YAML
parameter set (``--prior configs/priors/...yaml``) or the single options ``--kernel``,
``--scales``, ``--log10k-mean``, ``--log10k-sd`` and ``--log10k-bounds``/``--no-bounds``
select another prior; single options override the file.

The fields are drawn in one of two ways, recorded as ``input_origin`` in ``meta.json``:

* **Unconditional** (``--unconditional``, the same as ``--boreholes 0``): independent
  draws from the prior.
* **Conditional** (default): each unconditional draw is conditioned on borehole values by
  kriging the residual (``subsurface_uq.sampling.conditional_gaussian``). The values come
  from a file (``--boreholes-file``, JSON or CSV with row, col, log10k) or from
  ``--boreholes`` cells of one hidden "true" field of the same prior (seed
  ``--borehole-seed``) inside ``--borehole-region`` around the pumps. ``--truth-seed``
  changes the hidden field but keeps the positions, ``--borehole-cells`` sets the positions.

The ensemble stage also runs LGCNN on the central input field, the cell-wise median
permeability of the ensemble's law: ``ensemble/reference_kriging_mean_T.npy`` (conditional)
or ``ensemble/reference_prior_median_T.npy`` (unconditional, homogeneous K). The UQ report
compares it with the ensemble mean and median; E4 takes it as ``--reference-field``.

``--stage inputs`` only draws the permeability fields (``inputs/NNNN.npz``) and validates
them; it needs no LGCNN. The ensemble stage draws the same fields for the same options.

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
import csv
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
STEP3_GRID = "pooling-aligned"            # Step 3 input cropped to a multiple of 16, see docs/step3_grid_alignment.md
# Synthetic 5080 RUN_4: head gradient -0.003 along rows (147.06 Pa per 5 m cell),
# p(0,0) of the full 2560 grid 910258.625 Pa; the 576 x 544 parent starts at row 992.
PRESSURE_00_PA = 910258.625 - 147.06 * 992
GRADIENT_RC_PA_PER_M = [-147.06 / 5.0, 0.0]


def build_prior(args):
    """Prior from --prior and the single options, which override the file."""
    from subsurface_uq.sampling.prior import PermeabilityPrior
    prior = PermeabilityPrior() if args.prior is None else PermeabilityPrior.from_yaml(args.prior)
    changes = {name: value for name, value in (("kernel", args.kernel), ("scales_m", args.scales),
               ("mean_log10", args.log10k_mean), ("sd_log10", args.log10k_sd)) if value is not None}
    if args.no_bounds:
        changes["bounds_m2"] = None
    elif args.log10k_bounds is not None:
        changes["bounds_m2"] = tuple(10.0 ** v for v in args.log10k_bounds)
    return prior.with_updates(**changes)


def uses_domain_study_law(prior):
    """True for the law of domain_study.permeability, whose draws stay bit-identical to earlier ensembles."""
    return (prior.kernel == "gaussian" and prior.mean_log10 == study.MU and prior.sd_log10 == study.SD
            and prior.bounds_m2 == tuple(study.BOUNDS))


def read_boreholes(path):
    """Borehole cells and log10 k from JSON (as ensemble/boreholes.json) or CSV (row, col, log10k)."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        cells, values = data["cells_rc"], data["log10k"]
    else:
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows or not {"row", "col", "log10k"} <= set(rows[0]):
            raise ValueError(f"{path} needs the columns row, col, log10k and at least one borehole")
        cells, values = [[int(r["row"]), int(r["col"])] for r in rows], [float(r["log10k"]) for r in rows]
    if len(cells) != len(values) or not cells:
        raise ValueError(f"{path} needs one log10k value per borehole cell")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path} holds a log10k value that is not finite")
    return dict(source="file", file=path.name, cells_rc=[[int(v) for v in c] for c in cells],
                log10k=[float(v) for v in values])


def borehole_design(args, prior, draw):
    """Borehole cells and values: from --boreholes-file, from one hidden field of the same prior, or None."""
    if args.boreholes_file is not None:
        design = read_boreholes(args.boreholes_file)
        if prior.bounds_m2 is not None:
            lo, hi = np.log10(prior.bounds_m2)
            outside = [v for v in design["log10k"] if not lo < v < hi]
            if outside:
                raise ValueError(f"borehole log10k {outside} outside the prior bounds {lo:.3f} to {hi:.3f}; "
                                 "widen --log10k-bounds or use --no-bounds")
        return design
    if args.boreholes == 0:
        return None
    from subsurface_uq.sampling.boreholes import sample_borehole_observations
    truth_seed = args.borehole_seed if args.truth_seed is None else args.truth_seed
    truth = draw(truth_seed)
    if args.borehole_cells is not None:
        cells = np.asarray(args.borehole_cells, dtype=int).reshape(-1, 2)
        if np.any(cells < 0) or np.any(cells >= np.asarray(SHAPE)):
            raise ValueError(f"--borehole-cells must lie inside the {SHAPE[0]} x {SHAPE[1]} input grid")
        design = dict(truth_seed=truth_seed, cells_source="given")
    else:
        r0, r1, c0, c1 = args.borehole_region
        obs = sample_borehole_observations(truth[r0:r1, c0:c1], n_boreholes=args.boreholes, seed=args.borehole_seed,
                                           min_spacing_cells=args.borehole_spacing / study.CELL)
        cells = obs.indices + np.array([r0, c0])
        design = dict(truth_seed=truth_seed, region_rc=list(args.borehole_region), min_spacing_m=args.borehole_spacing)
        if truth_seed != args.borehole_seed:
            design["layout_seed"] = args.borehole_seed
    return dict(design, cells_rc=cells.astype(int).tolist(),
                log10k=[float(v) for v in np.log10(truth[cells[:, 0], cells[:, 1]])])


class InputEnsemble:
    """Permeability fields for one prior and borehole design; ``field(seed)`` returns k in m²."""

    def __init__(self, args):
        self.prior = build_prior(args)
        self._latent = self.prior.latent_sampler(SHAPE, study.CELL, workers=args.threads)
        self.design = borehole_design(args, self.prior, self.unconditional)
        self.conditioner = None
        if self.design is not None:
            from subsurface_uq.sampling.conditional_gaussian import KrigingConditioner
            self.conditioner = KrigingConditioner(
                SHAPE, study.CELL, self.prior.scales_m, np.asarray(self.design["cells_rc"]),
                self.prior.to_latent(10 ** np.asarray(self.design["log10k"])),
                correlation=None if self.prior.kernel == "gaussian" else self.prior.correlation)

    def unconditional(self, seed):
        if uses_domain_study_law(self.prior):
            return study.permeability(self.prior.scales_m, seed)
        return self.prior.to_permeability(self._latent(seed))

    def field(self, seed):
        """The latent draw of a seed is the same with and without conditioning."""
        if self.conditioner is None:
            return self.unconditional(seed)
        return self.prior.to_permeability(self.conditioner.condition(self._latent(seed)))

    def central_field(self):
        """Cell-wise median permeability: the transform of the latent mean (zero without boreholes)."""
        latent = np.zeros(SHAPE) if self.conditioner is None else self.conditioner.kriging_mean()
        return self.prior.to_permeability(latent)

    def settings(self, args):
        prior = self.prior
        return dict(n=args.n, kernel=prior.kernel, scales_m=list(prior.scales_m), seed_offset=args.seed_offset,
                    mu=prior.mean_log10, sd=prior.sd_log10,
                    bounds=None if prior.bounds_m2 is None else list(prior.bounds_m2), shape=list(SHAPE),
                    boreholes=self.design, prior=prior.describe(), input_origin=self.origin())

    def origin(self):
        from subsurface_uq.thesis.evaluation import input_origin
        return input_origin(self.design)


INPUT_KEYS = ("kernel", "scales_m", "seed_offset", "mu", "sd", "bounds", "shape", "boreholes")


def check_same_ensemble(folder, settings, keys):
    """Refuse to mix ensembles; older meta files lack the kernel (Gaussian) and the Step 3 grid (uncropped)."""
    path = folder / "meta.json"
    if path.exists():
        old = {"kernel": "gaussian", "step3_grid": "release25", **json.loads(path.read_text(encoding="utf-8"))}
        if any(old.get(k) != settings[k] for k in keys):
            if "step3_grid" in keys and old["step3_grid"] != settings["step3_grid"]:
                raise ValueError(f"{folder} was computed before the plume offset fix (Step 3 grid not divisible "
                                 "by 16); choose a new --out")
            raise ValueError(f"{folder} belongs to a different ensemble; choose a new --out")


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def draw_inputs(args, out):
    """Permeability fields only, without LGCNN."""
    folder = out / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    inputs = InputEnsemble(args)
    settings = inputs.settings(args)
    check_same_ensemble(folder, settings, INPUT_KEYS)
    (folder / "meta.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    print(f"Prior: {inputs.prior.describe()}\nInputs: {settings['input_origin']['description']}", flush=True)
    for i in range(args.n):
        path = folder / f"{i:04d}.npz"
        if not path.exists():
            k = inputs.field(args.seed_offset + i)
            save_npz(path, log10k=np.log10(k).astype(np.float32), seed=args.seed_offset + i)
    print(f"Inputs complete: {args.n} permeability fields in {folder}", flush=True)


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
    inputs = InputEnsemble(args)
    settings = dict(inputs.settings(args), conditions=conditions(), step3_grid=STEP3_GRID,
                    cnn1_model_sha256=sha256(_checkpoint(Path(args.cnn1_dir))),
                    cnn2_model_sha256=sha256(_checkpoint(Path(args.cnn2_dir))))
    meta_path = folder / "meta.json"
    check_same_ensemble(folder, settings, (*INPUT_KEYS, "conditions", "step3_grid", "cnn1_model_sha256", "cnn2_model_sha256"))
    print(f"Prior: {inputs.prior.describe()}\nInputs: {settings['input_origin']['description']}", flush=True)
    conditioner = inputs.conditioner
    if inputs.design is not None:
        (folder / "boreholes.json").write_text(json.dumps(inputs.design, indent=1), encoding="utf-8")
    reference_path = folder / ("reference_prior_median_T.npy" if conditioner is None
                               else "reference_kriging_mean_T.npy")
    missing = [i for i in range(args.n) if not (folder / f"{i:04d}.npz").exists()]
    if missing or not reference_path.exists():
        model = load_frozen_temperature_model(write_model_yaml(args, out), torch_threads=args.threads,
                                              reference_id="TWO_PUMP", operating_conditions=settings["conditions"],
                                              scenario_shape=SHAPE)
        settings["model_metadata"] = model.metadata
        settings["release25_commit"] = git_commit(args.release25_repo)
        meta_path.write_text(json.dumps(settings, indent=1, default=str), encoding="utf-8")
        if not reference_path.exists():
            k_central = inputs.central_field()
            np.save(reference_path, np.asarray(model.predict_temperature(k_central), dtype=np.float32))
            if conditioner is not None:
                np.save(folder / "kriging_mean_log10k.npy", np.log10(k_central).astype(np.float32))
                np.save(folder / "kriging_std_latent.npy", conditioner.kriging_std().astype(np.float32))
        started = time.perf_counter()
        for done, i in enumerate(missing, 1):
            k = inputs.field(args.seed_offset + i)
            t = np.asarray(model.predict_temperature(k), dtype=np.float32)
            save_npz(folder / f"{i:04d}.npz", log10k=np.log10(k).astype(np.float32), T=t, seed=args.seed_offset + i)
            rate = (time.perf_counter() - started) / done
            print(f"realization {i:4d}  max T {t.max():6.2f} C  ({done}/{len(missing)}, "
                  f"{rate:.1f} s each, ~{rate*(len(missing)-done)/60:.0f} min left)", flush=True)
    print(f"Ensemble complete: {args.n} realizations in {folder}", flush=True)


def validate_ensemble(args, out):
    """Thesis 11.1: boreholes, histogram and variogram of the stored fields on the latent scale (no LGCNN)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from subsurface_uq.sampling.ensemble_validation import feasible_far_factor, validate_latent_ensemble
    from subsurface_uq.sampling.prior import BOUNDS_5080, PermeabilityPrior
    only_inputs = args.stage == "inputs" or not (out / "ensemble").is_dir()
    folder = out / ("inputs" if only_inputs else "ensemble")
    files = sorted(folder.glob("[0-9][0-9][0-9][0-9].npz"))
    if len(files) < 2:
        raise SystemExit(f"{folder} holds fewer than two realizations; run --stage inputs or ensemble first")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8")) if (folder / "meta.json").exists() else {}
    prior = PermeabilityPrior.from_meta(meta) if meta else build_prior(args)
    design = meta.get("boreholes")
    files = files[: args.validation_fields]
    log10k = np.stack([np.load(f)["log10k"] for f in files]).astype(np.float64)
    latent = prior.to_latent(10 ** log10k).astype(np.float32)
    cells = np.zeros((0, 2), dtype=int) if not design else np.asarray(design["cells_rc"])
    obs = [] if not design else prior.to_latent(10 ** np.asarray(design["log10k"])).tolist()
    far = feasible_far_factor(latent.shape[1:], cells, cell_size_m=study.CELL, scales_m=prior.scales_m)
    report = validate_latent_ensemble(latent, cells, obs, cell_size_m=study.CELL, scales_m=prior.scales_m,
                                      far_factor=far, correlation=prior.correlation)
    lo, hi = np.log10(BOUNDS_5080)
    outside = float(np.mean((log10k < lo - 1e-6) | (log10k > hi + 1e-6)))
    report["prior"] = prior.describe()
    report["fraction_outside_5080_training_bounds"] = outside
    if outside > 0:
        print(f"Note: {100 * outside:.2f} % of the cells lie outside the permeability range of the 5080 training "
              "data; LGCNN extrapolates there.", flush=True)
    report["log10k"] = dict(mean=float(log10k.mean()), sd=float(log10k.std(ddof=1)), target_mu=prior.mean_log10,
                            target_sd=prior.sd_log10,
                            target_bounds_log10=None if prior.bounds_m2 is None else np.log10(prior.bounds_m2).tolist(),
                            files=[f.name for f in files])
    target = out / "validation"
    target.mkdir(exist_ok=True)
    (target / "sampling_validation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    lo, hi = prior.plot_range()
    axes[0].hist(log10k[:, ::4, ::4].ravel(), bins=60, range=(lo, hi), density=True, alpha=0.7, label="ensemble")
    grid = np.linspace(lo, hi, 300)
    axes[0].plot(grid, prior.marginal_pdf(grid), "k", label="target")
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
            if rel.parts[0] in ("ensemble", "inputs") and path.suffix == ".npz" and not args.zip_fields:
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
    p.add_argument("--prior", type=Path, default=None, help="YAML parameter set of the prior, see configs/priors/")
    p.add_argument("--kernel", choices=["gaussian", "matern32", "exponential", "perlin5080"], default=None,
                   help="Covariance kernel of the latent field (default gaussian; matern32 and exponential need GSTools)")
    p.add_argument("--scales", type=float, nargs=2, default=None, metavar=("ROW_M", "COL_M"),
                   help="Correlation lengths of the log-permeability field (default 250 250)")
    p.add_argument("--log10k-mean", type=float, default=None, help="Mean of the normal law of log10 k (k in m²)")
    p.add_argument("--log10k-sd", type=float, default=None, help="SD of the normal law of log10 k")
    p.add_argument("--log10k-bounds", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="Truncation bounds of log10 k (default: range of the 5080 data)")
    p.add_argument("--no-bounds", action="store_true", help="Lognormal k without truncation")
    p.add_argument("--seed-offset", type=int, default=1000)
    p.add_argument("--boreholes", type=int, default=4,
                   help="Synthetic boreholes to condition on (0 = unconditioned ensemble as before)")
    p.add_argument("--unconditional", action="store_true", help="Draw from the prior alone (same as --boreholes 0)")
    p.add_argument("--boreholes-file", type=Path, default=None,
                   help="Condition on these values: JSON like ensemble/boreholes.json, or CSV with row, col, log10k")
    p.add_argument("--borehole-seed", type=int, default=1, help="Seed of the borehole positions and, without --truth-seed, of the hidden true field")
    p.add_argument("--truth-seed", type=int, default=None,
                   help="Seed of the hidden true field alone: other borehole values at the same positions")
    p.add_argument("--borehole-cells", type=int, nargs="+", default=None, metavar="RC",
                   help="Borehole positions as row col row col ... on the input grid instead of random ones")
    p.add_argument("--borehole-region", type=int, nargs=4, default=[188, 388, 172, 372],
                   metavar=("R0", "R1", "C0", "C1"), help="Input-grid cells where boreholes may lie (1 km square around the pumps)")
    p.add_argument("--borehole-spacing", type=float, default=150.0, help="Minimum distance between boreholes in m")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--threads", type=int, default=4, help="Torch and forest threads")
    p.add_argument("--stage", choices=["all", "inputs", "ensemble", "validate", "analyze", "report"], default="all")
    p.add_argument("--validation-fields", type=int, default=100,
                   help="Realizations read by the sampling validation (thesis 11.1)")
    p.add_argument("--zip-fields", action="store_true", help="Also put the full fields into the ZIP (~2.5 MB each)")
    args = p.parse_args(argv)
    for name in ("release25_repo", "cnn1_dir", "cnn2_dir"):
        value = Path(getattr(args, name))
        if not value.is_absolute():
            setattr(args, name, str(args.asset_root / value))
    if args.no_bounds and args.log10k_bounds is not None:
        p.error("--no-bounds and --log10k-bounds exclude each other")
    if args.unconditional:
        if args.boreholes_file is not None:
            p.error("--unconditional and --boreholes-file exclude each other")
        args.boreholes = 0
    if args.borehole_cells is not None:
        if args.boreholes == 0 or args.boreholes_file is not None:
            p.error("--borehole-cells needs a hidden field: drop --unconditional, --boreholes 0 and --boreholes-file")
        if len(args.borehole_cells) % 2:
            p.error("--borehole-cells takes pairs of row and column")
    if args.n < 1 or (args.stage in ("all", "analyze") and args.n < 50):
        raise SystemExit("--n must be at least 1, and at least 50 when the QRF analysis runs")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "inputs":
        draw_inputs(args, out)
        validate_ensemble(args, out)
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
