"""Screen conditional KL dimensions with the frozen 5080. Never starts PFLOTRAN."""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from examples.pflotran_5080 import domain_study as domain
from subsurface_uq.pce.basis import evaluate_orthonormal_hermite, total_degree_indices
from subsurface_uq.sampling.bounded_kl import BoundedKL, LENGTH_M, NOISE_SD, BOUNDS

SHAPE = domain.PARENT
SIZE = 2560
PUMPS = domain.runner.pump_cells(SHAPE, "along", domain.SPACING)
CONFIG = ROOT/"configs/frozen_temperature.random_k.by_reference.yaml"


@dataclass(frozen=True)
class SiteGrid:
    """Keep the upstream margin fixed. Widen symmetrically in the registered map."""
    shape: tuple[int, int] = SHAPE

    def __post_init__(self):
        if (len(self.shape) != 2 or any(type(n) is not int or n % 32 for n in self.shape)
                or any(n < base for n, base in zip(self.shape, SHAPE))
                or any(start < 0 or start+n > SIZE for start, n in zip(self.origin, self.shape))):
            raise ValueError("Use multiples of 32 in 576..1568 rows and 544..2560 columns")

    @property
    def origin(self):
        return (SIZE-SHAPE[0])//2, (SIZE-self.shape[1])//2

    @property
    def pumps(self):
        offset = (self.shape[1]-SHAPE[1])//2
        return tuple((r, c+offset) for r, c in PUMPS)

    @property
    def output(self):
        return tuple(n-333 for n in self.shape)

    @property
    def output_pumps(self):
        return tuple((r-166, c-166) for r, c in self.pumps)

    @property
    def roi(self):
        r, c = self.output_pumps[0]
        return slice(r-8, r+72), slice(c-32, c+32)

    def window_in(self, outer):
        if any(n > m for n, m in zip(self.shape, outer.shape)):
            raise ValueError("Sampling grid must contain the entire inference grid")
        offset = self.origin[1] - outer.origin[1]
        return slice(0, self.shape[0]), slice(offset, offset+self.shape[1])


def site_data(manifest, grid=SiteGrid()):
    """Match the original registered RUN_4 well cells, including exterior wells."""
    wells = np.asarray(manifest["cells_rc"])
    obs = np.asarray(manifest["logs"], float)
    if (wells.shape != (55, 2) or wells.dtype.kind not in "iu" or obs.shape != (55,)
            or np.any(wells < 0) or np.any(wells >= SIZE) or len(np.unique(wells, axis=0)) != 55):
        raise ValueError("Expected 55 unique registered RUN_4 wells on the 2560 by 2560 grid")
    axes = [(np.arange(n) + start)*domain.CELL for n, start in zip(grid.shape, grid.origin)]
    return (*axes, wells*domain.CELL, obs)


def fit_site(manifest):
    return BoundedKL.fit(*site_data(manifest))


def aligned_roi(t, velocity_shape, grid=SiteGrid()):
    shape = np.array(grid.shape)
    v = np.array(velocity_shape)
    origin = (shape-v)//2 + (v-t.shape)//2
    if tuple(origin) != (166, 166) or grid.output != t.shape:
        raise ValueError(f"Unexpected 5080 temperature window {t.shape} at {origin}")
    roi = t[grid.roi]
    if roi.shape != (80, 64) or not np.isfinite(roi).all():
        raise ValueError("5080 does not cover the full pump region with finite temperatures")
    return roi.copy()


def frozen_predictor(assets, threads, *, device=None, full_output=False, grid=SiteGrid()):
    from subsurface_uq.surrogates.frozen_temperature import load_frozen_temperature_model
    from subsurface_uq.surrogates.release25_runtime import Release25FixedFields
    import torch

    model = load_frozen_temperature_model(
        CONFIG, asset_root=assets, reference_id="RUN_4", torch_threads=threads, inference_device=device,
        prepared_pki_dir=assets/"data/synthetic_release/prepared_temperature")
    # Keep only the prepared time-zero regional pressure, replace all pumps and k.
    p = model.surrogate.fixed_inputs.pressure.cpu().numpy()
    if (p.shape != (SIZE, SIZE) or not np.isfinite(p).all() or np.ptp(p, axis=1).max() > .2
            or not np.allclose(np.diff(p, axis=0), -147.07, atol=.2)):
        raise ValueError("Expected the 5080 time-zero regional pressure decreasing along rows")
    r, c = grid.origin
    p = np.ascontiguousarray(p[r:r+grid.shape[0], c:c+grid.shape[1]])
    hp = torch.ones(grid.shape)
    for cell in grid.pumps:
        hp[cell] = 2.
    model.surrogate.fixed_inputs = Release25FixedFields(hp, torch.from_numpy(p))

    def predict(k):
        t = model.surrogate.predict_temperature(k)
        roi = aligned_roi(t, model.surrogate.adapter.last_velocity_shape, grid)
        if full_output:
            if not np.isfinite(t).all():
                raise ValueError("Nonfinite 5080 prediction outside the original ROI")
            return t, model.normalization_diagnostics(k)
        return roi

    meta = model.metadata
    return predict, dict(files_sha256=meta["files_sha256"], device=meta["inference_device"],
                         normalization=model.normalization_bounds, pressure_sha256=domain.digest(p),
                         pressure_first_last_Pa=[float(p[0, 0]), float(p[-1, 0])])


def make_design(out, model, args):
    design = {}
    for split, seed in zip(("train", "validation"), np.random.SeedSequence(args.seed).spawn(2)):
        x, weights = model.sample(getattr(args, split), seed)
        design[split] = x, weights
        np.savez_compressed(out/f"{split}.npz", coordinates=x, weights=weights)
    model.save(out/"generator.npz")
    return design


def infer(out, model, design, dims, predict):
    """Cache one aligned ROI per draw and rank. Never silently reuse a different K."""
    store = out/"predictions"
    store.mkdir(exist_ok=True)
    for split in ("validation", "train"):
        x, _ = design[split]
        ranks = [model.dimension, *dims] if split == "validation" else [
            d for d in dims if math.comb(d+2, 2) < len(x)]
        for d in ranks:
            print(f"{split}  {d} modes  {len(x)} fields", flush=True)
            for i, xi in enumerate(x):
                path = store/f"{split}-{d}-{i}.npz"
                k = model.generate(xi[:d]).astype(np.float32)
                digest = domain.digest(k)
                if path.exists():
                    with np.load(path, allow_pickle=False) as rec:
                        if rec["sha256"].item() != digest:
                            raise ValueError(f"Cached input mismatch at {path}")
                    continue
                with (out/"inference.log").open("a", encoding="utf-8") as log:
                    with contextlib.redirect_stderr(log):
                        t = predict(k)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream, temperature_C=t, sha256=digest)
                tmp.replace(path)


def read_predictions(out, split, d, n):
    result = []
    for i in range(n):
        with np.load(out/"predictions"/f"{split}-{d}-{i}.npz", allow_pickle=False) as rec:
            t = rec["temperature_C"]
            if t.shape != (80, 64) or not np.isfinite(t).all():
                raise ValueError(f"Bad cached prediction {split}, rank {d}, draw {i}")
            result.append(t)
    return np.asarray(result, dtype=float)


def weighted_rmse(error, weights):
    return float(np.sqrt(weights @ np.mean(error.reshape(len(error), -1)**2, axis=1)))


def moments(t, weights):
    mu = np.einsum("i,ijk->jk", weights, t)
    return mu, np.einsum("i,ijk->jk", weights, (t-mu)**2)


def fit_hermite(x, t, weights, validation, degree=2):
    """Unweighted regression under the Gaussian proposal, posterior-weighted scoring."""
    indices = total_degree_indices(x.shape[1], degree)
    a = evaluate_orthonormal_hermite(x, indices)
    if len(a) <= len(indices):
        raise ValueError("Need more training samples than polynomial terms for cross-validation")
    y = t.reshape(len(t), -1)
    coef, _, rank, singular = np.linalg.lstsq(a, y, rcond=None)
    if rank != len(indices):
        raise ValueError("Rank-deficient Hermite design")
    # PRESS residuals give exact leave-one-out errors without refitting every cell.
    leverage = np.sum(np.linalg.qr(a, mode="reduced")[0]**2, axis=1)
    if np.max(leverage) >= 1.-1.e-10:
        raise ValueError("Unstable leave-one-out prediction. Increase --train")
    loo = (y-a@coef)/(1.-leverage[:, None])
    b = evaluate_orthonormal_hermite(validation, indices)
    fitted = (b@coef).reshape(len(b), *t.shape[1:])
    return (indices, coef.reshape(-1, *t.shape[1:]), fitted,
            float(singular[0]/singular[-1]), weighted_rmse(loo, weights))


def input_metrics(model, x, weights, dims):
    error = np.zeros(len(dims))
    for xi, w in zip(x, weights):
        ref = np.log10(model.generate(xi))
        for i, d in enumerate(dims):
            e = np.log10(model.generate(xi[:d]))-ref
            error[i] += w*np.mean(e*e)
    return [dict(modes=d, proposal_variance_fraction=model.eigenvalues[:d].sum()/model.eigenvalues.sum(),
                 proposal_tail_fraction=model.eigenvalues[d:].sum()/model.eigenvalues.sum(),
                 log10_k_rmse=np.sqrt(value), terms=math.comb(d+2, 2)) for d, value in zip(dims, error)]


def temperature_metrics(t, ref, weights):
    diff = t-ref
    m, v = moments(t, weights)
    m0, v0 = moments(ref, weights)
    out = dict(kl_rmse_C=weighted_rmse(diff, weights), max_abs_C=float(np.max(np.abs(diff))),
               mean_map_rmse_C=float(np.mean((m-m0)**2)**.5), mean_cell_variance_C2=float(v.mean()),
               reference_mean_cell_variance_C2=float(v0.mean()),
               variance_map_relative_l1=float(np.abs(v-v0).sum()/v0.sum()) if v0.sum() else None)
    for threshold, tag in ((.5, "05"), (1., "10")):
        a = t > domain.BACKGROUND+threshold
        b = ref > domain.BACKGROUND+threshold
        def area(mask):
            return float(weights@mask.sum(axis=(1, 2))*domain.CELL**2)
        out[f"area_{tag}_m2"] = area(a)
        out[f"reference_area_{tag}_m2"] = area(b)
        out[f"disagreement_{tag}_m2"] = area(a ^ b)
    return out


def report(out, model, design, dims, inputs_only):
    x, w = design["validation"]
    train, wt = design["train"]
    rows = input_metrics(model, x, w, dims)
    domain.write_csv(out/"inputs.csv", rows)
    if inputs_only:
        return
    ref = read_predictions(out, "validation", model.dimension, len(x))
    mean, var = moments(ref, w)
    diagnostics = dict(
        train_ess=float(1/(wt@wt)), validation_ess=float(1/(w@w)),
        validation_peak_weight=float(w.max()), reference_min_C=float(ref.min()),
        reference_max_C=float(ref.max()), below_background_fraction=float(
            w@np.mean(ref < domain.BACKGROUND, axis=(1, 2))))
    (out/"diagnostics.json").write_text(json.dumps(diagnostics, indent=2)+"\n")
    np.savez_compressed(out/"reference.npz", mean_C=mean, variance_C2=var)
    for row in rows:
        d = row["modes"]
        t = read_predictions(out, "validation", d, len(x))
        row.update(temperature_metrics(t, ref, w))
        mu, v = moments(t, w)
        np.savez_compressed(out/f"moments-{d}.npz", mean_C=mu, variance_C2=v)
        row.update(pce_status="insufficient_train", condition_number=None, loo_rmse_C=None,
                   pce_rmse_C=None, combined_rmse_C=None, linear_combined_rmse_C=None,
                   mean_baseline_rmse_C=None)
        if row["terms"] < len(train):
            tt = read_predictions(out, "train", d, len(train))
            indices, coef, pred, condition, loo = fit_hermite(train[:, :d], tt, wt, x[:, :d])
            _, _, linear, _, _ = fit_hermite(train[:, :d], tt, wt, x[:, :d], degree=1)
            mean_training, _ = moments(tt, wt)
            row.update(pce_status="fit", condition_number=condition, loo_rmse_C=loo,
                       pce_rmse_C=weighted_rmse(pred-t, w), combined_rmse_C=weighted_rmse(pred-ref, w),
                       linear_combined_rmse_C=weighted_rmse(linear-ref, w),
                       mean_baseline_rmse_C=weighted_rmse(mean_training-ref, w))
            np.savez_compressed(out/f"pce-{d}.npz", indices=indices, coefficients=coef,
                                validation_C=pred)
        print(f"{d:3d} modes   KL RMSE {row['kl_rmse_C']:.6g} C   PCE {row['pce_status']}")
    domain.write_csv(out/"summary.csv", rows)


def load_design(out, plan):
    model = BoundedKL.load(out/"generator.npz")
    design = {}
    seeds = np.random.SeedSequence(plan["seed"]).spawn(2)
    for split, seed in zip(("train", "validation"), seeds):
        with np.load(out/f"{split}.npz", allow_pickle=False) as rec:
            x, w = rec["coordinates"], rec["weights"]
        expected_x, expected_w = model.sample(plan[split], seed)
        if not np.array_equal(x, expected_x) or not np.allclose(w, expected_w, rtol=1e-10, atol=0):
            raise ValueError(f"Cached {split} design differs from the original seed or generator")
        design[split] = x, w
    return model, design


def run(args):
    out = args.out
    spec = out/"study.json"
    if args.report_only:
        if not spec.exists() or not (out/"model.json").exists():
            raise ValueError("Need a completed 5080 study for --report-only")
        plan = json.loads(spec.read_text())
        model, design = load_design(out, plan)
        report(out, model, design, plan["dimensions"], False)
        return
    assets = args.asset_root.resolve()
    wells = args.manifest or assets/"run_output/run_recovery/RUN_4/inputs/manifest.json"
    manifest = json.loads(wells.read_text(encoding="utf-8"))
    model = fit_site(manifest)
    dims = sorted(args.dimensions)
    if (args.train < 2 or args.validation < 2 or args.seed < 0 or args.threads < 1
            or len(set(dims)) != len(dims) or not 1 <= dims[0] <= dims[-1] < model.dimension):
        raise ValueError("Check sample counts, seed, threads and distinct positive KL dimensions")
    plan = dict(shape_rc=SHAPE, cell_m=domain.CELL, pumps_rc=PUMPS, years=domain.YEARS,
                background_C=domain.BACKGROUND, roi_rc=[80, 64], length_m=LENGTH_M,
                noise_sd_log10=NOISE_SD, bounds_m2=BOUNDS, wells=len(model.observed),
                below_bound=int(np.sum(10.**np.asarray(manifest["logs"]) < BOUNDS[0])),
                manifest_sha256=hashlib.sha256(wells.read_bytes()).hexdigest(),
                dimensions=dims, reference=model.dimension, seed=args.seed, train=args.train,
                validation=args.validation, numpy=np.__version__, threads=args.threads)
    out.mkdir(parents=True, exist_ok=True)
    if not spec.exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh output directory")
    if spec.exists():
        if json.loads(spec.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("Study settings changed. Use a fresh --out")
        model, design = load_design(out, plan)
    else:
        design = make_design(out, model, args)
        spec.write_text(json.dumps(plan, indent=2)+"\n")
    for split, (_, w) in design.items():
        print(f"{split} effective sample size {1/(w@w):.1f}/{len(w)}", flush=True)
    if not args.inputs_only:
        predict, info = frozen_predictor(assets, args.threads)
        record = out/"model.json"
        if record.exists() and json.loads(record.read_text()) != json.loads(json.dumps(info)):
            raise ValueError("Changed model or pressure. Use a fresh --out")
        record.write_text(json.dumps(info, indent=2)+"\n")
        infer(out, model, design, dims, predict)
    report(out, model, design, dims, args.inputs_only)
    print("Results", out.resolve())


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--asset-root", type=Path, default=ROOT)
    cli.add_argument("--manifest", type=Path, help="Registered RUN_4 well manifest")
    cli.add_argument("--out", type=Path, default=ROOT/"run_output/conditional_kl_5080")
    cli.add_argument("--train", type=int, default=256)
    cli.add_argument("--validation", type=int, default=64)
    cli.add_argument("--dimensions", nargs="+", type=int, default=[3, 5, 10, 20, 40])
    cli.add_argument("--seed", type=int, default=5080)
    cli.add_argument("--threads", type=int, default=4)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true", help="Prepare samples without 5080")
    mode.add_argument("--report-only", action="store_true", help="Use cached predictions")
    args = cli.parse_args(argv)
    with threadpool_limits(limits=max(1, args.threads)):
        run(args)


if __name__ == "__main__":
    main()
