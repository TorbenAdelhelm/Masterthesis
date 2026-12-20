"""Fit and spatially validate a latent Gaussian field plus a borehole observation residual."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import numpy as np
from filelock import FileLock
from scipy.linalg import cho_solve
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from ..localized_scan import atomic_json, seed_for
from ...io import sha256_file
from ...sampling.borehole_residual import BoreholeLaw, fit_residual_law
from ...sampling.controlled_fields import physical_permeability
from ...sampling.gstools_reference import GSToolsReferenceFFTSampler, GSToolsReferenceSpec


def exact_law(mean, sd, spec):
    return BoreholeLaw(mean, sd, replace(GSToolsReferenceSpec(**spec), sigma_R=1.), 0.)


def validate(source):
    measured = source["measured_law"]
    cv = measured["blocked_holdout"]
    folds = np.array(cv["folds"])
    coords = np.array(measured["measured_local_rc_m"])
    cells = np.array(measured["indices_rc"]) * source["cell_m"]
    logs = np.array(measured["observed_log10_k"])
    predictions = {arm:np.empty((len(logs), 2)) for arm in ("exact", "residual")}
    fits = []
    for fold, saved in enumerate(cv["training_fits"]):
        train = folds != fold
        exact = exact_law(saved["mean_log10"], saved["sd_log10"], saved["covariance"])
        estimated, info = fit_residual_law(coords[train], logs[train], exact, saved["selection"])
        fits.append(dict(fold=fold, residual_law=estimated.metadata(), selection=info))
        for arm, law in [("exact",exact), ("residual",estimated)]:
            mu, var = law.predict_readings(cells[~train], cells[train], logs[train])
            predictions[arm][~train] = np.column_stack((mu, np.sqrt(var)))
    np.testing.assert_allclose(predictions["exact"][:,0], cv["predicted_log10"], atol=1e-8, rtol=0.)
    scores = {}
    for arm, prediction in predictions.items():
        mu, sd = prediction.T
        error = mu - logs
        half_width = ndtri(.95) * sd
        scores[arm] = dict(rmse_log10=float(np.sqrt(np.mean(error**2))),
                           covered_90=int(np.sum(abs(error) <= half_width)),
                           mean_interval_width_log10=float(2 * half_width.mean()),
                           predicted_log10=mu.tolist(), predictive_sd_log10=sd.tolist())
    return dict(block_m=cv["block_m"], folds=folds.tolist(), training_fits=fits, scores=scores)


def generate(folder, shape, spacing, law, wells, readings, seeds, workers, *, sampler_factory=GSToolsReferenceFFTSampler):
    positions = wells * spacing
    median = np.lib.format.open_memmap(folder/"conditional_median_permeability_m2.npy", mode="w+",
                                       dtype="float32", shape=shape)
    draws = np.lib.format.open_memmap(folder/"conditional_draws_m2.npy", mode="w+",
                                      dtype="float32", shape=(len(seeds), *shape))
    if law.latent_sd == 0.:
        median[:] = draws[:] = physical_permeability(law.mean)
        return dict(backend="constant spatial field at unit unresolved fraction")
    sampler = sampler_factory(law.correlation, shape, cell_size_m=spacing, workers=workers)
    metadata = dict(sampler.metadata)
    metadata["spec"] = dict(metadata["spec"], assumption_status="Borehole-fitted spatial correlation",
                            marginal="unit Gaussian driver for the resolved log10 permeability")
    innovations = np.tile((readings-law.mean)[:,None], (1, len(seeds)+1))
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        drivers = np.lib.format.open_memmap(Path(temp)/"drivers.npy", mode="w+", dtype="float64",
                                            shape=(len(seeds), *shape))
        for j, seed in enumerate(seeds):
            drivers[j] = sampler.sample_residual(seed)
            noise = np.random.default_rng(seed_for(seed, "borehole-observation-noise")).normal(
                scale=law.residual_sd, size=len(readings))
            innovations[:,j+1] -= law.latent_sd*drivers[j][tuple(wells.T)] + noise
        del sampler
        coefficients = cho_solve((law.factor(positions), True), innovations)
        count = np.prod(shape)
        for start in range(0, count, 8192):
            end = min(start+8192,count)
            queries = np.column_stack(np.unravel_index(np.arange(start,end),shape)) * spacing
            increments = law.cross(queries, positions) @ coefficients
            median.reshape(-1)[start:end] = physical_permeability(law.mean + increments[:,0])
            latent = law.mean + law.latent_sd*drivers.reshape(len(seeds),-1)[:,start:end] + increments[:,1:].T
            draws.reshape(len(seeds),-1)[:,start:end] = physical_permeability(latent)
        del drivers
    median.flush()
    draws.flush()
    return metadata


def run_site(site, dest, workers):
    parent = json.loads((site/"result.json").read_text())
    settings = parent["settings"]
    if (parent.get("interpolated_map_used") is not False or settings["kernel"] != "gaussian" or
            not settings["require_spatial"] or len(set(parent["seeds"])) < 2):
        raise ValueError(f"Expected a measured-only spatial Gaussian ensemble at {site}")
    origin = sha256_file(site/"result.json")
    implementation = {p.name:sha256_file(p) for p in (Path(__file__), Path(__file__).parents[2]/"sampling/borehole_residual.py")}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest)+".lock"), threadpool_limits(limits=1, user_api="blas"):
        if dest.exists():
            result = json.loads((dest/"result.json").read_text())
            if (result["parent_sha256"] != origin or result["implementation"] != implementation or
                    any(sha256_file(dest/f) != h for f,h in result["outputs_sha256"].items())):
                raise ValueError(f"Changed source or output for {dest}")
            return
        measured = parent["measured_law"]
        exact = exact_law(measured["mean_log10_k"], measured["sd_log10_k"], measured["covariance"])
        logs = np.asarray(measured["observed_log10_k"])
        wells = np.asarray(measured["indices_rc"])
        fitted, selection = fit_residual_law(np.asarray(measured["measured_local_rc_m"]), logs, exact,
                                              measured["fit_selection"])
        print(f"{site.name} residual variance fraction {fitted.residual_fraction:.4f}; scoring folds", flush=True)
        validation = validate(parent)
        shape = tuple(parent["native_shape"])
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)/"stage"
            stage.mkdir()
            print(f"{site.name} generating latent fields", flush=True)
            sampler = generate(stage, shape, parent["cell_m"], fitted, wells, logs, parent["seeds"], workers)
            fields = np.load(stage/"conditional_draws_m2.npy", mmap_mode="r")
            rms = float(np.sqrt(np.mean((np.log10(fields[:,wells[:,0],wells[:,1]].astype(float))-logs)**2)))
            del fields
            result = dict(arm="residual", site=site.name, native_shape=list(shape), cell_m=parent["cell_m"],
                          interpolated_map_used=False, workbook_sha256=parent["workbook_sha256"], parent_sha256=origin,
                          seeds=parent["seeds"], implementation=implementation, measured_cells=len(logs),
                          latent_draws_well_rmse_log10=rms, law=fitted.metadata(), selection=selection,
                          blocked_holdout=validation, sampler=sampler,
                          outputs_sha256={f.name:sha256_file(f) for f in stage.glob("*.npy")})
            atomic_json(stage/"result.json", result)
            stage.rename(dest)
            print(f"{site.name} permeability complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sites", nargs="+", default=[f"SITE_{i}" for i in range(1,6)])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for name in args.sites:
        run_site(args.input/name, args.out/name, args.workers)


if __name__ == "__main__":
    main()
