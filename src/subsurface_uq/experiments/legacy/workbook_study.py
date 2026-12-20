"""Native permeability and temperature pilot from measured well locations and conductivities alone."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits

from ..localized_scan import atomic_json, seed_for, taper_window
from .workbook_sites import write_table
from ...io import sha256_file
from ...sampling.munich_measurements import load_munich_hydraulic_conductivity_measurements
from ...sampling.workbook_prior import fit_wells, measurement_tiles, read_grid_manifest, site_observations
from ...sampling.conditional_density import condition_sample_batch
from ...sampling.controlled_fields import KnownMeanConditioner, physical_permeability
from ...sampling.gstools_reference import GSToolsReferenceFFTSampler
from ...surrogates.frozen_temperature import load_frozen_temperature_model
from ...validation.measurement_model import balanced_block_folds


def validate_wells(shape, indices, logs, local_rc, cell_m, seed, block_m, *, kernel="exponential", require_spatial=False):
    labels = balanced_block_folds(local_rc, size=block_m, folds=3, seed=seed)
    predicted = np.empty_like(logs)
    baseline = np.empty_like(logs)
    bic_predictions = np.empty_like(logs)
    fold_fits = []
    for fold in range(3):
        train = labels != fold
        fit = fit_wells(local_rc[train], logs[train], kernel=kernel, require_spatial=require_spatial)
        baseline[~train] = fit.mean
        predicted[~train] = fit.mean
        if fit.covariance is not None:
            system = KnownMeanConditioner(shape, fit.covariance, indices[train], mean_log10=fit.mean, cell_size_m=cell_m)
            predicted[~train], _ = system.moments(system.features(indices[~train]), logs[train])
        if fit.diagnostics["preferred_by_bic"] == "independent_cells":
            bic_predictions[~train] = fit.mean
        else:
            bic_predictions[~train] = predicted[~train]
        fold_fits.append(dict(mean_log10=fit.mean, sd_log10=fit.sd, selection=fit.diagnostics,
                              covariance=asdict(fit.covariance) if fit.covariance else None))
    return dict(block_m=block_m, folds=labels.tolist(), training_fits=fold_fits, predicted_log10=predicted.tolist(),
                bic_selected_predicted_log10=bic_predictions.tolist(),
                bic_selected_rmse_log10=float(np.sqrt(np.mean((bic_predictions - logs)**2))),
                rmse_log10=float(np.sqrt(np.mean((predicted - logs)**2))),
                training_mean_rmse_log10=float(np.sqrt(np.mean((baseline - logs)**2))))


def conditional_inputs(folder, shape, spacing, fit, indices, logs, seeds, workers):
    if fit.covariance is None:
        # The independent-cell candidate has no identifiable direction or range.
        fields = np.lib.format.open_memmap(folder / "permeability_samples.npy", mode="w+", dtype="float32",
                                            shape=(len(seeds)+1, *shape))
        fields[0] = physical_permeability(fit.mean)
        for j, seed in enumerate(seeds, 1):
            rng = np.random.default_rng(seed)
            fields[j] = physical_permeability(rng.normal(fit.mean, fit.sd, shape))
        fields[:, indices[:,0], indices[:,1]] = physical_permeability(logs)
        fields.flush()
        return fields, {"backend": "independent Gaussian cells, exact at observed cells"}
    system = KnownMeanConditioner(shape, fit.covariance, indices, mean_log10=fit.mean, cell_size_m=spacing)
    # A zero driver in slot zero yields the conditional log mean in physical units.
    sampler = GSToolsReferenceFFTSampler(replace(system.spec, sigma_R=1.), system.shape,
                                         cell_size_m=system.cell_size_m, workers=workers)
    drivers = np.lib.format.open_memmap(folder / "drivers.npy", mode="w+", dtype="float64",
                                        shape=(len(seeds) + 1, *system.shape))
    drivers[0] = 0.
    for j, seed in enumerate(seeds, 1):
        drivers[j] = sampler.sample_residual(seed)
    metadata = sampler.metadata
    metadata["spec"]["assumption_status"] = "correlation fitted to occupied workbook cells"
    metadata["spec"]["marginal"] = "unit Gaussian driving field for borehole-conditioned log10 permeability"
    del sampler
    count = len(logs)
    with threadpool_limits(limits=1, user_api="blas"):
        condition_sample_batch(system, logs, drivers, [count], {count: folder})
    del drivers
    (folder / "drivers.npy").unlink()
    return np.load(folder / "permeability_samples.npy", mmap_mode="r"), metadata


def input_variance(fields):
    result = np.empty(fields.shape[1:], dtype="float32")
    for start in range(0, len(result), 64):
        slab = slice(start, start + 64)
        result[slab] = np.var(np.log10(fields[:, slab, :].astype(float)), axis=0, ddof=1)
    return result


def regions(shape, grid):
    rows, cols = (np.linspace(0, size, grid + 1, dtype=int) for size in shape)
    if min(np.diff(rows).min(), np.diff(cols).min()) < 4:
        raise ValueError("Every patch needs at least four cells per axis")
    for i, (r0, r1) in enumerate(zip(rows, rows[1:])):
        for j, (c0, c1) in enumerate(zip(cols, cols[1:])):
            yield f"r{i}c{j}", tuple(map(int, (r0, r1, c0, c1)))


def sensitivity(model, fields, variance, sites, logs, folder, grid, levels, taper):
    base = fields[0]
    shape = base.shape
    support = []
    def predict(k):
        err = np.max(np.abs(np.log10(k[tuple(sites.T)].astype(float)) - logs))
        if err > 1e-5:
            raise ValueError("Perturbation changed a measured permeability")
        t = np.asarray(model.predict_temperature(k), dtype=float)
        if t.ndim != 2 or not np.all(np.isfinite(t)):
            raise ValueError("Expected a finite native temperature field")
        support.append(model.normalization_diagnostics(k))
        return t

    reference = predict(base)
    output_shape = reference.shape
    np.save(folder / "baseline_temperature_C.npy", reference.astype("float32"))
    rows = []
    draw_count = len(fields) - 1
    patches = [("whole", (0, shape[0], 0, shape[1])), *regions(shape, grid)]
    for key, bbox in patches:
        r0, r1, c0, c1 = bbox
        area = np.s_[r0:r1, c0:c1]
        whole = key == "whole"
        window = 1. if whole else taper_window((r1-r0, c1-c0), taper)
        unit_var = float(np.mean(variance[area] * window**2, dtype=float))
        center = np.log10(base[area].astype(float))
        for level in ([1.] if whole else levels):
            field = None if whole else base.copy()
            mean = np.zeros_like(reference)
            m2 = np.zeros_like(reference)
            regional_means = []
            for n, draw in enumerate(fields[1:], 1):
                if whole:
                    temperature = predict(draw)
                else:
                    delta = np.log10(draw[area].astype(float)) - center
                    field[area] = physical_permeability(center + np.sqrt(level) * window * delta)
                    temperature = predict(field)
                if temperature.shape != output_shape:
                    raise ValueError("Temperature crop changed between draws")
                change = temperature - reference
                regional_means.append(float(change.mean()))
                difference = change - mean
                mean += difference / n
                m2 += difference * (change - mean)
            v = m2 / (draw_count - 1)
            keyfile = f"{key}-level-{level}.npz"
            np.savez_compressed(folder / keyfile, variance_C2=v.astype("float32"),
                                mean_change_C=mean.astype("float32"), crop_mean_changes_C=regional_means)
            rows.append(dict(region=key, row_start=r0, row_stop=r1, column_start=c0, column_stop=c1,
                             variance_multiplier=level, input_mean_cell_variance_log10=unit_var * level,
                             output_mean_cell_variance_C2=float(v.mean()),
                             variance_of_output_mean_C2=float(np.var(regional_means, ddof=1)), maps=keyfile))
        print(f"  finished {key}", flush=True)
    return rows, dict(model_evaluations=len(support), output_shape=list(output_shape),
                      normalization_per_evaluation=support)


def run_case(args, data, qc, name, grid, destination):
    shape = tuple(grid["shape"])
    indices, logs, local_rc, excel_rows, cell_m = site_observations(data, grid)
    with threadpool_limits(limits=1, user_api="blas"):
        fit = fit_wells(local_rc, logs, kernel=args.kernel, require_spatial=args.require_spatial)
        cv = validate_wells(shape, indices, logs, local_rc, cell_m, seed_for(args.seed, "holdout", name), args.block_m,
                            kernel=args.kernel, require_spatial=args.require_spatial)
    seeds = [seed_for(args.seed, "workbook-field", name, i) for i in range(args.draws)]
    model = None
    status = "permeability_only"
    if name in args.conditions and not args.input_only:
        if cell_m != 5.:
            raise ValueError("Frozen temperature model requires 5 m cells")
        model = load_frozen_temperature_model(args.model_config, asset_root=args.root, torch_threads=args.workers,
                          reference_id=name, scenario_shape=shape, operating_conditions=args.conditions[name])
        status = "temperature_evaluated"
    settings = dict(schema=2, run=name, kernel=args.kernel, require_spatial=args.require_spatial, workbook_sha256=args.workbook_digest, seed=args.seed, draws=args.draws,
                    grid=args.grid, taper=args.taper, levels=args.levels, holdout_block_m=args.block_m,
                    site_geometry=grid, geometry_manifest_sha256=args.geometry_digest,
                    implementation_sha256=sha256_file(Path(__file__)),
                    fitting_code_sha256=sha256_file(Path(__file__).parents[2]/"sampling"/"workbook_prior.py"),
                    workers=args.workers, save_draws=args.save_draws, status=status, model=model.metadata if model else None)
    if destination.exists():
        saved = json.loads((destination / "result.json").read_text())
        if saved["settings"] != settings:
            raise ValueError(f"Different settings or inputs at {destination}. Choose a fresh output directory.")
        for path, digest in saved["outputs_sha256"].items():
            if sha256_file(destination / path) != digest:
                raise ValueError(f"Changed output in {destination}: {path}")
        return saved
    # Publish a RUN only after both numerical checks and the requested model calls succeed.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "result"
        stage.mkdir()
        print(f"{name}: generating {len(seeds)} native draws for {len(logs)} measured cells", flush=True)
        fields, sampler = conditional_inputs(scratch, shape, cell_m, fit, indices, logs, seeds, args.workers)
        try:
            differences = np.log10(fields[:, indices[:, 0], indices[:, 1]].astype(float)) - logs
            error = float(np.max(np.abs(differences)))
            if error > 1e-5:
                raise ArithmeticError("Conditioned field misses a measured reading")
            np.save(stage / "conditional_median_permeability_m2.npy", fields[0])
            if args.save_draws:
                np.save(stage / "conditional_draws_m2.npy", fields[1:])
            variance = input_variance(fields[1:])
            np.save(stage / "conditional_variance_log10.npy", variance)
            rows, temperature = [], None
            if model is not None:
                rows, temperature = sensitivity(model, fields, variance, indices, logs, stage, args.grid,
                                                args.levels, args.taper)
                write_table(stage / "sensitivity.csv", rows[0].keys(), rows)
            law = dict(mean_log10_k=fit.mean, sd_log10_k=fit.sd, variance_log10_k=fit.sd**2,
                       covariance=asdict(fit.covariance) if fit.covariance else {"family": "independent_cells"},
                       fit_selection=fit.diagnostics, indices_rc=indices.tolist(), observed_log10_k=logs.tolist(),
                       excel_rows=excel_rows, measured_local_rc_m=local_rc.tolist(), blocked_holdout=cv)
            result = dict(settings=settings, eligible_cells=len(logs), native_shape=list(shape), cell_m=cell_m,
                          measured_law=law, seeds=seeds, sampler=sampler, workbook_sha256=args.workbook_digest,
                          workbook_qc=qc, interpolated_map_used=False, permeability_conversion="K_h [m/s] / 7.5e6",
                          max_well_error_log10=error, mean_conditional_cell_variance_log10=float(variance.mean(dtype=float)),
                          sensitivity=rows, temperature=temperature,
                          outputs_sha256={p.name: sha256_file(p) for p in sorted(stage.iterdir())})
            atomic_json(stage / "result.json", result)
        finally:
            fields._mmap.close()
        stage.rename(destination)
        return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd(), help="Repository and asset root")
    cli.add_argument("--workbook", type=Path, required=True, help="Original Munich conductivity workbook (.xlsx)")
    cli.add_argument("--site-grids", type=Path, help="Independent projected grid geometry JSON, including source")
    cli.add_argument("--site-count", type=int, default=5, help="Maximum number of disjoint workbook-selected sites")
    cli.add_argument("--domain-size-m", type=float, default=12800.)
    cli.add_argument("--cell-m", type=float, default=5.)
    cli.add_argument("--operating-conditions", type=Path, help="Independent prescribed pressure and heat pumps by site, for temperature")

    cli.add_argument("--model-config", type=Path)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--runs", nargs="+", help="Default: every selected site. Historical RUNs require independent geometry.")
    cli.add_argument("--draws", type=int, default=4)
    cli.add_argument("--save-draws", action="store_true", help="Keep the full sampled permeability ensemble in m²")
    cli.add_argument("--kernel", choices=("exponential", "gaussian"), default="exponential",
                     help="Correlation family fitted to the well pairs and used for conditional draws")
    cli.add_argument("--require-spatial", action="store_true",
                     help="Use the best eligible spatial fit even when BIC prefers independent cells")
    cli.add_argument("--seed", type=int, default=20261201)
    cli.add_argument("--grid", type=int, default=2, help="Number of patches per native axis")
    cli.add_argument("--levels", nargs="+", type=float, default=[1.], help="Positive patch variance multipliers")
    cli.add_argument("--taper", type=float, default=.15, help="Fraction of each patch edge used for taper")
    cli.add_argument("--block-m", type=float, default=2000., help="Side of holdout blocks in metres")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--input-only", action="store_true", help="Skip all temperature evaluations")
    args = cli.parse_args(argv)
    args.root = args.root.resolve()
    args.model_config = args.model_config or args.root / "configs/frozen_temperature.by_reference.auto.example.yaml"
    args.output_dir = args.output_dir.resolve()
    if (args.draws < 2 or args.grid < 1 or args.workers < 1 or args.seed < 0 or not 0 <= args.taper <= .5
            or not np.isfinite(args.block_m) or args.block_m <= 0 or len(set(args.levels)) != len(args.levels)
            or any(not np.isfinite(a) or a <= 0 for a in args.levels)):
        cli.error("Use >=2 draws, positive workers/grid/block size/levels, unique levels, seed >=0 and taper in [0,.5]")
    args.levels = sorted(args.levels)
    args.workbook_digest = sha256_file(args.workbook)
    data, qc = load_munich_hydraulic_conductivity_measurements(args.workbook)
    if args.site_grids:
        inventory = read_grid_manifest(json.loads(args.site_grids.read_text(encoding="utf-8-sig")))
        args.geometry_digest = sha256_file(args.site_grids)
    else:
        inventory = measurement_tiles(data.coordinates_xy_m, args.domain_size_m, args.cell_m, args.site_count)
        args.geometry_digest = None
    names = args.runs or list(inventory)
    if not names or len(set(names)) != len(names) or not set(names) <= inventory.keys():
        cli.error(f"Choose sites from {list(inventory)}. Historical RUNs need independent surveyed grid geometry via --site-grids.")
    args.conditions = json.loads(args.operating_conditions.read_text(encoding="utf-8-sig")) if args.operating_conditions else {}
    if not isinstance(args.conditions, dict) or set(args.conditions) - inventory.keys():
        cli.error("Operating conditions must be keyed by known site IDs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / ".study.lock"), timeout=0):
        summaries = []
        selection = dict(schema=2, runs=names, workbook_sha256=args.workbook_digest, sites={n:inventory[n] for n in names})
        selection_file = args.output_dir / "selection.json"
        if selection_file.exists() and json.loads(selection_file.read_text()) != selection:
            cli.error("Output directory belongs to a different site selection, geometry or workbook")
        atomic_json(selection_file, selection)
        for name in names:
            result = run_case(args, data, qc, name, inventory[name], args.output_dir / name)
            fit, t = result["measured_law"], result["temperature"]
            rank_level = max(args.levels)
            patches = [r for r in result["sensitivity"] if r["region"] != "whole" and r["variance_multiplier"] == rank_level]
            best = max(patches, key=lambda r: r["output_mean_cell_variance_C2"]) if patches else None
            summaries.append(dict(run=name, status=result["settings"]["status"], cells=result["eligible_cells"],
                                  mean_log10_k=fit["mean_log10_k"], sd_log10_k=fit["sd_log10_k"],
                                  kernel=args.kernel, correlation_model=fit["fit_selection"]["selected"],
                                  preferred_by_bic=fit["fit_selection"]["preferred_by_bic"],
                                  bic_selected_holdout_rmse_log10=fit["blocked_holdout"]["bic_selected_rmse_log10"],
                                  holdout_rmse_log10=fit["blocked_holdout"]["rmse_log10"],
                                  holdout_mean_only_rmse_log10=fit["blocked_holdout"]["training_mean_rmse_log10"],
                                  input_mean_cell_variance_log10=result["mean_conditional_cell_variance_log10"],
                                  model_calls=t["model_evaluations"] if t else 0,
                                  full_output_mean_cell_variance_C2=result["sensitivity"][0]["output_mean_cell_variance_C2"] if t else None,
                                  rank_at_multiplier=rank_level if best else None, leading_patch=best["region"] if best else None,
                                  leading_patch_mean_cell_variance_C2=best["output_mean_cell_variance_C2"] if best else None))
        tmp = args.output_dir / "summary.partial"
        write_table(tmp, summaries[0].keys(), summaries)
        tmp.replace(args.output_dir / "summary.csv")
    print(args.output_dir / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
