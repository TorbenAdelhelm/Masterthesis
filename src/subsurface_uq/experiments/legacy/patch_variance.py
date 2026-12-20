"""Paired patch-variance sweeps for a frozen native LGCNN and conditional input law."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import sys

from filelock import FileLock
import numpy as np
from scipy.linalg import cho_solve
from threadpoolctl import threadpool_limits

from .. import localized_scan as scan
from ..goal_oriented_conditioning import condition_base, verify_model_context
from ...sampling.controlled_fields import KnownMeanConditioner, physical_permeability
from ...sampling.gstools_reference import GSToolsReferenceFFTSampler, GSToolsReferenceSpec
from ...surrogates.frozen_temperature import load_frozen_temperature_model
from ...visualization.spatial_explorer import selection_geometry
from ...visualization.spatial_region import GridGeometry
from ...visualization.study_dashboard import digest


def make_experiment(base, levels=None, patch_ids=None, draws=None, backgrounds=None):
    options = base["scan"]
    levels = [0.25, 0.5, 1.0] if levels is None else list(levels)
    if any(isinstance(a, bool) or not isinstance(a, (int, float))
           or not np.isfinite(a) or a < 0 for a in levels):
        raise ValueError("Variance multipliers must be finite nonnegative numbers")
    positive = sorted(float(a) for a in levels if a > 0)
    if len(set(levels)) != len(levels) or len(positive) < 2:
        raise ValueError("Supply distinct levels including at least two positive variance multipliers")
    inventory = [p["id"] for p in options["patches"]]
    ids = inventory if patch_ids is None else list(patch_ids)
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(inventory):
        raise ValueError(f"Choose distinct patch IDs from {inventory}")
    n = options["draws"] if draws is None else draws
    b = options["backgrounds"] if backgrounds is None else backgrounds
    if type(n) is not int or not 8 <= n <= 256 or type(b) is not int or not 1 <= b <= 3:
        raise ValueError("Use 8–256 common draws and 1–3 fixed backgrounds")
    return dict(schema="patch-variance-plan-v1", source_plan=base, patch_ids=ids,
                variance_levels=[0.0, *positive], draws=n, backgrounds=b,
                model_evaluations=b * (1 + len(ids) * n * len(positive)))


def save_arrays(path, **arrays):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(path)


def tapered_residuals(system, prior, patches, windows):
    """Restrict the exact Matheron residual to selected native patch interiors."""
    prior = np.asarray(prior, dtype=float)
    if prior.shape != system.shape or not np.isfinite(prior).all():
        raise ValueError("Expected one finite native Gaussian driver")
    observed = system.indices
    if len(observed):
        coefficients = cho_solve((system.cholesky, True), prior[tuple(observed.T)])
    fields = {}
    for patch in patches:
        r0, r1, c0, c1 = patch["bbox"]
        block = prior[r0:r1, c0:c1].copy()
        if len(observed):
            flat = block.ravel()
            for start in range(0, flat.size, 8192):
                stop = min(start + 8192, flat.size)
                rows, cols = np.unravel_index(np.arange(start, stop), block.shape)
                queries = np.column_stack((rows + r0, cols + c0))
                flat[start:stop] -= system.cross_correlation(queries) @ coefficients
            interior = observed[(observed[:, 0] >= r0) & (observed[:, 0] < r1)
                                & (observed[:, 1] >= c0) & (observed[:, 1] < c1)]
            block[interior[:, 0] - r0, interior[:, 1] - c0] = 0.
        key = patch["id"]
        fields[key] = system.spec.sigma_R * windows[key] * block
    return fields


def prepare_inputs(folder, base, patches, draws, system, readings, sample_prior):
    mean = condition_base(system, readings, np.zeros(system.shape))
    known = tuple(system.indices.T)
    mean[known] = readings
    seed = base["scan"]["seed"]
    windows = {p["id"]: scan.taper_window((p["bbox"][1] - p["bbox"][0],
                                          p["bbox"][3] - p["bbox"][2]), base["scan"]["taper_fraction"])
               for p in patches}
    # Save only the selected patch interiors. Common innovations are computed once
    # even when several backgrounds and levels use the same draw.
    for draw in range(draws):
        path = folder / f"residual-{draw:03}.npz"
        if path.exists():
            continue
        prior = sample_prior(scan.seed_for(seed, "residual", base["case"], draw))
        save_arrays(path, **tapered_residuals(system, prior, patches, windows))
    return mean


def sample_level(path, reference, field, background, patch, multiplier, draws,
                 residual_folder, predict, bbox, mask):
    """Commit one level at a time and resume at the first uncommitted draw."""
    if path.exists():
        return
    checkpoint = path.with_suffix(".progress.npz")
    r0, r1, c0, c1 = patch["bbox"]
    patch_slice = np.s_[r0:r1, c0:c1]
    y0, y1, x0, x1 = bbox
    roi = np.s_[y0:y1, x0:x1]
    count = 0
    mean = np.zeros(reference.shape, dtype=np.float64)
    m2 = np.zeros_like(mean)
    q = np.zeros(draws, dtype=np.float64)
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            count = int(saved["count"])
            mean, m2, q = saved["mean"], saved["m2"], saved["regional_means"]
        if not 0 <= count <= draws or mean.shape != reference.shape or m2.shape != mean.shape or q.shape != (draws,):
            raise ValueError("Invalid patch-variance checkpoint geometry")
    original = field[patch_slice].copy()
    try:
        for draw in range(count, draws):
            with np.load(residual_folder / f"residual-{draw:03}.npz", allow_pickle=False) as cache:
                delta = cache[patch["id"]]
            field[patch_slice] = physical_permeability(background[patch_slice] + np.sqrt(multiplier) * delta)
            temperature = np.asarray(predict(field), dtype=np.float64)
            if temperature.shape != reference.shape or not np.isfinite(temperature).all():
                raise ValueError("Prediction must be finite on the native temperature crop")
            q[draw] = temperature[roi][mask].mean()
            # Centering by the deterministic reference improves numerical precision.
            change = temperature - reference
            difference = change - mean
            mean += difference / (draw + 1)
            m2 += difference * (change - mean)
            save_arrays(checkpoint, count=draw + 1, mean=mean, m2=m2, regional_means=q)
    finally:
        field[patch_slice] = original
    save_arrays(path, mean_change_C=mean, variance_C2=m2 / (draws - 1), regional_means_C=q)
    checkpoint.unlink(missing_ok=True)


def evaluate(experiment, folder, system, readings, sample_prior, model):
    base = experiment["source_plan"]
    by_id = {p["id"]: p for p in base["scan"]["patches"]}
    patches = [by_id[key] for key in experiment["patch_ids"]]
    levels = experiment["variance_levels"][1:]
    n = experiment["draws"]
    grid = GridGeometry(tuple(base["input_shape"]), tuple(base["output_shape"]), base["cell_size_m"])
    _, bbox, mask = selection_geometry(base["selection"], grid, "output")
    cache = folder / "residuals"
    cache.mkdir(exist_ok=True)
    mean = prepare_inputs(cache, base, patches, n, system, readings, sample_prior)
    for patch in patches:
        path = folder / f"{patch['id']}-input.npz"
        if path.exists():
            continue
        # Across-draw variance of the tapered log input at unit multiplier.
        r0, r1, c0, c1 = patch["bbox"]
        avg = np.zeros((r1-r0, c1-c0))
        m2 = np.zeros_like(avg)
        for i in range(n):
            with np.load(cache / f"residual-{i:03}.npz", allow_pickle=False) as data:
                x = data[patch["id"]]
            diff = x - avg
            avg += diff / (i+1)
            m2 += diff * (x-avg)
        save_arrays(path, unit_variance_log10=m2 / (n-1), input_bbox=patch["bbox"])
    for b in range(experiment["backgrounds"]):
        background = mean
        if b:
            seed = scan.seed_for(base["scan"]["seed"], "background", base["case"], b)
            background = condition_base(system, readings, sample_prior(seed))
            background[tuple(system.indices.T)] = readings
        field = physical_permeability(background)
        directory = folder / f"background-{b:02}"
        directory.mkdir(exist_ok=True)
        ref_path = directory / "reference.npz"
        if not ref_path.exists():
            temperature, streams = model.surrogate.predict_temperature_with_streamlines(field)
            if temperature.shape != grid.output_shape or not np.isfinite(temperature).all():
                raise ValueError("Invalid fixed-background temperature geometry or values")
            save_arrays(ref_path, temperature_C=temperature, stage2_streamlines=streams)
        with np.load(ref_path, allow_pickle=False) as data:
            reference = data["temperature_C"].astype(np.float64)
        for patch in patches:
            target = directory / patch["id"]
            target.mkdir(exist_ok=True)
            for j, a in enumerate(levels):
                print(f"Background {b+1}, {patch['id']}, variance multiplier {a:g}", flush=True)
                sample_level(target / f"level-{j:02}.npz", reference, field, background, patch,
                             a, n, cache, model.predict_temperature, bbox, mask)
    return bbox, mask


def summarize(experiment, folder, bbox, mask):
    """Fit V(a)=a*s at each native cell and for both regional quantities."""
    base = experiment["source_plan"]
    levels = np.asarray(experiment["variance_levels"][1:])
    n = experiment["draws"]
    norm = levels @ levels
    r0, r1, c0, c1 = bbox
    roi = np.s_[r0:r1, c0:c1]
    rows, fits = [], []
    # The same bootstrap index replicates keep levels, patches and backgrounds paired.
    rng = np.random.default_rng(base["scan"]["seed"])
    bootstrap = rng.integers(n, size=(500, n))
    for b in range(experiment["backgrounds"]):
        directory = folder / f"background-{b:02}"
        with np.load(directory / "reference.npz") as data:
            ref_mean = data["temperature_C"][roi][mask].mean(dtype=float)
        for key in experiment["patch_ids"]:
            target = directory / key
            with np.load(folder / f"{key}-input.npz") as data:
                input_v = data["unit_variance_log10"].mean()
            slope = np.zeros(base["output_shape"], dtype=float)
            scalar = []
            rows.append(dict(background=b, patch=key, multiplier=0., patch_mean_input_variance_log10=0.,
                             roi_mean_cell_variance_C2=0., variance_of_roi_mean_C2=0., roi_mean_change_C=0.))
            for j, a in enumerate(levels):
                with np.load(target / f"level-{j:02}.npz") as data:
                    variance = data["variance_C2"]
                    q = data["regional_means_C"]
                slope += a * variance / norm
                scalar.append(q)
                rows.append(dict(background=b, patch=key, multiplier=a,
                                 patch_mean_input_variance_log10=a*input_v,
                                 roi_mean_cell_variance_C2=variance[roi][mask].mean(),
                                 variance_of_roi_mean_C2=q.var(ddof=1), roi_mean_change_C=q.mean()-ref_mean))
            errors = np.zeros_like(slope)
            for j, a in enumerate(levels):
                with np.load(target / f"level-{j:02}.npz") as data:
                    errors += (data["variance_C2"] - a*slope)**2
            save_arrays(target / "scaling.npz", slope_C2=slope, fit_rmse_C2=np.sqrt(errors / len(levels)))
            q = np.asarray(scalar)
            slope_q = levels @ q.var(axis=1, ddof=1) / norm
            boot_slopes = levels @ q[:, bootstrap].var(axis=2, ddof=1) / norm
            lo, hi = np.quantile(boot_slopes, [.025, .975])
            fits.append(dict(background=b, patch=key, roi_mean_cell_slope_C2=slope[roi][mask].mean(),
                             roi_mean_temperature_variance_slope_C2=slope_q,
                             paired_bootstrap_low_C2=lo, paired_bootstrap_high_C2=hi,
                             regional_variance_fit_rmse_C2=np.sqrt(np.mean((q.var(axis=1, ddof=1)-levels*slope_q)**2))))
    for name, records in [("variance_response.csv", rows), ("scaling.csv", fits)]:
        with (folder / name).open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True, help="Exported localized scan plan or prepared experiment.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variance-levels", type=float, nargs="+", help="Default: 0.25 0.5 1. Zero uses the deterministic reference.")
    parser.add_argument("--patch-ids", nargs="+", help="Subset of grid patch IDs; defaults to all patches")
    parser.add_argument("--draws", type=int)
    parser.add_argument("--backgrounds", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--model-asset-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    supplied = json.loads(args.plan.read_text(encoding="utf8"))
    prepared = supplied.get("schema") == "patch-variance-plan-v1"
    base = supplied["source_plan"] if prepared else supplied
    manifest, law = scan.validate_plan(base, args.study_dir)
    if prepared:
        if any(v is not None for v in (args.variance_levels, args.patch_ids, args.draws, args.backgrounds)):
            parser.error("A prepared experiment already specifies its patches, levels and budget")
        experiment = make_experiment(base, supplied["variance_levels"], supplied["patch_ids"],
                                     supplied["draws"], supplied["backgrounds"])
        if experiment != supplied:
            raise ValueError("Prepared experiment differs from its validated definition")
    else:
        experiment = make_experiment(base, args.variance_levels, args.patch_ids, args.draws, args.backgrounds)
    folder = args.output_dir.resolve()
    source = args.study_dir.resolve()
    if folder == source or folder.is_relative_to(source):
        raise ValueError("Use a separate output directory outside the source study")
    if args.execute and (not args.model_config or min(args.workers, args.torch_threads) < 1):
        parser.error("Execution requires --model-config and positive worker/thread counts")
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".writer.lock"), timeout=0):
        definition = folder / "experiment.json"
        if definition.is_file():
            if json.loads(definition.read_text(encoding="utf8")) != experiment:
                raise ValueError("Output directory belongs to a different experiment")
        elif any(p.name != ".writer.lock" for p in folder.iterdir()):
            raise ValueError("Choose an empty output directory")
        else:
            scan.atomic_json(definition, experiment)
        print(f"Plan: {experiment['model_evaluations']} native LGCNN evaluations, "
              f"{experiment['draws']} paired residuals, {experiment['backgrounds']} background(s), "
              f"levels {experiment['variance_levels']}.", flush=True)
        if not args.execute:
            return
        marker = folder / "execution.json"
        if (folder / "result.json").exists():
            raise ValueError("Experiment already complete")
        if marker.exists() and not args.resume:
            raise ValueError("Use --resume to continue this experiment")
        model = load_frozen_temperature_model(args.model_config, asset_root=args.model_asset_root,
                                              torch_threads=args.torch_threads, reference_id=base["reference_id"])
        match = verify_model_context(manifest["model"], model.metadata)
        if tuple(model.input_shape) != tuple(base["input_shape"]) or model.cell_size_m != base["cell_size_m"]:
            raise ValueError("Frozen model geometry differs from plan")
        from ...visualization.patch_variance import plot_responses, write_report
        sources = (Path(__file__), scan.__file__, condition_base.__code__.co_filename,
                   sys.modules[KnownMeanConditioner.__module__].__file__, sys.modules[GSToolsReferenceFFTSampler.__module__].__file__,
                   sys.modules[load_frozen_temperature_model.__module__].__file__,
                   sys.modules[model.surrogate.__class__.__module__].__file__, plot_responses.__code__.co_filename)
        context = dict(plan_hash=scan.object_hash(experiment), model=model.metadata, model_verification=match,
                       sources={label: digest(Path(f)) for label, f in zip(
                           ("runner", "scan", "conditioning", "known_mean", "fft", "frozen_model", "surrogate", "plots"), sources)}, workers=args.workers,
                       torch_threads=args.torch_threads, python=sys.version,
                       packages={k:version(k) for k in ("numpy","scipy","torch","gstools")})
        if marker.exists() and scan.object_hash(json.loads(marker.read_text(encoding="utf8"))) != scan.object_hash(context):
            raise ValueError("Model, code or numerical context differs from the saved run")
        scan.atomic_json(marker, context)
        spec = GSToolsReferenceSpec(**law["covariance"])
        system = KnownMeanConditioner(base["input_shape"], spec, np.asarray(law["indices"],int).reshape(-1,2),
                                      mean_log10=law["known_mean_log10"], cell_size_m=base["cell_size_m"])
        sampler = GSToolsReferenceFFTSampler(replace(spec, sigma_R=1.), system.shape, cell_size_m=system.cell_size_m,
                                             workers=args.workers, embedding_shape=manifest["configuration"].get("paired_embedding_shape"))
        with threadpool_limits(limits=args.torch_threads):
            bbox, mask = evaluate(experiment, folder, system, np.asarray(law["observed_log10_k"]),
                                  sampler.sample_residual, model)
            rows = summarize(experiment, folder, bbox, mask)
        plot_responses(folder, experiment, rows)
        write_report(folder, experiment, rows)
        products = [p for p in folder.rglob("*") if p.is_file() and p.parent.name != "residuals"
                    and p.suffix in {".npz", ".csv", ".png", ".json", ".html"} and not p.name.endswith(".progress.npz")]
        result = dict(schema="patch-variance-result-v1", model_evaluations=experiment["model_evaluations"],
                      sampler=sampler.metadata, output_shape=base["output_shape"], region_bbox=list(map(int,bbox)),
                      regional_cells=int(mask.sum()), background_order="conditional latent mean, then fixed posterior draws",
                      positive_level_files={f"level-{j:02}":a for j,a in enumerate(experiment["variance_levels"][1:])},
                      fit="Unweighted least squares through (0,0). Each background is fitted independently.",
                      uncertainty="Unbiased sample variance across paired draws at fixed background, patch and multiplier.",
                      scope="The taper defines a controlled covariance intervention. Results measure frozen-model response.",
                      files_sha256={p.relative_to(folder).as_posix():digest(p) for p in sorted(products)})
        scan.atomic_json(folder / "result.json", result)
        for draw in range(experiment["draws"]):
            (folder / "residuals" / f"residual-{draw:03}.npz").unlink()
        print(f"Completed {folder / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
