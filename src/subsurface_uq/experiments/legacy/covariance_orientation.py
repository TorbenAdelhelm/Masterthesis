"""Compare isotropic, flow-aligned and transverse covariance using one set of readings."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np
from numpy.lib.format import open_memmap
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from ..controlled_field_benchmark import seed_for
from ..goal_oriented_conditioning import verify_model_context
from ..localized_scan import atomic_json, object_hash
from ...sampling.conditional_density import condition_sample_batch
from ...sampling.controlled_fields import KnownMeanConditioner
from ...sampling.gstools_reference import GSToolsReferenceFFTSampler, GSToolsReferenceSpec
from ...surrogates.frozen_temperature import load_frozen_temperature_model
from ...validation.measurement_model import balanced_block_folds, buffered_training_mask
from ...validation.reconstruction import predictive_scores
from ...visualization.study_dashboard import digest, inside


def scenarios(original, angle, axis_ratio=None):
    if not math.isfinite(angle):
        raise ValueError("Supply a finite flow-axis angle in native grid coordinates")
    major = max(original.ell_row_m, original.ell_col_m)
    minor = min(original.ell_row_m, original.ell_col_m)
    ratio = major / minor if axis_ratio is None else axis_ratio
    if not math.isfinite(ratio) or ratio <= 1:
        raise ValueError("Distinct axes required. Supply --axis-ratio greater than one for an isotropic source.")
    radius = math.sqrt(major * minor)
    anisotropic = replace(original, ell_col_m=radius * math.sqrt(ratio),
                          ell_row_m=radius / math.sqrt(ratio))
    return {
        "isotropic": replace(original, ell_col_m=radius, ell_row_m=radius, angle_deg=0.),
        "aligned": replace(anisotropic, angle_deg=angle % 180),
        "transverse": replace(anisotropic, angle_deg=(angle + 90) % 180),
    }


def read_case(study, case, readings_csv=None):
    manifest_path = study / "manifest.json"
    directory = inside(study, case)
    law_path = directory / "input_summary.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    ledger = json.loads((directory / "input_files.json").read_text(encoding="utf8"))
    hashes = {"manifest": digest(manifest_path), "input_summary": digest(law_path)}
    if ledger.get("input_summary.json") != hashes["input_summary"]:
        raise ValueError("Input summary differs from the case ledger")
    law = json.loads(law_path.read_text(encoding="utf8"))
    cfg = manifest["configuration"]
    original = GSToolsReferenceSpec(**law["covariance"])
    recorded = cfg["scenarios"][law["scenario"]]
    if (GSToolsReferenceSpec(**recorded["covariance"]) != original
            or recorded["mean_log10_k"] != law["known_mean_log10"]):
        raise ValueError("Case input law differs from study configuration")
    if readings_csv is None:
        sites = law["indices"]
        readings = np.asarray(law["observed_log10_k"], dtype=float)
        if len(readings) != law["n_measurements"]:
            raise ValueError("Case reading count differs from the input summary")
    else:
        with readings_csv.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = {"row", "column", "log10_permeability"}
            if not columns.issubset(reader.fieldnames or []):
                raise ValueError("Expected CSV columns row,column,log10_permeability")
            rows = list(reader)
        sites = [[int(row["row"]), int(row["column"])] for row in rows]
        readings = np.array([float(row["log10_permeability"]) for row in rows])
        hashes["readings_csv"] = digest(readings_csv)
    if len(readings) < 2:
        raise ValueError("Spatial holdout needs at least two distinct boreholes")
    system = KnownMeanConditioner(cfg["shape"], original, sites,
                                  mean_log10=law["known_mean_log10"], cell_size_m=cfg["cell_size_m"])
    if readings.shape != (len(system.indices),) or not np.isfinite(readings).all():
        raise ValueError("Expected one finite exact log10 reading per borehole cell")
    return manifest, hashes, system, readings


def spatial_folds(system, folds, block_size, buffer, seed):
    xy = system.indices[:, ::-1] * system.cell_size_m
    labels = balanced_block_folds(xy, size=block_size, folds=folds, seed=seed)
    splits = []
    for fold in range(folds):
        test = labels == fold
        train = buffered_training_mask(xy, ~test, test, block_size_m=block_size, buffer_m=buffer)
        if not train.any():
            raise ValueError(f"Fold {fold} has no training boreholes after buffering")
        splits.append((np.flatnonzero(train), np.flatnonzero(test)))
    return splits


def with_sites(base, spec, sites):
    return KnownMeanConditioner(base.shape, spec, sites, mean_log10=base.mean_log10,
                                cell_size_m=base.cell_size_m)


def validate_wells(base, readings, laws, splits):
    records, scores = [], {}
    z95 = ndtri(.975)
    for name, spec in laws.items():
        means, stds = np.empty_like(readings), np.empty_like(readings)
        for fold, (train, test) in enumerate(splits):
            system = with_sites(base, spec, base.indices[train])
            mu, var = system.moments(system.features(base.indices[test]), readings[train])
            means[test], stds[test] = mu, np.sqrt(var)
            for i in test:
                row, col = base.indices[i]
                records.append(dict(scenario=name, fold=fold, site_index=int(i), row=int(row), column=int(col),
                                    observed_log10=readings[i], predicted_log10=means[i],
                                    sd_log10=stds[i], lower95=means[i]-z95*stds[i],
                                    upper95=means[i]+z95*stds[i], training_wells=len(train)))
        scores[name] = predictive_scores(readings, means, stds)
    return records, scores


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def measure_temperature(system, readings, sampler, model, seeds, scratch, batch_size,
                        roi=None, expected_shape=None):
    """Batch the expensive conditioning step; update native output moments draw by draw."""
    sites = tuple(system.indices.T)
    diagnostics = []
    max_error = 0.
    for start in range(0, len(seeds), batch_size):
        batch = seeds[start:start + batch_size]
        count = len(readings)
        prior = open_memmap(scratch / "prior.npy", mode="w+", dtype=np.float64,
                            shape=(len(batch), *system.shape))
        for j, seed in enumerate(batch):
            prior[j] = sampler.sample_residual(seed)
        condition_sample_batch(system, readings, prior, [count], {count: scratch})
        del prior
        for j in range(len(batch)):
            # Release the Windows-backed map before inference, including when inference raises.
            k = np.array(np.load(scratch / "permeability_samples.npy", mmap_mode="r",
                                 allow_pickle=False)[j], copy=True)
            error = float(np.max(np.abs(np.log10(k[sites].astype(float))-readings)))
            if error > 1e-5 or not math.isfinite(error):
                raise ArithmeticError("Conditional draw does not preserve exact readings")
            max_error = max(max_error, error)
            t = np.asarray(model.predict_temperature(k), dtype=np.float64)
            draw = start+j
            if t.ndim != 2 or not np.isfinite(t).all():
                raise ValueError("Expected a finite 2D temperature crop in degrees Celsius")
            if draw == 0:
                if expected_shape is not None and tuple(expected_shape) != t.shape:
                    raise ValueError("Model temperature crop differs from the source study")
                r0, r1, c0, c1 = roi or (0, t.shape[0], 0, t.shape[1])
                if not (0 <= r0 < r1 <= t.shape[0] and 0 <= c0 < c1 <= t.shape[1]):
                    raise ValueError("ROI exceeds the native temperature crop")
                avg = np.zeros_like(t)
                m2 = np.zeros_like(t)
            if t.shape != avg.shape:
                raise ValueError("Temperature crop changed between draws")
            delta = t - avg
            avg += delta / (draw+1)
            m2 += delta * (t-avg)
            logs = np.log10(k.astype(float))
            diagnostics.append(dict(draw=draw, seed=batch[j], field_mean_log10=float(logs.mean()),
                                    field_variance_log10=float(logs.var()),
                                    roi_mean_temperature_C=float(t[r0:r1,c0:c1].mean())))
            del k, logs
    var = m2 / (len(seeds)-1)
    roi_means = [r["roi_mean_temperature_C"] for r in diagnostics]
    summary = dict(roi=[r0,r1,c0,c1], draws=len(seeds), max_well_error_log10=max_error,
                   roi_mean_temperature_C=float(np.mean(roi_means)),
                   crop_mean_cell_variance_C2=float(var.mean()),
                   roi_mean_cell_variance_C2=float(var[r0:r1,c0:c1].mean()),
                   variance_of_roi_mean_C2=float(np.var(roi_means, ddof=1)))
    return avg, var, diagnostics, summary


def match_or_write(path, contents):
    if path.exists():
        if object_hash(json.loads(path.read_text(encoding="utf8"))) != object_hash(contents):
            raise ValueError(f"Settings or provenance differ from {path.name}; choose another output directory")
    else:
        atomic_json(path, contents)


def propagate(folder, manifest, plan, base, readings, laws, args):
    model = load_frozen_temperature_model(args.model_config, asset_root=args.model_asset_root,
                                          torch_threads=args.torch_threads, reference_id=plan["reference_id"])
    match = verify_model_context(manifest["model"], model.metadata)
    if tuple(model.input_shape) != base.shape or model.cell_size_m != base.cell_size_m:
        raise ValueError("Frozen model geometry differs from the archived case")
    cfg = manifest["configuration"]
    expected = cfg.get("compact_storage", {}).get("temperature_shape") if cfg.get("compact_storage") else None
    embedding = cfg.get("paired_embedding_shape") or [1 << (3*n-1).bit_length() for n in base.shape]
    seeds = [seed_for(args.seed, "orientation", i) for i in range(args.draws)]
    context = dict(plan_sha256=digest(folder / "plan.json"), model=model.metadata, verification=match,
                   embedding_shape=list(embedding), draws=args.draws, seeds=seeds, batch_size=args.batch_size,
                   roi=args.roi, workers=args.workers, torch_threads=args.torch_threads, python=sys.version,
                   packages={pkg:version(pkg) for pkg in ("numpy", "scipy", "gstools", "torch")},
                   sources={module:digest(Path(sys.modules[module].__file__)) for module in
                            (condition_sample_batch.__module__, GSToolsReferenceFFTSampler.__module__,
                             KnownMeanConditioner.__module__, load_frozen_temperature_model.__module__)})
    match_or_write(folder/"execution.json", context)
    run_hash = object_hash(context)
    summaries = []
    for name, spec in laws.items():
        target = folder/name
        if not target.exists():
            print(f"Propagating {name}: {len(seeds)} native draws", flush=True)
            # A scenario is published only once its maps and diagnostics are complete.
            with TemporaryDirectory(dir=folder, prefix=".orientation-", ignore_cleanup_errors=True) as temporary:
                scratch = Path(temporary)
                product = scratch/"result"
                product.mkdir()
                sampler = GSToolsReferenceFFTSampler(replace(spec, sigma_R=1.), base.shape,
                            cell_size_m=base.cell_size_m, workers=args.workers, embedding_shape=embedding)
                system = with_sites(base, spec, base.indices)
                avg, var, rows, metrics = measure_temperature(system, readings, sampler, model, seeds,
                                    scratch, args.batch_size, roi=args.roi, expected_shape=expected)
                np.savez(product/"temperature.npz", mean_C=avg, variance_C2=var)
                write_csv(product/"draws.csv", rows)
                atomic_json(product/"metrics.json", dict(scenario=name, run_hash=run_hash, metrics=metrics, sampler=sampler.metadata,
                            files={f:digest(product/f) for f in ("temperature.npz","draws.csv")}))
                del sampler, avg, var
                product.rename(target)
        saved = json.loads((target/"metrics.json").read_text(encoding="utf8"))
        if saved["scenario"] != name or saved["run_hash"] != run_hash:
            raise ValueError(f"Scenario {name} belongs to a different experiment")
        for file in ("temperature.npz","draws.csv"):
            if digest(target/file) != saved["files"][file]:
                raise ValueError(f"Completed {name} product changed: {file}")
        summaries.append({"scenario":name, **saved["metrics"]})
    write_csv(folder/"temperature_comparison.csv", summaries)
    outputs = [folder/"temperature_comparison.csv", folder/"execution.json", folder/"plan.json",
               folder/"withheld_wells.csv", folder/"well_comparison.csv", folder/"validation.json",
               *(folder/name/"metrics.json" for name in laws)]
    atomic_json(folder/"result.json", dict(schema="covariance-orientation-result-v1",
                model_evaluations=len(seeds)*len(laws),
                sha256={p.relative_to(folder).as_posix():digest(p) for p in outputs}))
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--case", required=True, help="Relative case directory beneath the study")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--readings-csv", type=Path,
                        help="Replace archived observations with registered native row,column,log10_permeability in log10(m²)")
    parser.add_argument("--flow-angle-deg", required=True, type=float,
                        help="Assumed long-axis angle from increasing columns toward increasing rows, modulo 180")
    parser.add_argument("--axis-ratio", type=float, help="Long/short length ratio; default uses the archived lengths")
    parser.add_argument("--block-size-m", type=float, help="Default: twice the geometric mean correlation length")
    parser.add_argument("--buffer-m", type=float, default=0.)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--propagate", action="store_true", help="Also condition on all wells and run the frozen LGCNN")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--roi", nargs=4, type=int, metavar=("R0","R1","C0","C1"), help="Half-open native output cells")
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--model-asset-root", type=Path)
    args = parser.parse_args(argv)
    if (args.seed < 0 or args.draws < 2 or min(args.batch_size, args.workers, args.torch_threads) < 1
            or (args.propagate and not args.model_config)):
        parser.error("Use a nonnegative seed, at least two draws, positive execution budgets and --model-config for propagation")
    study, folder = args.study_dir.resolve(), args.output_dir.resolve()
    if folder == study or folder.is_relative_to(study):
        raise ValueError("Choose an output directory outside the source study")
    manifest, hashes, base, readings = read_case(study, args.case, args.readings_csv)
    laws = scenarios(base.spec, args.flow_angle_deg, args.axis_ratio)
    block_size = 2*laws["isotropic"].ell_row_m if args.block_size_m is None else args.block_size_m
    splits = spatial_folds(base, args.folds, block_size, args.buffer_m, args.seed)
    if args.roi and (args.roi[0] < 0 or args.roi[2] < 0 or args.roi[1] <= args.roi[0] or args.roi[3] <= args.roi[2]):
        parser.error("--roi needs nonnegative, nonempty half-open row and column bounds")
    plan = dict(schema="covariance-orientation-v1", study_id=manifest["study_id"],
                reference_id=manifest["configuration"]["reference_id"], case=Path(args.case).as_posix(),
                readings_source="registered CSV" if args.readings_csv else "archived case",
                input_shape=list(base.shape), cell_size_m=base.cell_size_m,
                source_sha256=hashes, runner_sha256=digest(Path(__file__)), known_mean_log10=base.mean_log10,
                flow_axis_deg=args.flow_angle_deg % 180, scenarios={k:asdict(v) for k,v in laws.items()},
                block_size_m=block_size, buffer_m=args.buffer_m, seed=args.seed,
                folds=[dict(train=t.tolist(), withheld=v.tolist()) for t,v in splits])
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder/".writer.lock"), timeout=0), threadpool_limits(limits=args.torch_threads):
        if not (folder/"plan.json").exists() and any(p.name != ".writer.lock" for p in folder.iterdir()):
            raise ValueError("Choose an empty output directory")
        match_or_write(folder/"plan.json", plan)
        rows, scores = validate_wells(base, readings, laws, splits)
        write_csv(folder/"withheld_wells.csv", rows)
        atomic_json(folder/"validation.json", scores)
        comparison = [dict(scenario=k, wells=v["n_points"], rmse_log10=v["rmse_log10"],
                           crps_log10=v["mean_crps_log10"], coverage95=v["reliability"]["0.95"]) for k,v in scores.items()]
        write_csv(folder/"well_comparison.csv", comparison)
        print("Wrote spatial holdout results for three scenarios.", flush=True)
        if args.propagate:
            propagate(folder, manifest, plan, base, readings, laws, args)
            print("Wrote temperature_comparison.csv and native temperature maps.", flush=True)


if __name__ == "__main__":
    main()
