"""Read-only nonlinear screening and simultaneous bands from one completed case."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
from threadpoolctl import threadpool_limits

from subsurface_uq.statistics.dependence import dependence_screen
from subsurface_uq.statistics.simultaneous import simultaneous_bands
from subsurface_uq.visualization.input_influence import matched_previews, patch_features


def file_hash(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def regional_target(source, region, quantity, threshold):
    r0, r1, c0, c1 = region
    if not (0 <= r0 < r1 <= source.shape[1] and 0 <= c0 < c1 <= source.shape[2]):
        raise ValueError("Region must contain native output cells")
    values = np.empty(len(source))
    for i in range(0, len(source), 4):
        block = np.asarray(source[i:i+4, r0:r1, c0:c1], float)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite regional temperatures")
        if quantity == 'mean_temperature':
            target = block.mean((1, 2))
        elif quantity == 'max_temperature':
            target = block.max((1, 2))
        elif quantity == 'exceedance_fraction':
            target = (block > threshold).mean((1, 2))
        else:
            raise ValueError("Unknown scalar target")
        values[i:i+len(block)] = target
    return values


def run(study_dir, case, output_dir, *, region=None, quantity='mean_temperature',
        threshold_C=10.9, grid=8, permutations=1999, alpha=.05,
        seed=20261116, threads=4, analysis='both', scale_floor_C=.01,
        fit_fraction=.4, calibration_fraction=.3, tile_rows=16):
    study, output = Path(study_dir).resolve(), Path(output_dir).resolve()
    folder = (study/case).resolve()
    if not folder.is_relative_to(study) or not folder.is_dir():
        raise ValueError("Case must be a completed directory within the study")
    if output == study or output.is_relative_to(folder):
        raise ValueError("Choose an output directory outside the source case")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output is not empty; choose a fresh diagnostics directory")
    if analysis not in {'both', 'sensitivity', 'bands'} or grid not in {4, 8, 12, 16}:
        raise ValueError("Invalid analysis or input grid")
    if not isinstance(permutations, int) or permutations < 19 or not 1 <= threads <= 32:
        raise ValueError("Use at least 19 permutations and 1–32 numerical threads")
    if not np.isfinite(threshold_C):
        raise ValueError("Finite absolute temperature threshold required")
    manifest = json.loads((study/'manifest.json').read_text(encoding='utf8'))
    cfg = manifest['configuration']
    ledger = json.loads((folder/'result_files.json').read_text(encoding='utf8'))
    required = ['temperature_ensemble.npy']
    if analysis != 'bands':
        required += ['log_permeability_previews.npy', 'prediction_records.json']
    checks, stamps = {}, {}
    for name in required:
        path = folder/name
        stamps[name] = (path.stat().st_size, path.stat().st_mtime_ns)
        if name not in ledger:
            raise ValueError(f"Checksum ledger does not cover {name}")
        print('Verifying', name, flush=True)
        checks[name] = file_hash(path)
        if checks[name] != ledger[name]:
            raise ValueError(f"Source integrity mismatch: {name}")
    source = np.load(folder/'temperature_ensemble.npy', mmap_mode='r', allow_pickle=False)
    if source.ndim != 3 or len(source) < 30:
        raise ValueError("A complete field ensemble with at least 30 realizations is required")
    h, w = source.shape[1:]
    region = list(region) if region is not None else [0, h, 0, w]
    target = regional_target(source, region, quantity, threshold_C)
    context = dict(case=Path(case).as_posix(), n=len(source), output_shape=[h, w],
        input_shape=cfg['shape'], cell_size_m=float(cfg['cell_size_m']),
        reference_id=cfg.get('reference_id', manifest.get('model', {}).get('fixed_run_id')),
        region=region, quantity=quantity, threshold_C=threshold_C,
        region_area_km2=(region[1]-region[0])*(region[3]-region[2])*cfg['cell_size_m']**2/1e6,
        target_mean=float(target.mean()), target_sd=float(target.std(ddof=1)),
        seed=seed, source_checksums=checks, manifest_sha256=file_hash(study/'manifest.json'),
        source_modified=False, model_evaluations=0, numpy_version=np.__version__, python_version=platform.python_version())
    output.mkdir(parents=True, exist_ok=True)
    (output/'figures').mkdir()
    sensitivity = bands = products = None
    with threadpool_limits(limits=threads):
        if analysis != 'bands':
            previews = matched_previews(folder/'log_permeability_previews.npy', folder/'prediction_records.json', len(source))
            features, patches = patch_features(previews, cfg['shape'], grid)
            print(f'RBF-HSIC: {len(source)} paired draws, {len(patches)} patches, {permutations} permutations', flush=True)
            last = [-1]
            def report_sensitivity(fraction):
                step = int(fraction*10)
                if step != last[0]:
                    print(f'Dependence permutations: {fraction:.0%}', flush=True);last[0] = step
            sensitivity = dependence_screen(features, target, permutations=permutations, seed=seed, progress=report_sensitivity)
            sensitivity['grid'] = grid
            for j, patch in enumerate(patches):
                for key in ['scores', 'pearson_r2', 'permutation_p', 'bonferroni_p', 'usable']:
                    patch[key] = sensitivity[key][j]
                patch['half1_score'], patch['half2_score'] = [s[j] for s in sensitivity['half_scores']]
            sensitivity['patches'] = patches
            sensitivity['selection_caveat'] = 'The chosen region/quantity and feature summaries are exploratory. Permutation bounds do not correct a search over output regions or QoIs.'
            write_json(output/'dependence.json', sensitivity)
            with (output/'patch_scores.csv').open('w', newline='', encoding='utf8') as stream:
                fields = ['id', 'grid_row', 'grid_column', 'scores', 'pearson_r2', 'permutation_p', 'bonferroni_p', 'half1_score', 'half2_score', 'usable']
                writer = csv.DictWriter(stream, fieldnames=fields);writer.writeheader()
                writer.writerows({k: p[k] for k in fields} for p in sorted(patches, key=lambda p: -p['scores']))
            del features, previews
        if analysis != 'sensitivity':
            last = [None, -1]
            def report_band(stage, fraction):
                step = int(fraction*10)
                if [stage, step] != last:
                    print(f'Native bands, {stage}: {fraction:.0%}', flush=True);last[:] = [stage, step]
            bands, products = simultaneous_bands(source, alpha=alpha, seed=seed,
                scale_floor_C=scale_floor_C, fit_fraction=fit_fraction,
                calibration_fraction=calibration_fraction, tile_rows=tile_rows, progress=report_band)
            write_json(output/'bands.json', bands)
            np.savez_compressed(output/'native_bands.npz', **products)
            with (output/'heldout_coverage.csv').open('w', newline='', encoding='utf8') as stream:
                writer = csv.writer(stream);writer.writerow(['sample_index', 'max_standardized_residual', 'pointwise_band_contains_whole_field', 'simultaneous_band_contains_whole_field', 'pointwise_cell_fraction', 'simultaneous_cell_fraction'])
                writer.writerows(zip(bands['test_ids'], bands['test_scores'], bands['test_pointwise_covered'], bands['test_simultaneous_covered'], bands['test_pointwise_cell_fraction'], bands['test_simultaneous_cell_fraction']))
    for name, stamp in stamps.items():
        path = folder/name
        if stamp != (path.stat().st_size, path.stat().st_mtime_ns):
            raise RuntimeError("Source changed while diagnostics were running")
    write_json(output/'context.json', context)
    from subsurface_uq.visualization.ensemble_diagnostics import create_report
    # Context map is a verified saved native mean when present, otherwise fitting mean.
    mean_path = folder/'temperature_mean.npy'
    if mean_path.exists() and mean_path.name in ledger and file_hash(mean_path) == ledger[mean_path.name]:
        display_mean = np.load(mean_path)
    elif products is not None:
        display_mean = products['fit_mean_temperature_C']
    else:
        display_mean = np.mean(source, axis=0, dtype=float)
    create_report(output, context, sensitivity, bands, products, display_mean)
    print('Report:', output/'report.html', flush=True)
    return dict(context=context, sensitivity=sensitivity, bands=bands)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir', type=Path, required=True)
    parser.add_argument('--case', required=True, help='Directory relative to study root, not a browser-generated ID')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--region', nargs=4, type=int, metavar=('ROW0', 'ROW1', 'COL0', 'COL1'))
    parser.add_argument('--quantity', choices=['mean_temperature', 'max_temperature', 'exceedance_fraction'], default='mean_temperature')
    parser.add_argument('--threshold-C', type=float, default=10.9)
    parser.add_argument('--grid', type=int, default=8)
    parser.add_argument('--permutations', type=int, default=1999)
    parser.add_argument('--analysis', choices=['both', 'sensitivity', 'bands'], default='both')
    parser.add_argument('--alpha', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=20261116)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--fit-fraction', type=float, default=.4)
    parser.add_argument('--calibration-fraction', type=float, default=.3)
    parser.add_argument('--scale-floor-C', type=float, default=.01)
    parser.add_argument('--tile-rows', type=int, default=16)
    args = vars(parser.parse_args(argv))
    run(**args)


if __name__ == '__main__':
    main()
