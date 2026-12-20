"""Held-out quantile-forest uncertainty model for one regional temperature quantity.

Reads one completed case read-only: coarse log-permeability patch means (the
paired input previews) are the covariates and a regional temperature quantity
of the stored native ensemble is the target. A quantile regression forest is
fitted on one part of the ensemble and its prediction intervals are validated
on a disjoint control part with the accuracy plot and G statistic.
No LGCNN evaluations. This characterizes a surrogate of the stored LGCNN
ensemble; it is not physical validation of the temperature predictions.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import platform
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ..ensemble_diagnostics import file_hash, regional_target, write_json
from ...statistics.quantile_forest import QuantileRegressionForest, accuracy_plot
from ...visualization.input_influence import matched_previews, patch_features

SOURCES = ['temperature_ensemble.npy', 'log_permeability_previews.npy', 'prediction_records.json']


def split_ids(n, control_fraction, seed):
    """Disjoint fit/control index sets from one seeded permutation."""
    if not 0 < control_fraction < 1:
        raise ValueError('control_fraction must lie in (0,1)')
    ids = np.random.default_rng(seed).permutation(n)
    n_control = int(round(control_fraction * n))
    if n_control < 20 or n - n_control < 30:
        raise ValueError('At least 30 fitting and 20 control realizations required')
    return np.sort(ids[n_control:]), np.sort(ids[:n_control])


def _figure(path, truth, mean, lower, upper, levels, observed, level, g):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    order = np.argsort(mean)
    x = np.arange(len(order))
    axes[0].fill_between(x, lower[order], upper[order], color='#9ecae1', label=f'{level:.0%} interval')
    axes[0].plot(x, mean[order], color='#08519c', lw=1.2, label='forest mean')
    axes[0].scatter(x, truth[order], s=12, color='#d94801', zorder=3, label='control value')
    axes[0].set(xlabel='control realization (sorted by forest mean)', ylabel='regional quantity')
    axes[0].legend(frameon=False)
    axes[1].plot([0, 1], [0, 1], color='black', lw=1)
    axes[1].plot(levels, observed, 'o-', ms=3, color='#08519c')
    axes[1].set(xlabel='nominal interval probability p', ylabel='observed fraction', title=f'Accuracy plot, G = {g:.3f}')
    axes[1].set_aspect('equal')
    for axis in axes:
        axis.grid(alpha=.25)
    fig.savefig(path, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def run(study_dir, case, output_dir, *, region=None, quantity='mean_temperature',
        threshold_C=10.9, grid=4, level=.9, control_fraction=.25, n_estimators=500,
        min_samples_leaf=5, seed=20261214, threads=4):
    study, output = Path(study_dir).resolve(), Path(output_dir).resolve()
    folder = (study / case).resolve()
    if not folder.is_relative_to(study) or not folder.is_dir():
        raise ValueError('Case must be a completed directory within the study')
    if output == study or output.is_relative_to(folder):
        raise ValueError('Choose an output directory outside the source case')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Output is not empty; choose a fresh directory')
    if not 0 < level < 1 or grid < 1 or not np.isfinite(threshold_C) or not 1 <= threads <= 32:
        raise ValueError('Level in (0,1), positive grid, finite threshold and 1–32 threads required')
    manifest_path = study / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    cfg = manifest['configuration']
    ledger = json.loads((folder / 'result_files.json').read_text(encoding='utf8'))
    checks, stamps = {}, {}
    for name in SOURCES:
        path = folder / name
        if name not in ledger:
            raise ValueError(f'Checksum ledger does not cover {name}')
        stamps[name] = (path.stat().st_size, path.stat().st_mtime_ns)
        print('Verifying', name, flush=True)
        checks[name] = file_hash(path)
        if checks[name] != ledger[name]:
            raise ValueError(f'Source integrity mismatch: {name}')
    source = np.load(folder / 'temperature_ensemble.npy', mmap_mode='r', allow_pickle=False)
    if source.ndim != 3 or len(source) < 50:
        raise ValueError('A complete field ensemble with at least 50 realizations is required')
    n, h, w = len(source), *source.shape[1:]
    region = list(region) if region is not None else [0, h, 0, w]
    started = time.perf_counter()
    target = regional_target(source, region, quantity, threshold_C)
    previews = matched_previews(folder / 'log_permeability_previews.npy', folder / 'prediction_records.json', n)
    features, _ = patch_features(previews, cfg['shape'], grid)
    fit_ids, control_ids = split_ids(n, control_fraction, seed)
    with threadpool_limits(limits=threads):
        print(f'Fitting QRF: {len(fit_ids)} fit / {len(control_ids)} control, {features.shape[1]} patch features', flush=True)
        forest = QuantileRegressionForest(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
            random_state=seed, n_jobs=threads).fit(features[fit_ids], target[fit_ids])
        x_control, z_control = features[control_ids], target[control_ids]
        mean = forest.predict_mean(x_control)
        lower, upper = forest.predict_interval(x_control, level)
        curve = accuracy_plot(forest, x_control, z_control)
    covered = (z_control > lower) & (z_control <= upper)
    metrics = dict(mean_error=float(np.mean(mean - z_control)),
        rmse=float(np.sqrt(np.mean((mean - z_control) ** 2))),
        control_target_sd=float(z_control.std(ddof=1)), fit_target_sd=float(target[fit_ids].std(ddof=1)),
        interval_level=level, observed_fraction_in_interval=float(covered.mean()),
        mean_interval_width=float(np.mean(upper - lower)), g_statistic=curve.g_statistic,
        fraction_control_outside_fit_range=float(np.mean((z_control < target[fit_ids].min()) | (z_control > target[fit_ids].max()))))
    for name, stamp in stamps.items():
        path = folder / name
        if stamp != (path.stat().st_size, path.stat().st_mtime_ns):
            raise RuntimeError('Source changed while the forest was running')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'figures').mkdir(exist_ok=True)
    result = dict(schema='quantile-forest-uq-v1', case=Path(case).as_posix(),
        reference_id=cfg.get('reference_id', manifest.get('model', {}).get('fixed_run_id')),
        n=n, region=region, quantity=quantity, threshold_C=threshold_C, patch_grid=grid,
        n_features=int(features.shape[1]), n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
        control_fraction=control_fraction, seed=seed, fit_ids=fit_ids.tolist(), control_ids=control_ids.tolist(),
        metrics=metrics, source_checksums=checks, manifest_sha256=file_hash(manifest_path),
        engine_sha256=file_hash(Path(__file__)), model_evaluations=0, source_modified=False,
        elapsed_seconds=time.perf_counter() - started, numpy_version=np.__version__, python_version=platform.python_version(),
        interpretation='Calibration of a quantile-forest surrogate of the stored ensemble on independent held-out draws.',
        limitations=['Covariates are coarse patch means of log10 permeability previews; small-scale structure is not represented.',
            'Forest quantiles never leave the fitted target range, so tails beyond the fit ensemble are truncated.',
            'Observations are treated as independent draws; residual spatial structure of the target is not modelled.',
            'Regional quantity and grid were chosen by the analyst; the interval check is not corrected for such a search.',
            'Model-conditional diagnostic on LGCNN outputs; not validation against simulator or field data.'])
    write_json(output / 'results.json', result)
    with (output / 'control_predictions.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample_index', 'truth', 'forest_mean', 'lower', 'upper', 'covered'])
        writer.writerows(zip(control_ids.tolist(), z_control, mean, lower, upper, covered.astype(int)))
    with (output / 'accuracy_plot.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['nominal_probability', 'observed_fraction'])
        writer.writerows(zip(curve.levels, curve.observed))
    _figure(output / 'figures' / 'accuracy_plot.png', z_control, mean, lower, upper, curve.levels, curve.observed, level, curve.g_statistic)
    write_json(output / 'result_files.json', {p.relative_to(output).as_posix(): file_hash(p)
        for p in output.rglob('*') if p.is_file() and p.name != 'result_files.json'})
    print(f"Observed {metrics['observed_fraction_in_interval']:.3f} in the {level:.0%} interval; G = {metrics['g_statistic']:.3f}", flush=True)
    print('Results:', output / 'results.json', flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir', type=Path, required=True)
    parser.add_argument('--case', required=True, help='Directory relative to study root')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--region', nargs=4, type=int, metavar=('ROW0', 'ROW1', 'COL0', 'COL1'))
    parser.add_argument('--quantity', choices=['mean_temperature', 'max_temperature', 'exceedance_fraction'], default='mean_temperature')
    parser.add_argument('--threshold-C', type=float, default=10.9)
    parser.add_argument('--grid', type=int, default=4, help='Patches per side used as covariates')
    parser.add_argument('--level', type=float, default=.9, help='Nominal prediction-interval probability')
    parser.add_argument('--control-fraction', type=float, default=.25)
    parser.add_argument('--n-estimators', type=int, default=500)
    parser.add_argument('--min-samples-leaf', type=int, default=5)
    parser.add_argument('--seed', type=int, default=20261214)
    parser.add_argument('--threads', type=int, default=4)
    run(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
