"""Split-calibrated simultaneous bands for an exchangeable model-output ensemble.

No Gaussian output assumption or independent-pixel assumption is made. Coverage
concerns a new frozen-model output under this *same* conditional input law;
it is not calibration of the LGCNN against physical truth.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest


def calibration_rank(n, alpha):
    if not isinstance(n, int) or n < 1 or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Positive calibration size and 0 < alpha < 1 required")
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        raise ValueError("Too few calibration fields for a finite band at this coverage")
    return k


def ensemble_split(n, fit_fraction=0.4, calibration_fraction=0.3, seed=20261116):
    if not 0 < fit_fraction < 1 or not 0 < calibration_fraction < 1 or fit_fraction + calibration_fraction >= 1:
        raise ValueError("Fit and calibration fractions must leave a test set")
    nf, nc = int(n * fit_fraction), int(n * calibration_fraction)
    if nf < 2 or nc < 2 or n - nf - nc < 2:
        raise ValueError("At least two complete fields required in every split")
    ids = np.random.default_rng(seed).permutation(n)
    return tuple(np.sort(v) for v in (ids[:nf], ids[nf : nf + nc], ids[nf + nc :]))


def _coverage(values):
    n, count = len(values), int(np.sum(values))
    interval = binomtest(count, n).proportion_ci(method="exact")
    return dict(count=count, n=n, fraction=count / n, ci95=[float(interval.low), float(interval.high)])


def simultaneous_bands(
    source,
    *,
    alpha=0.05,
    fit_fraction=0.4,
    calibration_fraction=0.3,
    scale_floor_C=0.01,
    seed=20261116,
    tile_rows=16,
    progress=None,
):
    """Fit location/scale, calibrate field maxima, then evaluate untouched fields.

    All numerical reductions use the full native grid. Memory consists of a few
    native maps and N_cal × tile_rows × width; no N × height × width copy is made.
    The same calibration order statistic produces comparison pointwise bands.
    """
    if source.ndim != 3 or not min(source.shape) > 0 or not np.isfinite(scale_floor_C) or scale_floor_C <= 0:
        raise ValueError("A full field ensemble and positive scale floor are required")
    if not isinstance(tile_rows, int) or tile_rows < 1:
        raise ValueError("Positive tile size required")
    fit, calibration, test = ensemble_split(len(source), fit_fraction, calibration_fraction, seed)
    rank = calibration_rank(len(calibration), alpha)
    shape = source.shape[1:]
    center, m2 = np.zeros(shape), np.zeros(shape)
    for seen, i in enumerate(fit, 1):
        field = np.asarray(source[i], float)
        if not np.isfinite(field).all():
            raise ValueError("Nonfinite fitting field")
        difference = field - center
        center += difference / seen
        m2 += difference * (field - center)
        if progress and seen % 25 == 0:
            progress("fit", seen / len(fit))
    sd = np.sqrt(np.maximum(m2 / (len(fit) - 1), 0))
    del m2
    scale = np.maximum(sd, scale_floor_C)
    point_radius = np.empty(shape)
    maxima = np.zeros(len(calibration))
    for start in range(0, shape[0], tile_rows):
        stop = min(start + tile_rows, shape[0])
        block = np.asarray(source[calibration, start:stop, :], float)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite calibration field")
        block -= center[None, start:stop, :]
        np.abs(block, out=block)
        maxima = np.maximum(maxima, np.max(block / scale[None, start:stop, :], axis=(1, 2)))
        block.partition(rank - 1, axis=0)
        point_radius[start:stop] = block[rank - 1]
        if progress:
            progress("calibration", stop / shape[0])
    cutoff = float(np.partition(maxima, rank - 1)[rank - 1])
    radius = cutoff * scale
    # Monotonicity of the same order statistic ensures simultaneous bands contain
    # the pointwise comparison bands (up to floating arithmetic).
    if np.any(point_radius > radius + 1e-10):
        raise ArithmeticError("Simultaneous radius unexpectedly narrower than pointwise radius")
    point_cover, simultaneous_cover, point_fraction, simultaneous_fraction, scores = [], [], [], [], []
    point_counts = np.zeros(shape, np.uint32)
    for j, i in enumerate(test):
        residual = np.abs(np.asarray(source[i], float) - center)
        if not np.isfinite(residual).all():
            raise ValueError("Nonfinite test field")
        point_ok, simultaneous_ok = residual <= point_radius + 1e-12, residual <= radius + 1e-12
        point_counts += point_ok
        point_cover.append(bool(point_ok.all()))
        simultaneous_cover.append(bool(simultaneous_ok.all()))
        point_fraction.append(float(point_ok.mean()))
        simultaneous_fraction.append(float(simultaneous_ok.mean()))
        scores.append(float(np.max(residual / scale)))
        if progress and (j + 1) % 25 == 0:
            progress("test", (j + 1) / len(test))
    statistics = dict(
        n=len(source),
        shape=list(shape),
        alpha=alpha,
        target_coverage=1 - alpha,
        seed=seed,
        fit_ids=fit.tolist(),
        calibration_ids=calibration.tolist(),
        test_ids=test.tolist(),
        calibration_rank=rank,
        maximum_standardized_residual_cutoff=cutoff,
        scale_floor_C=scale_floor_C,
        calibration_scores=maxima.tolist(),
        test_scores=scores,
        pointwise_whole_field_coverage=_coverage(point_cover),
        simultaneous_whole_field_coverage=_coverage(simultaneous_cover),
        pointwise_mean_cell_coverage=float(np.mean(point_fraction)),
        simultaneous_mean_cell_coverage=float(np.mean(simultaneous_fraction)),
        pointwise_mean_width_C=float(2 * point_radius.mean()),
        simultaneous_mean_width_C=float(2 * radius.mean()),
        test_pointwise_covered=point_cover,
        test_simultaneous_covered=simultaneous_cover,
        test_pointwise_cell_fraction=point_fraction,
        test_simultaneous_cell_fraction=simultaneous_fraction,
        definitions=dict(
            score="Per field, max over all native cells of |T−fit mean| / max(fit sample SD, scale_floor_C).",
            quantile="k=ceil((N_cal+1)(1−alpha)); use k-th calibration order statistic without interpolation.",
            pointwise="At each cell separately, the same k-th order statistic of absolute calibration residuals. No Gaussian approximation.",
            simultaneous="One cutoff from per-field maxima; the event is containment of all native temperature cells at once.",
            validity="Split-conformal marginal coverage over exchangeable calibration/new model fields, with independent fitting fields and fixed case/full domain. Not conditional-on-calibration coverage, physical validation or a confidence interval on the ensemble mean.",
            scope="Conditional-input uncertainty through frozen weights only. Never pool cases, pixels or split identities as independent truth trials.",
        ),
    )
    products = dict(
        fit_mean_temperature_C=center,
        fit_sd_C=sd,
        simultaneous_lower_C=center - radius,
        simultaneous_upper_C=center + radius,
        pointwise_lower_C=center - point_radius,
        pointwise_upper_C=center + point_radius,
        test_pointwise_cell_coverage=point_counts / len(test),
    )
    return statistics, products
