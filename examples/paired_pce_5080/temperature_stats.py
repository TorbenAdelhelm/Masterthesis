"""Posterior statistics for aligned 5080 draws. The first axis indexes draws."""
from __future__ import annotations

import numpy as np

from .error_model import average, weights_for


def quantiles(values, w):
    """Weighted empirical inverse CDF. Bound working memory for field sorts."""
    flat = values.reshape(len(w), -1)
    result = np.empty((3, flat.shape[1]))
    for start in range(0, flat.shape[1], 256):
        block = flat[:, start:start+256]
        order = np.argsort(block, axis=0)
        cdf = np.cumsum(w[order], axis=0)
        for row, q in zip(result, (.05, .50, .95)):
            rank = np.argmax(cdf >= q, axis=0)
            col = np.arange(len(rank))
            row[start:start+len(col)] = block[order[rank, col], col]
    return result.reshape(3, *values.shape[1:])


def centered(values, w):
    # Subtract an anchor first so even a constant non-integer field has exactly zero SD.
    delta = values-values[0]
    offset = average(delta, w)
    return values[0]+offset, delta-offset


def describe(values, w):
    mu, residual = centered(values, w)
    variance = average(residual**2, w)
    low, median, high = quantiles(values, w)
    return dict(mean=mu, variance=variance, sd=np.sqrt(variance),
                q05=low, q50=median, q95=high)


def fields(t, weights, limits, cell_m):
    """Summarize absolute temperatures and strict exceedances in the observed ROI."""
    t = np.asarray(t, float)
    limits = np.asarray(limits, float)
    if (t.ndim != 3 or not t.size or not np.isfinite(t).all()
            or limits.ndim != 1 or not limits.size or not np.isfinite(limits).all()
            or np.unique(limits).size != limits.size or not 0 < cell_m < np.inf):
        raise ValueError("Need finite temperature fields, distinct thresholds and positive cell size")
    w = weights_for(weights, len(t))
    stats = describe(t, w)
    maps = {key+("_C2" if key == "variance" else "_C"): a for key, a in stats.items()}
    probabilities, areas = [], []
    for threshold in limits:
        mask = t > threshold
        probabilities.append(average(mask, w))
        areas.append(mask.sum(axis=(1, 2))*cell_m**2)
    maps.update(thresholds_C=limits, probability_gt=np.stack(probabilities))
    # Area and peak are nonlinear. Compute them separately for every realization.
    samples = dict(weights=w, peak_C=t.max(axis=(1, 2)), area_m2=np.column_stack(areas))
    return maps, samples


def summary(maps, samples):
    def stats(x):
        return {key: float(value) for key, value in describe(x, samples["weights"]).items()}

    return dict(mean_cell_variance_C2=float(maps["variance_C2"].mean()),
                peak_C=stats(samples["peak_C"]),
                areas=[dict(threshold_C=float(limit), area_m2=stats(area))
                       for limit, area in zip(maps["thresholds_C"], samples["area_m2"].T)])


def rms(a):
    return float(np.sqrt(np.mean(a**2)))


def mean_mcse(values, w):
    """First-order Monte Carlo SE of a self-normalized mean for iid proposal draws."""
    return float(np.linalg.norm(w*centered(values, w)[1]))


def convergence(t, maps, samples):
    """Nested self-normalized prefixes. Differences to the full sample are descriptive."""
    w, peak, areas = (samples[k] for k in ("weights", "peak_C", "area_m2"))
    rows = []
    sizes = [2**j for j in range(1, len(w).bit_length()) if 2**j < len(w)]
    for n in [*sizes, len(w)]:
        if w[:n].sum() == 0:
            continue
        v = w[:n]/w[:n].sum()
        mu, residual = centered(t[:n], v)
        squared = residual**2
        var = average(squared, v)
        spatial_mcse = mean_mcse(squared.mean(axis=(1, 2)), v)
        for j, threshold in enumerate(maps["thresholds_C"]):
            prob = average(t[:n] > threshold, v)
            rows.append(dict(draws=n, ess=1/(v@v), max_weight=v.max(),
                             mean_cell_variance_C2=var.mean(), mean_peak_C=v@peak[:n],
                             mean_cell_variance_mcse_C2=spatial_mcse,
                             peak_mean_mcse_C=mean_mcse(peak[:n], v),
                             threshold_C=threshold, mean_area_m2=v@areas[:n, j],
                             area_mean_mcse_m2=mean_mcse(areas[:n, j], v),
                             mean_map_rmse_C=rms(mu-maps["mean_C"]),
                             variance_map_rmse_C2=rms(var-maps["variance_C2"]),
                             probability_map_rmse=rms(prob-maps["probability_gt"][j])))
    return rows


def standardized(a, w):
    mu, dx = centered(a, w)
    sd = np.sqrt(average(dx**2, w))
    z = np.divide(dx, sd, out=np.full_like(dx, np.nan), where=sd > 0)
    return mu, sd, z


def sensitivity(k, t, x, samples):
    """Weighted marginal Pearson correlations, undefined for constant outputs or inputs."""
    w = samples["weights"]
    log_k = np.log10(np.asarray(k, float))
    mu_k, sd_k, z_k = standardized(log_k, w)
    _, _, z_t = standardized(t, w)
    _, _, z_x = standardized(x, w)
    # Use one aligned sample per product. No independence assumption on the posterior.
    modes = (z_x*w[:, None]).T
    maps = dict(log10_k_mean=mu_k, log10_k_sd=sd_k,
                local_log10_k_temperature_r=average(z_k*z_t, w),
                kl_temperature_r=np.tensordot(modes, z_t, axes=1))
    qoi = np.column_stack((samples["peak_C"], samples["area_m2"]))
    _, _, z_qoi = standardized(qoi, w)
    corr = np.tensordot((z_qoi*w[:, None]).T, z_k, axes=1)
    maps.update(log10_k_peak_r=corr[0], log10_k_area_r=corr[1:])
    return maps, modes@z_qoi


def comparison(t, pred, direct, approx, w):
    """Same weights, grid and draws on both sides. Score pointwise and distribution errors."""
    m0 = direct["variance_C2"].mean()
    return dict(rmse_C=float(np.sqrt(w@np.mean((pred-t)**2, axis=(1, 2)))),
                mean_map_rmse_C=rms(approx["mean_C"]-direct["mean_C"]),
                variance_map_rmse_C2=rms(approx["variance_C2"]-direct["variance_C2"]),
                variance_ratio=float(approx["variance_C2"].mean()/m0) if m0 else None,
                quantile_map_rmse_C={q: rms(approx[q]-direct[q]) for q in
                                     ("q05_C", "q50_C", "q95_C")},
                probability_map_rmse=[rms(a-b) for a, b in
                                      zip(approx["probability_gt"], direct["probability_gt"])])
