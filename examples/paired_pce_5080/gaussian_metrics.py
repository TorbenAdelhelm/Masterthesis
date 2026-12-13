"""Weighted diagnostics for the Gaussian 5080 study. No model or solver calls."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label

from . import temperature_stats as stats
from .conditional_kl import SiteGrid
from subsurface_uq.sampling.bounded_kl import NOISE_SD
from subsurface_uq.sampling.training_compatibility import permeability_field_features

CELL = 5
LIMITS = (11.1, 11.6)
# Temperature and collocated permeability have parent origin (166, 166).
FULL = SiteGrid().output
PUMPS = SiteGrid().output_pumps
ROI = SiteGrid().roi
LOCAL = ((8, 32), (28, 32))


def descriptors(patch):
    row = permeability_field_features(patch, cell_size_m=CELL)
    a = np.log10(patch.astype(float))
    for lag in (1, 5, 10, 20, 40):
        for direction, field in (("row", a), ("col", a.T)):
            row[f"gamma_{direction}_{lag*CELL}m"] = float(
                .5*np.mean((field[lag:]-field[:-lag])**2))
    return row


def reference_patches(field):
    """Nonoverlapping windows in one archived Perlin field, independent of pump positions."""
    if field.ndim != 2 or field.shape[0] < 80 or field.shape[1] < 64:
        raise ValueError("Expected at least one 80 x 64 reference patch")
    return [descriptors(field[i:i+80, j:j+64])
            for i in range(0, field.shape[0]-79, 80)
            for j in range(0, field.shape[1]-63, 64)]


def compare_inputs(k, w, reference):
    generated = [descriptors(patch) for patch in k]
    rows = []
    for key in reference[0]:
        lo, med, hi = np.quantile([r[key] for r in reference], [.05, .5, .95])
        values = np.array([r[key] for r in generated])
        q05, q50, q95 = stats.quantiles(values, w)
        rows.append(dict(feature=key, reference_p05=lo, reference_median=med, reference_p95=hi,
                         p05=q05, median=q50, p95=q95,
                         outside_reference_90=w @ ((values < lo) | (values > hi))))
    return rows


def spectrum(fields, w):
    """Weighted sample PCA. Use the smaller draw Gram matrix rather than a cell covariance."""
    x = fields.reshape(len(w), -1).astype(float)
    x -= w @ x
    x *= np.sqrt(w[:, None])
    a = x if len(x) <= x.shape[1] else x.T
    eig = np.maximum(0., np.linalg.eigvalsh(a @ a.T)[::-1])
    if not eig.sum():
        return dict(pc1=None, n95=None, n99=None)
    c = np.cumsum(eig/eig.sum())
    return dict(pc1=float(c[0]), n95=int(np.searchsorted(c, .95)+1),
                n99=int(np.searchsorted(c, .99)+1))


def boundary(t, limit, pumps):
    """Detect 4-connected components containing a pump and touching any boundary."""
    # Use the same physical threshold precision as stats.fields on float32 output.
    components, _ = label(np.asarray(t, dtype=float) > limit)
    ids = components[tuple(np.asarray(pumps).T)]
    edge = np.concatenate((components[0], components[-1], components[:, 0], components[:, -1]))
    return np.isin(edge, ids[ids > 0]).any()


def reduction(log_k, q, w, sigma):
    """Expected fractional variance reduction for one independent noisy log10(k) reading."""
    if not 0 < sigma < np.inf:
        raise ValueError("Expected positive measurement noise")
    # Integrate the Gaussian mixture of hypothetical readings, with the original
    # ensemble masses. The likelihood uses a relative step in noise SD units.
    grid = np.arange(log_k.min()-9*sigma, log_k.max()+9*sigma, .05*sigma)
    mass = w * np.exp(-.5*((grid[:, None]-log_k)/sigma)**2)*(.05/np.sqrt(2*np.pi))
    centered = q - w @ q
    v = w @ centered**2
    expected = ((mass @ centered)**2 / mass.sum(axis=1)[:, None]).sum(axis=0)
    return np.divide(expected, v, out=np.full_like(v, np.nan), where=v > 0)


def nonlinear_skill(log_k, q, w):
    """Out-of-fold weighted R² from a single input. No tuning on evaluation rows."""
    if len(w) < 40:
        return np.full(q.shape[1], np.nan)
    pred = np.empty_like(q)
    for i in range(5):
        test = np.arange(len(w)) % 5 == i
        wt = w[~test] / w[~test].sum()
        x = log_k[~test]
        sd = np.sqrt(wt @ (x - wt @ x)**2)
        if sd == 0:
            return np.full(q.shape[1], np.nan)
        gram = np.exp(-((log_k[:, None] - x)/(.5*sd))**2)
        # Intercept is unpenalized. Symmetric form also permits zero row weights.
        system = (gram[~test]*wt[None, :] + .001*np.eye(len(wt)))
        fit = np.linalg.solve(system, np.column_stack((q[~test], np.ones(len(wt)))))
        sums = wt @ fit
        intercept = sums[:-1]/sums[-1]
        alpha = wt[:, None]*(fit[:, :-1]-fit[:, -1:]*intercept)
        pred[test] = intercept + gram[test] @ alpha
    var = w @ (q - w @ q)**2
    return 1-np.divide(w @ (pred-q)**2, var, out=np.full_like(var, np.nan), where=var > 0)


def outputs(t, w, pumps):
    """Tile field statistics to limit peak memory for 1,000–2,000 full maps."""
    pieces = []
    areas = np.zeros((len(w), len(LIMITS)))
    for start in range(0, t.shape[1], 16):
        maps, samples = stats.fields(t[:, start:start+16], w, LIMITS, CELL)
        areas += samples["area_m2"]
        pieces.append(maps)
    maps = {key: np.concatenate([block[key] for block in pieces], axis=-2)
            for key in pieces[0] if key != "thresholds_C"}
    maps["thresholds_C"] = np.asarray(LIMITS)
    hits = np.array([[boundary(a, limit, pumps) for limit in LIMITS] for a in t])
    samples = dict(weights=w, peak_C=t.max(axis=(1, 2)).astype(float),
                   area_m2=areas, pump_connected_edge=hits)
    report = stats.summary(maps, samples)
    report["peak_C"].update(mean_mcse=stats.mean_mcse(samples["peak_C"], w))
    for j, entry in enumerate(report["areas"]):
        entry.update(edge_probability=float(w @ hits[:, j]),
                     mean_mcse_m2=stats.mean_mcse(areas[:, j], w))
    return maps, samples, report


def analyze(k, t, w, reference, grid=SiteGrid()):
    """Keep the original 80 x 64 experiment separate from the complete native output."""
    if k.shape != t.shape or k.shape != (len(w), *grid.output):
        raise ValueError("Unaligned fields")
    region = (slice(None), *grid.roi)
    kr, tr = k[region], t[region]
    maps, samples, full = outputs(t, w, grid.output_pumps)
    roi_maps, roi_samples, roi = outputs(tr, w, LOCAL)
    # Use double precision when computing centered residuals and convergence.
    convergence = stats.convergence(tr.astype(float), roi_maps, roi_samples)
    log_k = np.log10(kr.astype(float))
    x = log_k[:, 8, 32]
    q = np.column_stack((samples["peak_C"], samples["area_m2"]))
    mu, sd, zk = stats.standardized(log_k, w)
    _, _, zq = stats.standardized(q, w)
    maps.update(roi_log10_k_mean=mu, roi_log10_k_sd=sd,
                roi_log10_k_vs_full_qoi_r=np.tensordot((w[:, None]*zq).T, zk, axes=1))
    response = []
    for site, values in (("upstream", x), ("downstream", log_k[:, 28, 32]),
                         ("corner", log_k[:, 0, 0])):
        skill = nonlinear_skill(values, q, w)
        base = reduction(values, q, w, NOISE_SD)
        precise = reduction(values, q, w, .1)
        for j, name in enumerate(("peak_C", "area_gt_11.1_m2", "area_gt_11.6_m2")):
            response.append(dict(site=site, full_qoi=name, kernel_ridge_r2=skill[j],
                                 reduction_pilot=base[j], reduction_sd_0_1=precise[j]))
    report = dict(full=full, roi=roi, roi_log10_k=spectrum(log_k, w),
                  roi_temperature=spectrum(tr, w),
                  pump_correlation=float(w @ (zk[:, 8, 32]*zk[:, 28, 32])),
                  original_area_gt_14000_probability=float(w @ (roi_samples["area_m2"][:, 0] > 14000)),
                  full_peak_gt_14_probability=float(w @ (samples["peak_C"] > 14.)))
    samples.update(roi_area_m2=roi_samples["area_m2"], roi_peak_C=roi_samples["peak_C"],
                   roi_edge=roi_samples["pump_connected_edge"])
    return report, maps, samples, compare_inputs(kr, w, reference), response, convergence
