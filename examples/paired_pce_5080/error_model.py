"""NumPy-only input/error coupling. All discrepancies are PFLOTRAN minus 5080."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def weights_for(w, n):
    w = np.asarray(w, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or w.min() < 0 or not np.isclose(w.sum(), 1.):
        raise ValueError("Need one normalized, nonnegative likelihood weight per sample")
    return w/w.sum()


def average(a, w):
    return np.einsum("i,i...->...", w, a, dtype=float)


def error_maps(error, w, limit):
    """Weighted empirical signed quantiles and strict absolute error exceedance."""
    e = np.asarray(error, dtype=float)
    if e.ndim != 3 or not e.size or not np.isfinite(e).all() or not 0 < limit < np.inf:
        raise ValueError("Expected finite error fields and a positive threshold")
    w = weights_for(w, len(e))
    mu = average(e, w)
    order = np.argsort(e, axis=0)
    cumulative = np.cumsum(w[order], axis=0)
    sorted_e = np.take_along_axis(e, order, axis=0)
    result = dict(mean_C=mu, variance_C2=average((e-mu)**2, w),
                  probability_abs_gt=average(np.abs(e) > limit, w))
    for p in (5, 50, 95):
        i = np.argmax(cumulative >= p/100, axis=0)
        result[f"q{p:02d}_C"] = np.take_along_axis(sorted_e, i[None], axis=0)[0]
    return result


@dataclass(frozen=True)
class ErrorPCE:
    """First-order orthonormal Hermite products in selected one-based KL directions."""
    modes: tuple[int, ...]
    coefficients: np.ndarray
    condition: float

    @staticmethod
    def basis(x, modes):
        x = np.asarray(x, dtype=float)
        if (x.ndim != 2 or not x.size or not np.isfinite(x).all() or not len(modes)
                or len(set(modes)) != len(modes) or not set(modes) <= set(range(1, x.shape[1]+1))):
            raise ValueError("Invalid coordinates or KL modes")
        return np.column_stack((np.ones(len(x)), x[:, np.asarray(modes)-1]))

    @classmethod
    def fit(cls, x, low, high, modes):
        a = cls.basis(x, modes)
        lf, hf = np.asarray(low, float), np.asarray(high, float)
        if (lf.ndim != 3 or lf.shape != hf.shape or len(lf) != len(a) or not lf.size
                or not np.isfinite(lf).all() or not np.isfinite(hf).all()):
            raise ValueError("Need aligned, finite paired temperature fields")
        c, _, rank, s = np.linalg.lstsq(a, (hf-lf).reshape(len(a), -1), rcond=None)
        if rank != a.shape[1]:
            raise ValueError("Rank-deficient error design")
        return cls(tuple(modes), c.reshape(-1, *lf.shape[1:]), float(s[0]/s[-1]))

    def predict_error(self, x):
        return np.tensordot(self.basis(x, self.modes), self.coefficients, axes=1)

    def sobol(self):
        """First and total coincide for this linear model under the iid Gaussian proposal."""
        v = self.coefficients[1:]**2
        total = v.sum(axis=0)
        return np.divide(v, total, out=np.full_like(v, np.nan), where=total > 0)


def coupling_maps(k, low, error, weights, limit):
    """Use the same draws for every covariance. Keep the original 5080 fields unchanged."""
    k, low, error = (np.asarray(a, float) for a in (k, low, error))
    if (k.shape != low.shape or low.shape != error.shape or np.any(k <= 0)
            or not np.isfinite(k).all() or not np.isfinite(low).all()):
        raise ValueError("Match each error field to the same 5080 and positive permeability draw")
    maps = error_maps(error, weights, limit)
    w = weights_for(weights, len(error))
    dk = k-average(k, w)
    dl = low-average(low, w)
    de = error-maps["mean_C"]
    var_low = average(dl*dl, w)
    cross = 2*average(dl*de, w)
    maps.update(lgcnn_mean_C=average(low, w), lgcnn_variance_C2=var_low,
                twice_lgcnn_error_covariance_C2=cross,
                implied_variance_C2=var_low+maps["variance_C2"]+cross,
                local_k_error_covariance_m2_C=average(dk*de, w))
    for name, row in (("upstream", 8), ("downstream", 28)):
        maps[name+"_pump_k_error_covariance_m2_C"] = average(dk[:, row, 32, None, None]*de, w)
    return maps


def score(error, estimate, w):
    """Score only the signed discrepancy. A zero estimate is the raw 5080 baseline."""
    diff = np.asarray(estimate)-error
    w = weights_for(w, len(error))
    return dict(rmse_C=float(np.sqrt(average(np.mean(diff**2, axis=(1, 2)), w))),
                mae_C=float(average(np.mean(np.abs(diff), axis=(1, 2)), w)),
                max_abs_C=float(np.max(np.abs(diff))))
