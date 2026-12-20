"""Conditional Gaussian KL coordinates and the bounded RUN_4 permeability prior."""

from __future__ import annotations

from dataclasses import dataclass
from math import log10

import numpy as np
from scipy.special import ndtr, ndtri, softmax

# Historical workbook conversion from hydraulic conductivity in m/s to k in m².
DIVISOR = 7_500_000.0
MU, SD = -3.0, 0.5
LOW, HIGH = -4.0, log10(0.05)
BOUNDS = (1.0e-4 / DIVISOR, 0.05 / DIVISOR)
LENGTH_M = 6337.862918938007
NOISE_SD = 0.5774912931730679


def bounded_log_conductivity(z):
    """Truncated-normal quantile of Phi(z), in log10(m/s)."""
    lo, hi = ndtr((LOW - MU) / SD), ndtr((HIGH - MU) / SD)
    return MU + SD * ndtri(lo + (hi - lo) * ndtr(z))


def _features(x, order):
    """Tensor factors for exp(-(x-y)^2/2), with distances in length units."""
    a = np.empty((len(x), order))
    a[:, 0] = np.exp(-0.5 * x * x)
    for j in range(1, order):
        a[:, j] = a[:, j - 1] * x / np.sqrt(j)
    # The omitted Gram matrix is PSD. Its largest diagonal bounds all entries.
    if np.max(np.abs(1 - np.sum(a * a, axis=1))) > 5.0e-12:
        raise ValueError("Gaussian feature truncation exceeds tolerance. Increase order or length.")
    return a


@dataclass(frozen=True)
class BoundedKL:
    """Linear-Gaussian proposal. Use full-draw likelihood weights for posterior estimates.

    Grid and well coordinates must have a common origin, in metres. Rows and
    columns are separate factors, so no dense grid covariance is allocated.
    """

    rows: np.ndarray
    cols: np.ndarray
    wells: np.ndarray
    observed: np.ndarray
    noise_sd: float
    mean: np.ndarray
    modes: np.ndarray
    eigenvalues: np.ndarray

    @classmethod
    def fit(cls, row_m, col_m, wells_rc_m, observed_log10_m2, *, length_m=LENGTH_M, noise_sd=NOISE_SD, order=18):
        r, c, xy, y = [np.asarray(a, dtype=float) for a in (row_m, col_m, wells_rc_m, observed_log10_m2)]
        if (
            r.ndim != 1
            or c.ndim != 1
            or y.ndim != 1
            or not y.size
            or xy.shape != (len(y), 2)
            or not all(np.isfinite(a).all() for a in (r, c, xy, y))
            or not 0 < noise_sd < np.inf
            or not 0 < length_m < np.inf
            or not isinstance(order, int)
            or not 1 <= order <= min(len(r), len(c))
            or np.any(np.diff(r) <= 0)
            or np.any(np.diff(c) <= 0)
        ):
            raise ValueError("Expected finite ordered axes, registered observations and positive scales")
        center = np.array([(r[0] + r[-1]) / 2, (c[0] + c[-1]) / 2])
        rows = _features((r - center[0]) / length_m, order)
        cols = _features((c - center[1]) / length_m, order)
        u, v = (_features(t, order) for t in ((xy - center) / length_m).T)
        wells = (u[:, :, None] * v[:, None, :]).reshape(len(y), -1)
        observed = y + log10(DIVISOR)
        # Work with y = mu + sd * Z + noise, then correct the likelihood below.
        a = SD * wells
        gain = np.linalg.solve(a @ a.T + noise_sd**2 * np.eye(len(y)), a).T
        mean = gain @ (observed - MU)
        root = np.linalg.cholesky(np.eye(order**2) - gain @ a)
        # Singular vectors of the *conditional* grid factor, via two small QR factors.
        gram_factor = np.kron(np.linalg.qr(rows, mode="r"), np.linalg.qr(cols, mode="r"))
        _, s, vt = np.linalg.svd(gram_factor @ root, full_matrices=False)
        modes = root @ vt.T
        return cls(rows, cols, wells, observed, noise_sd, mean, modes, s**2)

    @property
    def dimension(self):
        return len(self.mean)

    def latent(self, xi):
        """One vector produces one field. A prefix omits higher modes."""
        x = np.asarray(xi, dtype=float)
        if x.ndim != 1 or x.size > self.dimension or not np.isfinite(x).all():
            raise ValueError("Expected one finite KL coordinate vector")
        coef = self.mean + self.modes[:, : len(x)] @ x
        return self.rows @ coef.reshape(self.rows.shape[1], self.cols.shape[1]) @ self.cols.T

    def generate(self, xi):
        return 10.0 ** bounded_log_conductivity(self.latent(xi)) / DIVISOR

    def log_weights(self, coordinates):
        """Log of bounded observation likelihood divided by the working likelihood.

        Use the same weights across KL ranks, even if a well is outside the grid.
        Do not condition again on a truncated field.
        """
        x = np.asarray(coordinates, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError("Likelihood weights need complete finite coordinate vectors")
        z = self.wells @ self.mean + x @ (self.wells @ self.modes).T
        linear = self.observed - (MU + SD * z)
        bounded = self.observed - bounded_log_conductivity(z)
        return np.sum(linear**2 - bounded**2, axis=1) / (2 * self.noise_sd**2)

    def sample(self, n, seed):
        """Return iid proposal coordinates and normalized posterior importance weights."""
        if n < 1:
            raise ValueError("Need at least one sample")
        x = np.random.default_rng(seed).standard_normal((n, self.dimension))
        return x, softmax(self.log_weights(x))

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**{k: float(v) if k == "noise_sd" else v for k, v in data.items()})
