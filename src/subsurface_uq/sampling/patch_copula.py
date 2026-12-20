"""Reduced Gaussian copula for pump-relative permeability patches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import truncnorm


@dataclass(frozen=True)
class PatchCopula:
    """Truncated lognormal marginal with a low-rank unit-diagonal Gaussian driver.

    The marginal and uncentered score second moment are fitted on training
    patches only. Normalizing the truncated KL factors row by row keeps every
    generated cell marginal standard Gaussian before the inverse transform.
    """

    bounds: np.ndarray
    mu: float
    sigma: float
    modes: np.ndarray
    retained: float
    tail: float

    @classmethod
    def fit(cls, patches, bounds_m2, dimension):
        k = np.asarray(patches, dtype=float)
        bounds = np.asarray(bounds_m2, dtype=float)
        if (
            k.ndim != 3
            or not 1 <= dimension < len(k)
            or bounds.shape != (2,)
            or not np.isfinite(bounds).all()
            or not 0 < bounds[0] < bounds[1]
        ):
            raise ValueError("Invalid training patches, dimension or permeability bounds")
        if not np.isfinite(k).all() or k.min() < bounds[0] * (1 - 1e-6) or k.max() > bounds[1] * (1 + 1e-6):
            raise ValueError("Permeability outside specified bounds")
        y = np.log10(np.clip(k, *bounds))
        if y.std() < 1e-10:
            raise ValueError("Constant permeability cannot define a copula")
        lo, hi = np.log10(bounds)
        mean, var = y.mean(), y.var()

        def loss(theta):
            m, log_sd = theta
            s = np.exp(log_sd)
            mass = ndtr((hi - m) / s) - ndtr((lo - m) / s)
            return log_sd + np.log(mass) + 0.5 * (var + (mean - m) ** 2) / s**2

        result = minimize(
            loss,
            [mean, np.log(np.sqrt(var))],
            method="L-BFGS-B",
            bounds=[(lo, hi), (np.log(1e-5), np.log(100 * (hi - lo)))],
        )
        if not result.success:
            raise RuntimeError(f"Truncated-normal fit failed: {result.message}")
        mu, sigma = result.x[0], np.exp(result.x[1])
        tail = 0.5 / y.size
        scores = cls._score(k, bounds, mu, sigma, tail).reshape(len(k), -1)
        # Work with the smaller sample Gram matrix instead of a cell covariance.
        vals, vecs = np.linalg.eigh(scores @ scores.T / len(k))
        vals, vecs = vals[::-1], vecs[:, ::-1]
        if vals[dimension - 1] <= vals[0] * 1e-12:
            raise ValueError("Insufficient independent score directions")
        factors = scores.T @ vecs[:, :dimension] / np.sqrt(len(k))
        row_sd = np.linalg.norm(factors, axis=1, keepdims=True)
        if np.any(row_sd < 1e-12):
            raise ValueError("Degenerate retained variance at a grid cell")
        modes = (factors / row_sd).reshape(*k.shape[1:], dimension)
        return cls(bounds, float(mu), float(sigma), modes, float(vals[:dimension].sum() / vals.sum()), tail)

    @staticmethod
    def _score(k, bounds, mu, sigma, tail):
        a, b = (np.log10(bounds) - mu) / sigma
        p = truncnorm.cdf(np.log10(np.clip(k, *bounds)), a, b, loc=mu, scale=sigma)
        return ndtri(np.clip(p, tail, 1 - tail))

    @property
    def dimension(self):
        return self.modes.shape[-1]

    def project(self, patches):
        k = np.asarray(patches, dtype=float)
        if (
            k.ndim != 3
            or k.shape[1:] != self.modes.shape[:2]
            or not np.isfinite(k).all()
            or k.min() < self.bounds[0] * (1 - 1e-6)
            or k.max() > self.bounds[1] * (1 + 1e-6)
        ):
            raise ValueError("Invalid shape or permeability outside fitted bounds")
        scores = self._score(k, self.bounds, self.mu, self.sigma, self.tail)
        basis = self.modes.reshape(-1, self.dimension)
        return np.linalg.lstsq(basis, scores.reshape(len(k), -1).T, rcond=None)[0].T

    def generate(self, coordinates):
        x = np.asarray(coordinates, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError("Expected finite [draws, dimension] coordinates")
        z = np.einsum("nd,ijd->nij", x, self.modes)
        a, b = (np.log10(self.bounds) - self.mu) / self.sigma
        y = truncnorm.ppf(ndtr(z), a, b, loc=self.mu, scale=self.sigma)
        return np.clip(10**y, *self.bounds)

    def condition_one(self, coordinates, cell, permeability):
        """Condition iid standard normals on one exact interior observation."""
        x = np.asarray(coordinates, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError("Expected finite [draws, dimension] coordinates")
        if not self.bounds[0] < permeability < self.bounds[1]:
            raise ValueError("An exact observation must lie inside the marginal bounds")
        if len(cell) != 2 or any(i < 0 or i >= n for i, n in zip(cell, self.modes.shape, strict=False)):
            raise ValueError("Observation outside patch")
        v = self.modes[tuple(cell)]
        score = self._score(permeability, self.bounds, self.mu, self.sigma, 0.0)
        if not np.isfinite(score):
            raise ValueError("Cannot represent the observation at numerical precision")
        return x + np.outer(score - x @ v, v)
