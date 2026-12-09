"""Regression PCE for paired high- and low-fidelity fields on nested designs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .basis import evaluate_orthonormal_hermite, total_degree_indices


def _fit(x, y, degree):
    indices = total_degree_indices(x.shape[1], degree)
    design = evaluate_orthonormal_hermite(x, indices)
    if len(design) < len(indices):
        raise ValueError(f"Underdetermined PCE: {len(design)} samples for {len(indices)} terms")
    c, _, rank, singular = np.linalg.lstsq(design, y.reshape(len(x), -1), rcond=None)
    if rank != len(indices):
        raise ValueError("Rank-deficient PCE design")
    return c.reshape((len(indices), *y.shape[1:])), float(singular[0] / singular[-1])


@dataclass(frozen=True)
class PairedHermitePCE:
    """A low-order field correction on a subset of a larger low-fidelity design.

    high[j] and low[paired[j]] must be responses to precisely the same input.
    All spatial axes are retained. The analytic moments assume iid N(0,1)
    coordinates. They describe the polynomial, without a model-error term.
    """
    indices: np.ndarray
    low: np.ndarray
    discrepancy: np.ndarray
    direct: np.ndarray
    condition_numbers: tuple[float, float]

    @classmethod
    def fit(cls, coordinates, low, paired, high, *, degree=2, correction_degree=1):
        x = np.asarray(coordinates, dtype=float)
        lf, hf = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        ids = np.asarray(paired)
        if x.ndim != 2 or not x.size or lf.ndim < 1 or len(lf) != len(x):
            raise ValueError("Need one response per coordinate vector")
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                or len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= len(x)).any()):
            raise ValueError("Paired indices must be distinct valid integers")
        if hf.shape != (len(ids), *lf.shape[1:]) or not all(np.isfinite(a).all() for a in (lf, hf, x)):
            raise ValueError("Expected finite, aligned high- and low-fidelity targets")
        if not 0 <= correction_degree <= degree:
            raise ValueError("Require 0 <= correction degree <= low-fidelity degree")
        base, cond_l = _fit(x, lf, degree)
        delta, cond_d = _fit(x[ids], hf - lf[ids], correction_degree)
        direct, _ = _fit(x[ids], hf, correction_degree)
        indices = total_degree_indices(x.shape[1], degree)
        if not np.array_equal(indices[:len(delta)], total_degree_indices(x.shape[1], correction_degree)):
            raise RuntimeError("Polynomial bases must be nested")
        return cls(indices, base, delta, direct, (cond_l, cond_d))

    @property
    def corrected(self):
        c = self.low.copy()
        c[:len(self.discrepancy)] += self.discrepancy
        return c

    def predict(self, coordinates, coefficients=None):
        c = self.corrected if coefficients is None else coefficients
        basis = evaluate_orthonormal_hermite(coordinates, self.indices[:len(c)])
        return np.tensordot(basis, c, axes=(1, 0))

    def moments(self):
        c = self.corrected
        return c[0], np.sum(c[1:]**2, axis=0)

    def variance_components(self):
        """Contributions of low model, correction, and twice their covariance."""
        a, b = self.low[1:], self.discrepancy[1:]
        return np.sum(a*a, axis=0), np.sum(b*b, axis=0), 2*np.sum(a[:len(b)]*b, axis=0)
