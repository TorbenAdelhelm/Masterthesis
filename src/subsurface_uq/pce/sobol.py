"""Sobol sensitivity indices read directly from PCE coefficients (Sudret 2008).

For an orthonormal PCE ``Y = sum_a c_a psi_a(xi)`` the output variance is
``D = sum_{a != 0} c_a^2``. Each term belongs to the set of inputs whose
multi-index entry is non-zero, so variance shares follow by summing squared
coefficients:

* first-order index ``S_i``: terms that depend on ``xi_i`` only,
* total index ``S_Ti``: every term that depends on ``xi_i`` at all,
* interaction share: ``1 - sum_i S_i``.

No extra model runs are needed once the PCE is fitted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class SobolIndices:
    first_order: Array
    total: Array
    variance: float

    @property
    def interaction_share(self) -> float:
        return float(max(0.0, 1.0 - float(np.sum(self.first_order))))

    def ranking(self) -> Array:
        """Input indices sorted by decreasing total index."""
        return np.argsort(-self.total, kind="stable")

    def to_dict(self) -> dict[str, object]:
        return {
            "first_order": self.first_order.tolist(),
            "total": self.total.tolist(),
            "variance": self.variance,
            "interaction_share": self.interaction_share,
            "ranking_by_total": self.ranking().tolist(),
        }


def sobol_from_coefficients(multi_indices: Array, coefficients: Array) -> SobolIndices:
    """Compute first-order and total Sobol indices of an orthonormal PCE."""
    alpha = np.asarray(multi_indices, dtype=np.int64)
    coeff = np.asarray(coefficients, dtype=np.float64)
    if alpha.ndim != 2 or coeff.ndim != 1 or alpha.shape[0] != coeff.shape[0]:
        raise ValueError("multi_indices must be [P,m] and coefficients [P]")
    active = alpha != 0
    nonconstant = np.any(active, axis=1)
    if int(np.count_nonzero(~nonconstant)) != 1:
        raise ValueError("PCE basis must contain exactly one constant term")
    squared = coeff**2
    variance = float(np.sum(squared[nonconstant]))
    dimension = alpha.shape[1]
    if variance <= 0.0:
        zeros = np.zeros(dimension)
        return SobolIndices(first_order=zeros, total=zeros.copy(), variance=0.0)
    n_active = np.count_nonzero(active, axis=1)
    first = np.array([
        np.sum(squared[active[:, i] & (n_active == 1)]) for i in range(dimension)
    ]) / variance
    total = np.array([np.sum(squared[active[:, i]]) for i in range(dimension)]) / variance
    return SobolIndices(first_order=first, total=total, variance=variance)


def pce_sobol_indices(model) -> SobolIndices:
    """Sobol indices of a fitted :class:`PolynomialChaosRegressor`."""
    if getattr(model, "coefficients_", None) is None:
        raise RuntimeError("PCE must be fitted before computing Sobol indices")
    return sobol_from_coefficients(model.multi_indices_, model.coefficients_)
