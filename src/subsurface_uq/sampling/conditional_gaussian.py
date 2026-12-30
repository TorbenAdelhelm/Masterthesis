"""Borehole conditioning of Gaussian random fields by kriging the residual.

Conditional simulation in the classical form (Journel and Huijbregts 1978,
Chilès and Delfiner 2012, Ch. 7): draw an unconditional field ``z`` with the
prior covariance, then add the simple-kriging interpolant of the misfit at the
boreholes,

``z_c(x) = z(x) + c(x)^T C^{-1} (z_obs - z(x_obs))``.

``C`` is the prior covariance between boreholes and ``c(x)`` the covariance
between ``x`` and the boreholes. ``z_c`` honours the borehole values exactly
(up to the nugget) and follows the Gaussian conditional law given them. The
kriging mean ``c(x)^T C^{-1} z_obs`` and the kriging standard deviation are
returned as well, since they are the deterministic "best guess" field and its
uncertainty map.

The prior is a stationary, unit-variance Gaussian field. Its correlation can be
passed as a function of the row and column offsets in metres (for example
``PermeabilityPrior.correlation``); the default is the separable
squared-exponential correlation

``rho(dr, dc) = exp(-dr^2 / (2 l_r^2) - dc^2 / (2 l_c^2))``,

which is the covariance of white noise convolved with a Gaussian kernel, as
drawn by ``examples/pflotran_5080/domain_study.py``. A non-Gaussian marginal
(e.g. a truncated normal for log10 k) is applied afterwards by a monotone
transform of the conditioned latent field, and the borehole values are mapped
to the latent scale with the inverse of that transform.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray


def squared_exponential_correlation(
    d_row_m: Array | float, d_col_m: Array | float, scales_m: tuple[float, float]
) -> Array:
    """Separable squared-exponential correlation for offsets in metres."""
    l_r, l_c = (float(s) for s in scales_m)
    if l_r <= 0.0 or l_c <= 0.0:
        raise ValueError("correlation lengths must be positive")
    return np.exp(-0.5 * (np.asarray(d_row_m) / l_r) ** 2 - 0.5 * (np.asarray(d_col_m) / l_c) ** 2)


@dataclass
class KrigingConditioner:
    """Condition unit-variance latent Gaussian fields on borehole cells.

    Parameters
    ----------
    shape:
        Grid shape ``(H, W)``.
    cell_size_m:
        Cell size in metres.
    scales_m:
        Correlation lengths ``(l_row, l_col)`` in metres.
    observation_indices:
        Borehole cells ``[n, 2]`` as (row, col).
    observation_scores:
        Latent (standard normal) values at the boreholes ``[n]``.
    nugget:
        Small relative variance added to the diagonal of ``C`` for numerical
        stability. The squared-exponential kernel is very smooth, so ``C`` is
        ill-conditioned for boreholes much closer than one correlation length.
    correlation:
        Correlation ``rho(d_row_m, d_col_m)`` of the prior; ``None`` selects the
        separable squared-exponential kernel with ``scales_m``.
    """

    shape: tuple[int, int]
    cell_size_m: float
    scales_m: tuple[float, float]
    observation_indices: Array
    observation_scores: Array
    nugget: float = 1e-6
    correlation: Callable[[Array, Array], Array] | None = None
    _weights: Array = field(init=False, repr=False)
    _cells: Array = field(init=False, repr=False)
    _scores: Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        h, w = (int(v) for v in self.shape)
        cells = np.asarray(self.observation_indices)
        if cells.ndim != 2 or cells.shape[1] != 2 or cells.shape[0] == 0:
            raise ValueError("observation_indices must have shape [n,2] with n >= 1")
        if not np.array_equal(cells, np.rint(cells)):
            raise ValueError("observation_indices must be integer grid cells")
        cells = np.rint(cells).astype(np.int64)
        if np.any(cells < 0) or np.any(cells[:, 0] >= h) or np.any(cells[:, 1] >= w):
            raise ValueError("observation cell outside the grid")
        if len({tuple(c) for c in cells.tolist()}) != len(cells):
            raise ValueError("duplicate observation cells are not supported")
        scores = np.asarray(self.observation_scores, dtype=np.float64).reshape(-1)
        if scores.shape[0] != cells.shape[0] or not np.all(np.isfinite(scores)):
            raise ValueError("one finite latent score is required per observation")
        if self.cell_size_m <= 0.0 or self.nugget < 0.0:
            raise ValueError("cell_size_m must be positive and nugget non-negative")

        dx = float(self.cell_size_m)
        d_r = (cells[:, None, 0] - cells[None, :, 0]) * dx
        d_c = (cells[:, None, 1] - cells[None, :, 1]) * dx
        cov_obs = self._rho(d_r, d_c)
        cov_obs[np.diag_indices_from(cov_obs)] += self.nugget
        cross = self._cross(cells)  # [n, H, W]
        inverse = np.linalg.inv(cov_obs)
        # Kriging weight fields lambda_i(x) = sum_j c_j(x) (C^{-1})_{ji}, shape [n, H, W].
        self._weights = np.tensordot(inverse, cross, axes=([0], [0]))
        self._cells = cells
        self._scores = scores

    def _rho(self, d_row_m: Array | float, d_col_m: Array | float) -> Array:
        if self.correlation is not None:
            return np.array(self.correlation(np.asarray(d_row_m), np.asarray(d_col_m)), dtype=np.float64)
        return squared_exponential_correlation(d_row_m, d_col_m, self.scales_m)

    def _cross(self, cells: Array) -> Array:
        """Correlation between every borehole and every grid cell, ``[n, H, W]``."""
        h, w = self.shape
        dx = float(self.cell_size_m)
        rows = (np.arange(h)[None, :] - cells[:, 0:1]) * dx
        cols = (np.arange(w)[None, :] - cells[:, 1:2]) * dx
        if self.correlation is not None:
            return self._rho(rows[:, :, None], cols[:, None, :])
        # The squared-exponential kernel separates into a row and a column factor.
        return self._rho(rows, 0.0)[:, :, None] * self._rho(0.0, cols)[:, None, :]

    @property
    def n_observations(self) -> int:
        return int(self._cells.shape[0])

    @property
    def cells(self) -> Array:
        return self._cells.copy()

    def kriging_mean(self) -> Array:
        """Simple-kriging mean of the latent field (prior mean 0), ``[H, W]``."""
        return np.tensordot(self._scores, self._weights, axes=1)

    def kriging_std(self) -> Array:
        """Simple-kriging standard deviation of the latent field, ``[H, W]``."""
        explained = np.einsum("nhw,nhw->hw", self._weights, self._cross(self._cells))
        return np.sqrt(np.clip(1.0 - explained, 0.0, None))

    def condition(self, latent: Array) -> Array:
        """Condition one unconditional latent field ``[H, W]`` on the boreholes."""
        z = np.asarray(latent, dtype=np.float64)
        if z.shape != tuple(self.shape):
            raise ValueError(f"latent field must have shape {tuple(self.shape)}, got {z.shape}")
        misfit = self._scores - z[self._cells[:, 0], self._cells[:, 1]]
        return z + np.tensordot(misfit, self._weights, axes=1)
