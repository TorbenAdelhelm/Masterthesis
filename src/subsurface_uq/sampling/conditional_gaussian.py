"""Separable simulation conditional on noisy boreholes under the RUN_4 prior."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .bounded_kl import DIVISOR, MU, SD, NOISE_SD, bounded_log_conductivity
from .separable_gaussian import gaussian_factor_at


class ConditionalGaussian:
    """Draw the whole parent and all wells jointly, with no fixed KL rank.

    First use the Gaussian observation equation to condition the random
    coefficients by conditional simulation. Correct for the bounded observation
    equation with an importance ratio evaluated at those same latent wells.
    """

    def __init__(self, row_m, col_m, wells_rc_m, observed_log10_m2, *,
                 lengths_m, noise_sd=NOISE_SD):
        wells = np.asarray(wells_rc_m, float)
        y = np.asarray(observed_log10_m2, float)
        if (y.ndim != 1 or not y.size or wells.shape != (len(y), 2)
                or not np.isfinite(y).all() or not 0 < noise_sd < np.inf):
            raise ValueError("Invalid well observations or noise")
        self.y = y + np.log10(DIVISOR)
        self.noise = noise_sd
        self.axes, factors, errors = [], [], []
        for grid, obs, length in zip((row_m, col_m), wells.T, lengths_m, strict=True):
            grid = np.asarray(grid, float)
            if grid.ndim != 1 or not grid.size or np.any(np.diff(grid) <= 0):
                raise ValueError("Expected ordered grid axes")
            axis = np.unique(np.concatenate([grid, obs]))
            factor, err = gaussian_factor_at(axis, length, 1.e-11)
            self.axes.append(factor[np.searchsorted(axis, grid)])
            factors.append(factor[np.searchsorted(axis, obs)])
            errors.append(err)
        self.covariance_error_bound = sum(errors) + errors[0]*errors[1]
        self.ranks = tuple(a.shape[1] for a in self.axes)
        self.H = (factors[0][:, :, None]*factors[1][:, None, :]).reshape(len(y), -1)
        # Work with a well-sized system, never an (n_cells x n_cells) matrix.
        self.system = cho_factor(SD**2*(self.H @ self.H.T) + noise_sd**2*np.eye(len(y)))

    def condition(self, rng):
        u = rng.standard_normal(self.H.shape[1])
        residual = self.y - (MU + SD*(self.H @ u) + self.noise*rng.standard_normal(len(self.y)))
        u += SD*(self.H.T @ cho_solve(self.system, residual))
        z = self.H @ u
        linear = self.y - (MU + SD*z)
        bounded = self.y - bounded_log_conductivity(z)
        log_weight = (linear @ linear - bounded @ bounded)/(2*self.noise**2)
        return u.reshape(self.ranks), log_weight

    def draw(self, rng, window=None):
        """Optionally evaluate a rectangular subwindow of exactly the same draw."""
        u, log_weight = self.condition(rng)
        r, c = self.axes
        if window is not None:
            r, c = r[window[0]], c[window[1]]
        z = r @ u @ c.T
        k = 10.**bounded_log_conductivity(z) / DIVISOR
        if not np.isfinite(log_weight) or not np.isfinite(k).all():
            raise ValueError("Invalid conditional draw")
        return k.astype(np.float32), log_weight
