"""Gaussian log-permeability split into a resolved field and independent borehole residual."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform

from .gstools_reference import GSToolsReferenceSpec


@dataclass(frozen=True)
class BoreholeLaw:
    mean: float
    total_sd: float
    correlation: GSToolsReferenceSpec
    residual_fraction: float

    @property
    def latent_sd(self):
        return self.total_sd * np.sqrt(1 - self.residual_fraction)

    @property
    def residual_sd(self):
        return self.total_sd * np.sqrt(self.residual_fraction)

    def metadata(self):
        return {**asdict(self), "latent_sd": self.latent_sd, "residual_sd": self.residual_sd}

    def cross(self, queries, wells):
        diff = np.asarray(queries)[:, None] - np.asarray(wells)[None, :]
        return self.latent_sd**2 * self.correlation.correlation(diff[..., 0], diff[..., 1])

    def factor(self, wells):
        covariance = self.cross(wells, wells)
        covariance.flat[:: len(wells) + 1] += self.residual_sd**2
        return cholesky(covariance, lower=True)

    def predict_readings(self, queries, wells, readings):
        factor = self.factor(wells)
        cross = self.cross(queries, wells)
        predicted = self.mean + cross @ cho_solve((factor, True), readings - self.mean)
        whitened = solve_triangular(factor, cross.T, lower=True)
        variance = self.total_sd**2 - np.sum(whitened**2, axis=0)
        if variance.min() < -1e-8 * self.total_sd**2:
            raise ArithmeticError("Negative predictive variance")
        return predicted, np.maximum(variance, 0.0)


def fit_residual_law(positions, readings, exact, exact_selection):
    """Fit the Gaussian length(s), angle and unresolved fraction jointly at the observed coordinates."""
    y = np.asarray(readings, dtype=float)
    if not np.allclose([exact.mean, exact.total_sd], [y.mean(), y.std()], rtol=1e-10):
        raise ValueError("The fixed marginal must come from these training readings")
    n = len(y)
    z = (y - exact.mean) / exact.total_sd
    distances = squareform(pdist(positions))
    np.fill_diagonal(distances, np.inf)
    lo, hi = np.log(exact_selection["length_search_bounds_m"])
    typical = np.log(np.median(distances.min(axis=1)))
    offsets = (positions[:, None] - positions[None, :]).transpose(2, 0, 1)

    def score(lr, lc, angle, eta):
        spec = GSToolsReferenceSpec("gaussian", np.exp(lr), np.exp(lc), angle_deg=np.rad2deg(angle))
        cov = (1 - eta) * spec.correlation(*offsets)
        cov.flat[:: n + 1] += eta
        try:
            factor = cholesky(cov, lower=True, check_finite=False)
            white = solve_triangular(factor, z, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e50
        return float(2 * np.log(factor.diagonal()).sum() + white @ white)

    spec = exact.correlation
    start = [np.log(spec.ell_row_m), np.log(spec.ell_col_m), np.deg2rad(spec.angle_deg)]
    # Include the exact fitted geometry/zero residual as a feasible nested solution.
    fits = []

    def add(geometry, lr, lc, angle, eta, loss):
        if geometry == "anisotropic" and min(lr - lo, lc - lo, hi - lr, hi - lc) <= 1e-5:
            return
        if lr > lc:
            lr, lc, angle = lc, lr, angle + np.pi / 2
        penalty = (2 if geometry == "isotropic" else 4) * np.log(n)
        fits.append((float(loss + penalty), geometry, float(lr), float(lc), float(angle), float(eta)))

    geo = "isotropic" if spec.ell_row_m == spec.ell_col_m else "anisotropic"
    add(geo, *start, 0.0, score(*start, 0.0))
    for scale in [lo, typical, np.mean(start[:2]), (typical + hi) / 2, hi]:
        for eta in (0.2, 0.75):
            opt = minimize(
                lambda v: score(v[0], v[0], 0.0, v[1]), [scale, eta], bounds=[(lo, hi), (0.0, 1.0)], method="L-BFGS-B"
            )
            if opt.success:
                add("isotropic", opt.x[0], opt.x[0], 0.0, opt.x[1], opt.fun)
    iso = min(f for f in fits if f[1] == "isotropic")
    if n >= 6 and np.linalg.matrix_rank(positions - positions.mean(axis=0)) == 2:
        starts = [(*start, eta) for eta in (0.05, 0.5, 0.85)]
        for scale in (typical, iso[2], (typical + hi) / 2):
            for angle in (0.0, np.pi / 4, -np.pi / 4, np.pi / 2):
                starts.append((max(lo, scale - 0.65), min(hi, scale + 0.65), angle, 0.5))
        for initial in starts:
            opt = minimize(
                lambda v: score(*v),
                initial,
                bounds=[(lo, hi), (lo, hi), (-np.pi, np.pi), (0.0, 1.0)],
                method="L-BFGS-B",
            )
            if opt.success:
                add("anisotropic", *opt.x, opt.fun)
    bic, geometry, lr, lc, angle, eta = min(fits)
    fitted = replace(
        spec,
        ell_row_m=float(np.exp(lr)),
        ell_col_m=float(np.exp(lc)),
        sigma_R=1.0,
        angle_deg=float(np.rad2deg(angle) % 180),
    )
    if eta == 0.0 and np.allclose([lr, lc], start[:2], atol=1e-6) and abs(np.sin(angle - start[2])) < 1e-6:
        fitted = spec
    best_by_geometry = {g: min(f[0] for f in fits if f[1] == g) for g in {f[1] for f in fits}}
    exact_bic = exact_selection["bic_up_to_common_constant"][exact_selection["selected"]]
    return BoreholeLaw(exact.mean, exact.total_sd, fitted, eta), dict(
        geometry=geometry,
        bic=bic,
        exact_bic=exact_bic,
        bic_by_geometry=best_by_geometry,
        independent_bic=exact_selection["bic_up_to_common_constant"]["independent_cells"],
        length_at_search_bound=bool(min(lr - lo, lc - lo, hi - lr, hi - lc) <= 1e-5),
    )
