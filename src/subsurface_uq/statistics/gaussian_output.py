"""Snapshot POD and an explicitly approximate joint Gaussian temperature law.

This representation concerns model-output variability. It is not a GP
regressor, physical calibration, or a conditional input-to-output emulator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass
class GaussianOutput:
    mean: np.ndarray
    modes: np.ndarray
    scales: np.ndarray
    shape: tuple[int, ...]
    total_variance: float

    def project(self, fields):
        x = np.asarray(fields, dtype=float)
        if x.shape[1:] != self.shape or not np.isfinite(x).all():
            raise ValueError("Finite fields on the fitted grid required")
        return (x.reshape(len(x), -1) - self.mean) @ self.modes.T

    def reconstruct(self, coefficients, rank=None):
        a = np.asarray(coefficients, dtype=float)
        rank = len(self.scales) if rank is None else int(rank)
        if not 1 <= rank <= len(self.scales) or a.ndim != 2 or a.shape[1] < rank:
            raise ValueError("A supported rank and matching coefficient matrix required")
        return (self.mean + a[:, :rank] @ self.modes[:rank]).reshape((-1,) + self.shape)

    def sample(self, rng, n, rank=None):
        rank = len(self.scales) if rank is None else int(rank)
        if not 1 <= rank <= len(self.scales) or n < 1:
            raise ValueError("Positive sample count and supported rank required")
        a = rng.standard_normal((n, rank)) * self.scales[:rank]
        return self.reconstruct(a, rank)

    def variance_map(self, rank=None):
        rank = len(self.scales) if rank is None else int(rank)
        return ((self.scales[:rank, None] * self.modes[:rank]) ** 2).sum(0).reshape(self.shape)

    def retained_fraction(self, rank):
        return float(np.sum(self.scales[:rank] ** 2) / self.total_variance)


def fit_gaussian_output(fields, max_rank=128):
    """Fit to training fields only, using the small snapshot Gram matrix.

    The omitted residual is NOT silently replaced by independent pixel noise.
    Its magnitude and effects must be assessed using independent fields.
    """
    x = np.asarray(fields, dtype=float)
    if x.ndim < 2 or len(x) < 3 or not np.isfinite(x).all() or max_rank < 1:
        raise ValueError("At least three finite training fields and a positive rank required")
    shape = x.shape[1:]
    x = x.reshape(len(x), -1)
    mean = x.mean(0)
    centered = x - mean
    gram = centered @ centered.T / (len(x) - 1)
    eigenvalues, vectors = eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    positive = eigenvalues > max(eigenvalues[0] * 1e-12, 1e-25)
    if not positive.any():
        raise ValueError("No resolvable output variability")
    count = min(int(positive.sum()), int(max_rank))
    values, vectors = eigenvalues[:count], vectors[:, :count]
    modes = (vectors.T @ centered) / np.sqrt((len(x) - 1) * values)[:, None]
    return GaussianOutput(mean, modes, np.sqrt(values), shape, float(np.trace(gram)))


def temperature_qois(fields, threshold_C, cell_size_m=5.0):
    """Raw regional temperatures and native-cell thresholded area, per field."""
    x = np.asarray(fields, dtype=float)
    if x.ndim < 2 or not np.isfinite(x).all() or not np.isfinite(threshold_C) or cell_size_m <= 0:
        raise ValueError("Finite temperature fields, threshold and positive spacing required")
    flat = x.reshape(len(x), -1)
    return dict(
        mean_temperature_C=flat.mean(1),
        maximum_temperature_C=flat.max(1),
        affected_area_km2=(flat > threshold_C).sum(1) * cell_size_m**2 / 1e6,
    )


def projection_checks(model, fields, ranks, threshold_C, cell_size_m=5.0):
    """Choose rank with validation fields, never the final test fields."""
    original = temperature_qois(fields, threshold_C, cell_size_m)
    scores = model.project(fields)
    results = []
    for rank in ranks:
        reconstructed = model.reconstruct(scores, rank)
        qois = temperature_qois(reconstructed, threshold_C, cell_size_m)
        item = dict(
            rank=int(rank),
            retained_training_variance=model.retained_fraction(rank),
            field_rmse_C=float(np.sqrt(np.mean((reconstructed - fields) ** 2))),
        )
        for key in original:
            sd = original[key].std(ddof=1)
            error = float(np.sqrt(np.mean((qois[key] - original[key]) ** 2)))
            item[key + "_rmse"] = error
            item[key + "_relative_rmse"] = error / sd if sd > 1e-15 else None
        results.append(item)
    return results


def choose_rank(checks, tolerance=0.1):
    """Smallest rank meeting BOTH regional-mean and area reconstruction checks."""
    keys = ["mean_temperature_C_relative_rmse", "affected_area_km2_relative_rmse"]
    passing = [r for r in checks if all(r[k] is not None and r[k] <= tolerance for k in keys)]
    return dict(
        rank=int((passing or checks)[0 if passing else -1]["rank"]),
        reconstruction_passed=bool(passing),
        relative_rmse_tolerance=float(tolerance),
        selection="Validation reconstruction of regional mean and affected area; Gaussian distribution assessed separately.",
    )
