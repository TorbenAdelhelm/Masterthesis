"""Defensive Gaussian-shift importance sampling with ordinary, unnormalized weights.

For a standardized Gaussian linear functional Z, shift its mean by lambda.
The proposal is q = epsilon*p + (1-epsilon)*p_shift. Its exact likelihood
ratio uses Z of the PROPOSED field, and remains valid for nonlinear events.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def shift_weights(proposed_z, shift, defensive_fraction=0.1):
    z = np.asarray(proposed_z, dtype=float)
    if not np.isfinite(z).all() or not np.isfinite(shift) or not 0 < defensive_fraction < 1:
        raise ValueError("Finite scores/shift and defensive fraction strictly between zero and one required")
    log_ratio = np.logaddexp(np.log(defensive_fraction), np.log1p(-defensive_fraction) + shift * z - 0.5 * shift**2)
    return np.exp(-log_ratio)


def importance_estimate(events, weights):
    events, weights = np.asarray(events), np.asarray(weights, dtype=float)
    if events.ndim != 1 or weights.shape != events.shape or len(events) < 2:
        raise ValueError("At least two matching events and weights required")
    if events.dtype.kind != "b" or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Boolean events and positive finite likelihood weights required")
    contributions = events * weights
    estimate = float(contributions.mean())
    se = float(contributions.std(ddof=1) / np.sqrt(len(weights)))
    event_ess = float(contributions.sum() ** 2 / np.sum(contributions**2)) if events.any() else 0.0
    adequate = event_ess >= 20 and int(events.sum()) >= 20
    return dict(
        probability=estimate,
        standard_error=se if events.any() else None,
        approximate_ci95=[max(0.0, estimate - 1.96 * se), min(1.0, estimate + 1.96 * se)] if adequate else None,
        n=len(events),
        event_count=int(events.sum()),
        weighted_event_ess=event_ess,
        weight_mean=float(weights.mean()),
        weight_ess=float(weights.sum() ** 2 / np.sum(weights**2)),
        precision_status="approximate_normal_interval" if adequate else "insufficient_weighted_events",
        estimator="mean(indicator * p/q); not self-normalized",
        uncertainty_note="Normal interval requires adequate weighted events; inspect independent replicate stability. Zero hits do not imply zero event probability.",
    )


def propose_standard_gaussian(rng, n, direction, shift, defensive_fraction=0.1):
    direction = np.asarray(direction, dtype=float)
    if direction.ndim != 1 or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 0 or n < 2:
        raise ValueError("A finite nonzero Gaussian direction and at least two samples required")
    direction = direction / np.linalg.norm(direction)
    shifted = rng.random(n) >= defensive_fraction
    values = rng.standard_normal((n, len(direction))) + shifted[:, None] * shift * direction
    weights = shift_weights(values @ direction, shift, defensive_fraction)
    return values, weights, shifted


def shift_conditional_field(log_field, observation, shift, shifted, defensive_fraction=0.1):
    """Translate a conditional Gaussian field along one normalized covariance.

    observation must describe a NOISE-FREE linear log-field functional under
    the current posterior. Known exact observations have zero covariance with
    this direction and therefore remain fixed. No covariance truncation.
    """
    field = np.asarray(log_field, dtype=float)
    covariance = np.asarray(observation["covariance"], dtype=float)
    if covariance.shape != field.shape or observation.get("noise_sd", 0.0) != 0.0:
        raise ValueError("Matching covariance of a noise-free log-field functional required")
    variance = float(observation["latent_variance"])
    if variance <= 0 or not np.isfinite(variance) or not np.isfinite(field).all() or not np.isfinite(covariance).all():
        raise ValueError("Finite Gaussian field/covariance and positive functional variance required")
    proposal = field + (float(shift) / np.sqrt(variance)) * covariance if shifted else field.copy()
    cells = np.asarray(observation["cells"], dtype=int)
    z = (float(proposal[tuple(cells.T)].mean()) - observation["mean"]) / np.sqrt(variance)
    weight = float(shift_weights(np.asarray(z), shift, defensive_fraction))
    return proposal, weight, z


def tail_benchmark(*, probabilities=(0.01, 0.001, 0.0001), budgets=(256, 1024, 4096), replicates=200, seed=8172901):
    """Exact Gaussian-tail benchmark, NOT a measured LGCNN rare-event result."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in probabilities:
        limit = float(norm.isf(p))
        for n in budgets:
            direct, importance, hits = [], [], []
            for _ in range(replicates):
                direct.append(float((rng.standard_normal(n) > limit).mean()))
                z, w, _ = propose_standard_gaussian(rng, n, np.ones(1), limit)
                importance.append(float(np.mean((z[:, 0] > limit) * w)))
                hits.append(int(np.count_nonzero(z[:, 0] > limit)))
            direct, importance = np.asarray(direct), np.asarray(importance)
            rows.append(
                dict(
                    target_probability=float(p),
                    budget=int(n),
                    standardized_threshold=limit,
                    direct_estimates=direct.tolist(),
                    importance_estimates=importance.tolist(),
                    direct_rmse=float(np.sqrt(np.mean((direct - p) ** 2))),
                    importance_rmse=float(np.sqrt(np.mean((importance - p) ** 2))),
                    direct_zero_fraction=float(np.mean(direct == 0)),
                    importance_mean_hits=float(np.mean(hits)),
                    direct_theoretical_standard_error=float(np.sqrt(p * (1 - p) / n)),
                )
            )
    return dict(
        schema="gaussian-shift-benchmark-v1",
        scope="Exact univariate Gaussian tail; transferable method demonstration, not LGCNN tail validation.",
        seed=seed,
        replicates=replicates,
        defensive_fraction=0.1,
        rows=rows,
    )
