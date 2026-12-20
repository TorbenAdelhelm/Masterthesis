"""Borehole conditioning by kriging the residual (sampling/conditional_gaussian.py)."""
from __future__ import annotations

import numpy as np
import pytest

from subsurface_uq.sampling.conditional_gaussian import (
    KrigingConditioner,
    squared_exponential_correlation,
)


def _prior_samples(shape, cell, scales, n, rng):
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    r, c = ii.ravel() * cell, jj.ravel() * cell
    cov = squared_exponential_correlation(r[:, None] - r[None], c[:, None] - c[None], scales)
    factor = np.linalg.cholesky(cov + 1e-8 * np.eye(len(r)))
    return (factor @ rng.standard_normal((len(r), n))).T.reshape(n, *shape)


def test_conditioned_fields_honour_boreholes_and_match_kriging_moments():
    rng = np.random.default_rng(0)
    shape, cell, scales = (24, 20), 5.0, (40.0, 30.0)
    cells = np.array([[4, 4], [12, 15], [20, 6]])
    scores = np.array([1.5, -1.0, 0.3])
    cond = KrigingConditioner(shape, cell, scales, cells, scores, nugget=1e-8)
    prior = _prior_samples(shape, cell, scales, 4000, rng)
    fields = np.stack([cond.condition(z) for z in prior])
    np.testing.assert_allclose(fields[:, cells[:, 0], cells[:, 1]], np.broadcast_to(scores, (4000, 3)), atol=1e-5)
    # Gaussian conditional law: mean = kriging mean, SD = kriging SD.
    np.testing.assert_allclose(fields.mean(0), cond.kriging_mean(), atol=0.06)
    np.testing.assert_allclose(fields.std(0), cond.kriging_std(), atol=0.05)
    assert cond.kriging_std()[tuple(cells[0])] < 1e-3
    assert cond.kriging_std()[0, -1] > 0.9


def test_conditioner_rejects_bad_input():
    with pytest.raises(ValueError):
        KrigingConditioner((10, 10), 5.0, (20.0, 20.0), np.array([[0, 10]]), np.array([0.0]))
    with pytest.raises(ValueError):
        KrigingConditioner((10, 10), 5.0, (20.0, 20.0), np.array([[1, 1], [1, 1]]), np.zeros(2))
    with pytest.raises(ValueError):
        KrigingConditioner((10, 10), 5.0, (20.0, 20.0), np.array([[1, 1]]), np.zeros(2))
