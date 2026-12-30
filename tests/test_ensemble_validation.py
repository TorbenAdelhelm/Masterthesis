import numpy as np
import pytest

from subsurface_uq.sampling.conditional_gaussian import KrigingConditioner, squared_exponential_correlation
from subsurface_uq.sampling.ensemble_validation import far_mask, validate_latent_ensemble


def _exact_fields(shape, cell, scales, n, rng):
    rows, cols = np.indices(shape)
    pts = np.column_stack([rows.ravel(), cols.ravel()]) * cell
    d = pts[:, None, :] - pts[None, :, :]
    cov = squared_exponential_correlation(d[..., 0], d[..., 1], scales)
    chol = np.linalg.cholesky(cov + 1e-8 * np.eye(len(pts)))
    return (chol @ rng.standard_normal((len(pts), n))).T.reshape(n, *shape)


def test_conditioned_exact_gaussian_ensemble_passes_all_checks():
    rng = np.random.default_rng(3)
    shape, cell, scales = (36, 36), 5.0, (20.0, 20.0)
    cells = np.array([[5, 5], [8, 30]])
    obs = np.array([1.2, -0.7])
    conditioner = KrigingConditioner(shape, cell, scales, cells, obs)
    fields = np.stack([conditioner.condition(f) for f in _exact_fields(shape, cell, scales, 300, rng)])
    report = validate_latent_ensemble(fields, cells, obs, cell_size_m=cell, scales_m=scales, far_factor=1.5)
    assert report["boreholes"]["status"] == "pass"
    hist = report["histogram"]
    assert abs(hist["mean"]) < 0.08 and abs(hist["sd"] - 1.0) < 0.06 and hist["ks_distance"] < 0.05
    assert report["variogram"]["max_abs_deviation"] < 0.08


def test_wrong_correlation_length_and_unconditioned_fields_are_flagged():
    rng = np.random.default_rng(4)
    shape, cell = (36, 36), 5.0
    cells = np.array([[18, 18]])
    fields = _exact_fields(shape, cell, (10.0, 10.0), 200, rng)
    report = validate_latent_ensemble(fields, cells, [2.0], cell_size_m=cell, scales_m=(30.0, 30.0), far_factor=0.5)
    assert report["boreholes"]["status"] == "fail"
    assert report["variogram"]["max_abs_deviation"] > 0.2


def test_far_mask_and_input_checks():
    mask = far_mask((10, 10), np.array([[0, 0]]), cell_size_m=1.0, distance_m=3.0)
    assert not mask[0, 0] and not mask[2, 2] and mask[9, 9]
    with pytest.raises(ValueError):
        validate_latent_ensemble(np.zeros((1, 4, 4)), np.zeros((0, 2)), [], cell_size_m=1.0, scales_m=(1.0, 1.0))
    with pytest.raises(ValueError):
        validate_latent_ensemble(
            np.zeros((3, 4, 4)), np.array([[1, 1]]), [0.0], cell_size_m=1.0, scales_m=(10.0, 10.0)
        )
