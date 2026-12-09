import numpy as np
import pytest
from scipy.special import ndtr
from subsurface_uq.sampling.well_copula import (
    condition_grid, conditional_scores, correlation, well_marginal,
)


def test_tied_midpoints_and_back_transform():
    y = np.array([-9., -8., -9., -10., -11.])
    transform = well_marginal(y)
    z = transform.to_score(y)
    np.testing.assert_allclose(ndtr(z), [.6, .9, .6, .3, .1])
    np.testing.assert_allclose(transform.from_score(z), y)
    assert transform.lower_log10 < min(y) < max(y) < transform.upper_log10
    assert np.all(np.diff(transform.from_score(np.linspace(-4, 4, 101))) > 0)


@pytest.mark.parametrize("bad", [[1, 2], [3, 3, 3], [1, np.nan, 3], [[1, 2, 3]]])
def test_bad_training_data(bad):
    with pytest.raises(ValueError):
        well_marginal(bad)


def test_recondition_equals_direct_substitution_and_dense_kriging():
    grid = np.random.default_rng(42).standard_normal((268, 9))
    cells = np.array([[0, 3], [3, 5], [255, 7], [266, 8]])
    y = np.array([-.5, 1., 1.4, -1.])
    args = (100., 10., .6)
    old = condition_grid(grid, cells, -y, 5., *args)
    result = condition_grid(old, cells, y, 5., *args)
    direct = condition_grid(grid, cells, y, 5., *args)
    xy = 5 * cells
    query = np.indices(grid.shape).reshape(2, -1).T * 5
    k = correlation(xy, xy, *args)
    correction = correlation(query, xy, *args) @ np.linalg.solve(k, y-grid[tuple(cells.T)])
    np.testing.assert_allclose(result, grid + correction.reshape(grid.shape), atol=1e-12)
    np.testing.assert_allclose(result, direct, atol=1e-12)
    mean, sd = conditional_scores(xy, xy, y, *args)
    np.testing.assert_allclose(mean, y, atol=1e-12)
    np.testing.assert_allclose(sd, 0., atol=3e-8)
    np.testing.assert_allclose(result[tuple(cells.T)], y, atol=1e-12)


def test_reject_duplicate_sites():
    with pytest.raises(ValueError):
        condition_grid(np.zeros((3, 5)), [[1, 2], [1, 2]], [.1, .2], 5., 100., 25., .3)
