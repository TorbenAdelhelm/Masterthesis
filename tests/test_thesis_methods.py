"""Tests for the methods added for the thesis outline: Sobol from PCE, plume
length, nested LHS, pooled QRF quantiles and the pixel-wise QRF."""
from __future__ import annotations

import numpy as np
import pytest

from subsurface_uq.pce import PolynomialChaosRegressor, pce_sobol_indices, sobol_from_coefficients
from subsurface_uq.sampling.lhs import is_latin_hypercube, nested_latin_hypercube
from subsurface_uq.statistics.plume import (
    PlumeLength, plume_length_along_streamline, plume_length_connected)

pytest.importorskip("sklearn")
from subsurface_uq.statistics import QuantileRegressionForest  # noqa: E402
from subsurface_uq.statistics.pixel_qrf import (  # noqa: E402
    PixelGrid, PixelQRF, empirical_quantile_maps, reference_map)


# ---------------------------------------------------------------- Sobol
def test_sobol_matches_analytic_shares():
    # Y = 2 psi_1(x1) + 1 psi_1(x2) + 1 psi_1(x1) psi_1(x2); variance 4 + 1 + 1.
    alpha = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    s = sobol_from_coefficients(alpha, np.array([5.0, 2.0, 1.0, 1.0]))
    assert s.variance == pytest.approx(6.0)
    np.testing.assert_allclose(s.first_order, [4 / 6, 1 / 6])
    np.testing.assert_allclose(s.total, [5 / 6, 2 / 6])
    assert s.interaction_share == pytest.approx(1 / 6)
    assert s.ranking().tolist() == [0, 1]


def test_sobol_from_fitted_hermite_pce():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 3))
    y = 3.0 * x[:, 0] + 0.5 * x[:, 1] ** 2  # x3 inactive
    model = PolynomialChaosRegressor(dimension=3, degree=2, basis_family="hermite").fit(x, y)
    s = pce_sobol_indices(model)
    # Var = 9 + 0.25 * Var(x^2) = 9 + 0.5
    assert s.variance == pytest.approx(9.5, rel=1e-6)
    assert s.total[2] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(s.first_order[:2], [9 / 9.5, 0.5 / 9.5], rtol=1e-6)


# ---------------------------------------------------------------- plume length
def _plume_field(length_cells, background=10.0):
    t = np.full((60, 20), background)
    t[10:10 + length_cells, 9:12] = background + np.linspace(3.0, 1.2, length_cells)[:, None]
    return t


def test_connected_plume_length_downstream():
    t = _plume_field(30)
    length = plume_length_connected(t, (10, 10), background=10.0, threshold=1.0,
                                    cell_size_m=5.0, flow_direction=(1.0, 0.0))
    assert length == pytest.approx(29 * 5.0)
    # region not touching the well is ignored
    t[50:55, 0:3] = 20.0
    assert plume_length_connected(t, (10, 10), background=10.0, threshold=1.0, cell_size_m=5.0,
                                  flow_direction=(1.0, 0.0)) == pytest.approx(29 * 5.0)
    assert plume_length_connected(np.full((10, 10), 10.0), (5, 5), background=10.0,
                                  threshold=1.0, cell_size_m=5.0) == 0.0


def test_streamline_plume_length_interpolates_crossing():
    t = np.full((40, 5), 10.0)
    t[:, 2] = 10.0 + np.maximum(0.0, 3.0 - 0.1 * np.arange(40))  # warming 3 - 0.1 r
    path = np.stack([np.arange(40.0), np.full(40, 2.0)], axis=1)
    # warming = 1 at r = 20 cells
    length = plume_length_along_streamline(t, path, background=10.0, threshold=1.0, cell_size_m=5.0)
    assert length == pytest.approx(100.0)
    qoi = PlumeLength(injection=(0, 2), background=10.0, threshold=1.0, cell_size_m=5.0, streamline=path)
    np.testing.assert_allclose(qoi.evaluate_batch(np.stack([t, t])), [100.0, 100.0])


# ---------------------------------------------------------------- nested LHS
def test_nested_lhs_prefixes_are_latin_hypercubes():
    u = nested_latin_hypercube(8, 64, 5, seed=3)
    assert u.shape == (64, 5) and np.all((u >= 0) & (u < 1))
    for n in (8, 16, 32, 64):
        assert is_latin_hypercube(u[:n])
    with pytest.raises(ValueError):
        nested_latin_hypercube(8, 40, 2, seed=0)


# ---------------------------------------------------------------- pooled QRF
def test_pooled_quantiles_recover_mixture():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, (4000, 1))
    y = np.where(x[:, 0] < 0.5, 0.0, 10.0) + rng.normal(0, 0.1, 4000)
    forest = QuantileRegressionForest(n_estimators=50, random_state=0).fit(x, y)
    xq = np.array([[0.2], [0.8], [0.2], [0.8]])
    groups = np.array([0, 0, 1, 1])
    q = forest.predict_pooled_quantiles(xq, groups, [0.25, 0.75])
    assert q.shape == (2, 2)
    assert q[0, 0] == pytest.approx(0.0, abs=0.5) and q[0, 1] == pytest.approx(10.0, abs=0.5)
    p = forest.predict_pooled_exceedance(xq, groups, 5.0)
    np.testing.assert_allclose(p, [0.5, 0.5], atol=0.02)


def _toy_ensemble(n, rng):
    """Input 30x20 log10 k; output = input grid; warming grows with k near the pump."""
    grid = PixelGrid(window=(5, 25, 4, 16), pump=(5, 10), output_origin=(0, 0))
    lk = rng.normal(-3.0, 0.3, (n, 30, 20))
    rows = np.arange(30)[:, None]
    base = 10.0 + 2.0 * np.exp(-np.abs(np.arange(20)[None, :] - 10) / 2.0) * np.exp(-(rows - 5).clip(0) / 15.0)
    t = base[None] + 1.5 * (lk[:, 5:6, 10:11] + 3.0) * (base[None] - 10.0)
    return grid, lk, t


def test_pixel_qrf_marginal_quantiles_close_to_truth():
    rng = np.random.default_rng(2)
    grid, lk, t = _toy_ensemble(600, rng)
    windows = grid.output_window(t)
    train, pool, truth = slice(0, 60), slice(60, 260), slice(60, 600)
    ref = reference_map(windows[train])
    model = PixelQRF(grid, pixels_per_run=120, n_estimators=60, random_state=0).fit(lk[train], windows[train], ref)
    taus = [0.05, 0.5, 0.95]
    q = model.marginal_quantile_maps(lk[pool][:80], taus, pixel_chunk=40)
    assert q.shape == (3, *grid.shape)
    true_q = empirical_quantile_maps(windows[truth], taus)
    scale = true_q[2] - true_q[0]
    assert np.sqrt(np.mean((q - true_q) ** 2)) < 0.25 * scale.max()
    cond = model.conditional_quantile_maps(lk[0], taus)
    assert np.all(cond[0] <= cond[2] + 1e-12)
    p = model.marginal_exceedance_map(lk[pool][:40], 10.5, pixel_chunk=40)
    assert p.shape == grid.shape and np.all((p >= 0) & (p <= 1 + 1e-9))
    assert p[0, 6] > p[-1, 0]


# ---------------------------------------------------------------- thesis layer
def test_thesis_registry_and_cli(capsys, tmp_path):
    from subsurface_uq.pce import PolynomialChaosRegressor
    from subsurface_uq.thesis import EXPERIMENTS
    from subsurface_uq.thesis.cli import main

    assert sorted(EXPERIMENTS) == ["E1", "E2", "E3", "E4", "E5"]
    assert main(["list"]) == 0
    assert "E4" in capsys.readouterr().out
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 2))
    model = PolynomialChaosRegressor(dimension=2, degree=2, basis_family="hermite").fit(x, 2 * x[:, 0] + x[:, 1])
    path = tmp_path / "pce.npz"
    np.savez(path, multi_indices=model.multi_indices_, coefficients=model.coefficients_)
    assert main(["run", "E2", str(path), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "sobol.json").exists()
