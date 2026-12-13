"""Conditional covariance, nonlinear observation weighting and 5080 truncation screen."""
import csv
import json

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.special import softmax

from examples.paired_pce_5080 import conditional_kl as study
from subsurface_uq.sampling import bounded_kl as kl


@pytest.fixture
def case():
    axes = np.arange(10)*5., np.arange(12)*5.
    wells = np.array([[-12., 3.], [10., 20.], [55., 34.]])
    y = np.array([-11.5, -9.1, -8.7])
    model = kl.BoundedKL.fit(*axes, wells, y, length_m=150., noise_sd=.4, order=8)
    return axes, wells, y, model


def test_factor_matches_dense_conditional_covariance(case):
    axes, wells, y, model = case
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    def cov(a, b):
        return np.exp(-.5*(cdist(a, b)/150.)**2)
    gain = kl.SD*cov(grid, wells) @ np.linalg.inv(
        kl.SD**2*cov(wells, wells) + .4**2*np.eye(len(wells)))
    expected_mean = gain @ (y+np.log10(kl.DIVISOR)-kl.MU)
    expected_cov = cov(grid, grid)-kl.SD*gain@cov(wells, grid)
    m = model.latent([]).ravel()
    f = np.column_stack([model.latent(xi).ravel()-m for xi in np.eye(model.dimension)])
    np.testing.assert_allclose(m, expected_mean, atol=1e-10)
    np.testing.assert_allclose(f@f.T, expected_cov, atol=1e-10)
    np.testing.assert_allclose(f.T@f, np.diag(model.eigenvalues), atol=1e-10)
    assert np.all(np.diff(model.eigenvalues) <= 0)
    # A prefix is exactly the same as zeroing the higher coordinates.
    np.testing.assert_allclose(model.latent([.1, -.2]), model.latent(
        np.r_[.1, -.2, np.zeros(model.dimension-2)]))


def test_importance_correction_preserves_out_of_bounds_measurement(case, tmp_path):
    _, _, obs, model = case
    assert 10**obs[0] < kl.BOUNDS[0]
    x, w = model.sample(127, 9)
    z = (model.mean + x@model.modes.T)@model.wells.T
    y = obs+np.log10(kl.DIVISOR)
    gaussian = -np.sum((y-kl.MU-kl.SD*z)**2, axis=1)/(2*.4**2)
    target = -np.sum((y-kl.bounded_log_conductivity(z))**2, axis=1)/(2*.4**2)
    np.testing.assert_allclose(w, softmax(target-gaussian))
    assert np.ptp(w) > 0
    with pytest.raises(ValueError, match="complete"):
        model.log_weights(x[:, :3])
    k = model.generate(x[0])
    assert np.all((k >= kl.BOUNDS[0]) & (k <= kl.BOUNDS[1]))
    model.save(tmp_path/"basis.npz")
    other = kl.BoundedKL.load(tmp_path/"basis.npz")
    np.testing.assert_array_equal(other.generate(x[0]), k)
    np.testing.assert_array_equal(other.sample(127, 9)[0], x)


def test_weighted_prediction_against_quadrature():
    # One well placed on the middle grid cell. Directly integrate the nonlinear posterior.
    from numpy.polynomial.hermite_e import hermegauss
    axes = np.arange(-3, 4)
    obs = -10.6
    m = kl.BoundedKL.fit(axes, axes, [[0, 0]], [obs], noise_sd=.35, order=4)
    z, w = hermegauss(80)
    g = kl.bounded_log_conductivity(z)
    p = w*np.exp(-.5*((g-obs-np.log10(kl.DIVISOR))/.35)**2)
    expected = p@g/p.sum()
    x, q = m.sample(30000, 13)
    draws = kl.bounded_log_conductivity((m.mean+x@m.modes.T)@m.wells[0])
    assert abs(q@draws-expected) < .006


def test_reject_inaccurate_basis_or_corrupt_inputs(case):
    axes, wells, obs, model = case
    with pytest.raises(ValueError, match="truncation"):
        kl.BoundedKL.fit(*axes, wells, obs, length_m=10., order=5)
    with pytest.raises(ValueError):
        kl.BoundedKL.fit(*axes, wells, obs, noise_sd=0, order=5)
    with pytest.raises(ValueError):
        model.generate([np.nan])
    with pytest.raises(ValueError):
        study.fit_site(dict(cells_rc=[[0, 0]]*55, logs=[-10]*55))


def test_crop_relative_to_upstream_pump():
    native = np.arange(np.prod(study.SHAPE)).reshape(study.SHAPE)
    t = native[166:-167, 166:-167]
    roi = study.aligned_roi(t, (476, 444))
    np.testing.assert_array_equal(roi, study.domain.regions(native)["roi"])
    assert roi[8, 32] == native[278, 272] and roi[28, 32] == native[298, 272]
    with pytest.raises(ValueError):
        study.aligned_roi(t[1:], (476, 444))


def test_hermite_press_and_validation():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(24, 2))
    t = (x[:, 0]*x[:, 1]+x[:, 1]**2)[:, None, None]
    w = np.full(18, 1/18)
    _, _, pred, cond, loo = study.fit_hermite(x[:18], t[:18], w, x[18:])
    np.testing.assert_allclose(pred, t[18:], atol=1.e-12)
    assert np.isfinite(cond) and loo < 1.e-12
    _, _, _, _, press = study.fit_hermite(x[:18], t[:18], w, x[18:], degree=1)
    a = np.column_stack((np.ones(18), x[:18]))
    residuals = []
    for i in range(len(a)):
        keep = np.arange(len(a)) != i
        coef = np.linalg.lstsq(a[keep], t[:18, 0, 0][keep], rcond=None)[0]
        residuals.append(t[i, 0, 0] - a[i]@coef)
    assert press == pytest.approx(np.sqrt(w@np.square(residuals)))
    with pytest.raises(ValueError, match="more training"):
        study.fit_hermite(x[:6], t[:6], w[:6], x[6:])
    with pytest.raises(ValueError, match="Rank-deficient"):
        study.fit_hermite(x[:18]*0, t[:18], w, x[18:])


def test_temperature_area_and_variance():
    ref = np.array([[[11.2, 10.6]], [[10.6, 11.2]]])
    alt = ref[:, :, ::-1]
    result = study.temperature_metrics(alt, ref, np.array([.25, .75]))
    assert result["disagreement_05_m2"] == 50
    assert result["area_05_m2"] == result["reference_area_05_m2"] == 25
    assert result["mean_cell_variance_C2"] == pytest.approx(.25*.75*.6**2)
    assert result["kl_rmse_C"] == pytest.approx(.6)


def test_resume_and_report_only(tmp_path, case, monkeypatch):
    _, _, _, model = case
    monkeypatch.setattr(study, "fit_site", lambda manifest: model)
    calls = []

    def predict(k):
        calls.append(k.shape)
        return np.full((80, 64), 20+np.log10(k[0, 0]))

    monkeypatch.setattr(study, "frozen_predictor", lambda *_: (predict, {"test": True}))
    out = tmp_path/"pilot"
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps({"logs": [-10.]*55}))
    args = ["--manifest", str(path), "--out", str(out), "--dimensions", "1", "5",
            "--train", "8", "--validation", "4"]
    study.main([*args, "--inputs-only"])
    assert not calls and (out/"inputs.csv").is_file()
    study.main(args)
    assert len(calls) == 4*3+8
    study.main(args)
    study.main(["--out", str(out), "--report-only"])
    assert len(calls) == 4*3+8
    with (out/"summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["pce_status"] for r in rows] == ["fit", "insufficient_train"]
    assert rows[-1]["combined_rmse_C"] == ""
    assert float(rows[0]["linear_combined_rmse_C"]) >= 0
    assert not np.array_equal(np.load(out/"train.npz")["coordinates"][:4],
                              np.load(out/"validation.npz")["coordinates"])
    with pytest.raises(ValueError, match="settings changed"):
        study.main([*args, "--seed", "4"])
