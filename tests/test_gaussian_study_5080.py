"""Checks for Gaussian covariance, posterior propagation and the 5080 scenario runner."""
import csv
import json
import zipfile

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from examples.paired_pce_5080 import gaussian_metrics as metrics, gaussian_study as study
from subsurface_uq.sampling import bounded_kl as prior
from subsurface_uq.sampling.conditional_gaussian import ConditionalGaussian


def test_conditional_simulation_matches_dense_solution():
    # One collocated and two exterior wells. Drive the affine sampler with every unit noise.
    axes = np.arange(4)*5., np.arange(5)*5.
    wells = np.array([[-32., 12.], [10., 15.], [30., 8.]])
    obs = np.array([-11.5, -9.1, -8.7])
    ell = np.array([8., 21.])
    g = ConditionalGaussian(*axes, wells, obs, lengths_m=ell, noise_sd=.4)

    class Noise:
        def __init__(self, vector):
            self.vector = iter(vector)

        def standard_normal(self, size):
            return np.fromiter(self.vector, float, count=size)

    def simulate(vector):
        u, value = g.condition(Noise(vector))
        z = g.H @ u.ravel()
        linear = g.y-prior.MU-prior.SD*z
        bounded = g.y-prior.bounded_log_conductivity(z)
        assert value == pytest.approx((linear@linear-bounded@bounded)/(2*.4**2))
        return (g.axes[0] @ u @ g.axes[1].T).ravel()

    def cov(a, b):
        return np.exp(-.5*cdist(a/ell, b/ell)**2)

    size = int(np.prod(g.ranks)) + len(obs)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    gain = prior.SD*cov(grid, wells) @ np.linalg.inv(
        prior.SD**2*cov(wells, wells) + .4**2*np.eye(len(obs)))
    mean = simulate(np.zeros(size))
    factor = np.stack([simulate(e)-mean for e in np.eye(size)])
    np.testing.assert_allclose(mean, gain @ (g.y-prior.MU), atol=1e-9)
    np.testing.assert_allclose(factor.T @ factor, cov(grid, grid)-prior.SD*gain@cov(wells, grid),
                               atol=1e-9)


def test_gaussian_screen_matches_full_draw():
    axes = np.arange(576)*5., np.arange(544)*5.
    g = ConditionalGaussian(*axes, [[-2000., 5.], [2300., 2450.]], [-11., -10.],
                            lengths_m=(50., 100.))
    case = study.scenarios([50], ["along"], 2.)[0]
    k, lw = g.draw(study.stream(case, 55, 17))
    region = (slice(270, 350), slice(240, 304))
    patch, weight = g.draw(study.stream(case, 55, 17), region)
    np.testing.assert_allclose(k[region], patch, rtol=2e-7, atol=0)
    assert weight == lw
    assert min(g.ranks) > 10 and g.covariance_error_bound < 5e-11
    assert k.min() >= prior.BOUNDS[0] and k.max() <= prior.BOUNDS[1]


def test_sweep():
    cases = study.scenarios(study.LENGTHS, study.DIRECTIONS, 3.)
    assert len(cases) == len({case["name"] for case in cases}) == 21
    for case in cases:
        assert case["row_m"]*case["col_m"] == pytest.approx(case["length_m"]**2)
        ratio = {"isotropic": 1., "along": 3., "across": 1/3}[case["direction"]]
        assert case["row_m"]/case["col_m"] == pytest.approx(ratio)
    for lengths in [[100., 100.], [float("nan")], [0.]]:
        with pytest.raises(ValueError):
            study.scenarios(lengths, ["along"], 3.)


def test_full_statistics_and_connected_boundary():
    rng = np.random.default_rng(42)
    a = rng.uniform(10.6, 12., (5, 37, 25)).astype(np.float32)
    w = np.arange(1, 6)/15
    maps, samples, _ = metrics.outputs(a, w, ((2, 5), (9, 5)))
    ref, raw = metrics.stats.fields(a, w, metrics.LIMITS, 5)
    for name in ref:
        np.testing.assert_allclose(maps[name], ref[name])
    for name in raw:
        np.testing.assert_allclose(samples[name], raw[name])
    b = np.zeros((6, 6))
    b[1:5, 2] = b[5, 3] = 12.
    assert not metrics.boundary(b, 11., ((2, 2),))
    b[5, 2] = 12.
    assert metrics.boundary(b, 11., ((2, 2),))


def test_measurement_reduction_and_nonlinear_control():
    x = np.linspace(-1, 1, 100)
    q = np.stack([x**2, x], axis=1)
    w = np.arange(1., 101)
    w /= w.sum()
    precise = metrics.reduction(x, q, w, .03)
    noisy = metrics.reduction(x, q, w, .7)
    assert np.all((0 < noisy) & (noisy < precise) & (precise <= 1))
    assert np.all(metrics.nonlinear_skill(x, q, w) > .95)
    assert np.isnan(metrics.nonlinear_skill(x[:8], q[:8], w[:8])).all()


def test_cli_resume_geometry_and_mismatch(tmp_path, monkeypatch):
    site = (np.arange(576)*5, np.arange(544)*5, [[0., 0.]], [-10.])
    calls = []

    def predict(k):
        calls.append(1)
        diag = dict(fraction_below=0., fraction_above=0.)
        return (11+np.log10(k[166:-167, 166:-167])+10), dict(cnn1=diag, cnn3=diag)

    def assets(args):
        assert args.device == "cuda:1"
        return site, predict, {}, [metrics.descriptors(np.ones((80, 64))*1e-10)]

    monkeypatch.setattr(study, "load_assets", assets)
    args = ["--draws", "4", "--lengths-m", "500", "--directions", "isotropic",
            "--device", "cuda:1", "--out", str(tmp_path)]
    study.main(args)
    case = tmp_path/"isotropic_500.0m"
    with np.load(case/"draws"/"0000000.npz", allow_pickle=False) as rec:
        np.testing.assert_allclose(rec["temperature_C"], 11+np.log10(rec["permeability_m2"])+10)
    with zipfile.ZipFile(tmp_path/"review.zip") as review:
        assert "overview.png" in review.namelist()
        assert not any("/draws/" in k for k in review.namelist())
        assert review.testzip() is None
    with (tmp_path/"comparison.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 2
    assert json.loads((case/"summary.json").read_text())["ess"] > 0
    (case/"summary.json").unlink()
    study.main(args)
    assert len(calls) == 4
    with pytest.raises(SystemExit):
        study.main([*args, "--seed", "7"])
