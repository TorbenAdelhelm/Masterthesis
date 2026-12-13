"""Checks for Gaussian covariance, posterior propagation and the 5080 scenario runner."""
import csv
import json
import zipfile
from argparse import Namespace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from examples.paired_pce_5080 import compare_domains, gaussian_metrics as metrics, gaussian_study as study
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


def test_nested_grids_preserve_site_and_roi():
    base = study.kl.SiteGrid()
    middle = study.kl.SiteGrid((1088, 800))
    outer = study.kl.SiteGrid((1344, 800))
    assert base.origin == (992, 1008)
    assert middle.origin == outer.origin == (992, 880)
    assert middle.pumps == ((278, 400), (298, 400))
    assert middle.output_pumps == ((112, 234), (132, 234))
    assert middle.output == (755, 467) and outer.output == (1011, 467)
    manifest = dict(cells_rc=[[i, 0] for i in range(55)], logs=[-10.]*55)
    raw = np.arange(np.prod(outer.shape)).reshape(outer.shape)
    axes = study.kl.site_data(manifest, outer)
    for grid in (base, middle, outer):
        crop = grid.window_in(outer)
        site = study.kl.site_data(manifest, grid)
        for i in (0, 1):
            np.testing.assert_array_equal(site[i], axes[i][crop[i]])
            np.testing.assert_array_equal(site[i+2], axes[i+2])
        temperature = raw[crop][166:-167, 166:-167]
        roi = study.kl.aligned_roi(temperature, np.subtract(grid.shape, 100), grid)
        np.testing.assert_array_equal(roi, raw[270:350, 368:432])


@pytest.mark.parametrize("shape", [(544, 544), (576, 543), (1089, 800), (1600, 800), (576, 2592)])
def test_invalid_site_grid(shape):
    with pytest.raises(ValueError, match="multiples"):
        study.kl.SiteGrid(shape)


def test_paired_inference_uses_identical_sampling_fields(tmp_path):
    base, outer = study.kl.SiteGrid(), study.kl.SiteGrid((608, 608))
    with pytest.raises(ValueError, match="contain"):
        outer.window_in(base)
    case = study.scenarios([250], ["isotropic"], 3.)[0]
    sampler = ConditionalGaussian(np.arange(608)*5., np.arange(608)*5.,
                                  [[0., 0.]], [-10.], lengths_m=(250., 250.))

    def predict(k):
        diag = dict(fraction_below=0., fraction_above=0.)
        return (21+np.log10(k[166:-167, 166:-167])), dict(cnn1=diag, cnn3=diag)

    def run(grid):
        out = tmp_path/str(grid.shape[0])
        study.infer(out, case, sampler, predict, 2, 101, "test", grid, outer)
        with np.load(out/"draws"/"0000000.npz", allow_pickle=False) as rec:
            return dict(rec)

    small, large = run(base), run(outer)
    for key in ("sampling_sha256", "log_weight"):
        np.testing.assert_array_equal(small[key], large[key])
    assert np.all(small["parent_sha256"] != large["parent_sha256"])
    np.testing.assert_array_equal(large["sampling_sha256"], large["parent_sha256"])
    for key in ("permeability_m2", "temperature_C"):
        np.testing.assert_array_equal(small[key], large[key][:, :243, 32:-32])


def test_domain_comparison_separates_new_area_and_overlap(tmp_path):
    base, outer = study.kl.SiteGrid(), study.kl.SiteGrid((608, 608))
    small, large = tmp_path/"small", tmp_path/"large"
    model = dict(files_sha256=[], pressure_run="RUN_4", device="cpu", manifest_sha256="wells")

    axes = np.arange(608)*5., np.arange(608)*5.
    sampler = ConditionalGaussian(*axes, [[0., 0.]], [-10.], lengths_m=(250., 250.))
    case = study.scenarios([250], ["isotropic"], 3.)[0]
    for grid, path in ((base, small), (outer, large)):
        args = Namespace(grid=grid, sampling=outer, screen_only=False, seed=3, draws=2, threads=1)
        digest = study.plan_run(path, args, model, [case])

        def predict(k):
            diag = dict(fraction_below=0., fraction_above=0.)
            t = np.full(grid.output, 11., dtype=np.float32)
            if grid == outer:
                t[-1, -1] = 12.       # outside
                t[112, 106+32] = 11.5  # shared pump cell
            return t, dict(cnn1=diag, cnn3=diag)

        study.infer(path/case["name"], case, sampler, predict, 2, 3, digest, grid, outer)
    first, second = compare_domains.compare(small, large)
    assert first["change_m2"] == pytest.approx(50.)
    assert first["overlap_change_m2"] == second["outside_m2"] == pytest.approx(25.)
    assert first["roi_rmse_C"] == pytest.approx(.5 / np.sqrt(80*64))
    assert second["overlap_change_m2"] == 0.
    assert first["change_mcse_m2"] == pytest.approx(0.)
    chunk = small/case["name"]/"draws"/"0000000.npz"
    with np.load(chunk) as data:
        rec = dict(data)
    rec["sampling_sha256"][0] = "different"
    np.savez(chunk, **rec)
    with pytest.raises(ValueError, match="sampling_sha256"):
        compare_domains.compare(small, large)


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
    rounded = np.full((3, 3), 11.1, dtype=np.float32)
    assert float(rounded[0, 0]) > 11.1
    assert metrics.boundary(rounded, 11.1, ((1, 1),))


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
    with pytest.raises(SystemExit):
        study.main([*args, "--sample-shape", "1344", "800"])
    with pytest.raises(SystemExit):
        study.main([*args, "--shape", "1088", "800", "--sample-shape", "1344", "736"])
