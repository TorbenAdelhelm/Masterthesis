"""Numerical checks for temperature UQ using small, known distributions."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from examples.paired_pce_5080 import conditional_kl as kl
from examples.paired_pce_5080 import permeability_uq as study
from examples.paired_pce_5080 import temperature_stats as stats


def test_weighted_fields_strict_events_and_nonlinear_functionals():
    t = np.array([[[0., 4.]], [[1., 1.]], [[3., 0.]], [[8., 10.]]])
    w = np.array([.05, .65, .30, 0.])
    maps, samples = stats.fields(t, w, [1., 3.], 5)
    np.testing.assert_allclose(maps["mean_C"], [[1.55, .85]])
    np.testing.assert_allclose(maps["variance_C2"], [[3.35-1.55**2, 1.45-.85**2]])
    np.testing.assert_allclose(maps["sd_C"]**2, maps["variance_C2"])
    np.testing.assert_array_equal(maps["q05_C"], [[0., 0.]])
    np.testing.assert_array_equal(maps["q50_C"], [[1., 1.]])
    # Column two has CDF(1) = .95 exactly, so the inverse CDF stops at 1.
    np.testing.assert_array_equal(maps["q95_C"], [[3., 1.]])
    np.testing.assert_allclose(maps["probability_gt"], [[[.3, .05]], [[0., .05]]])
    np.testing.assert_array_equal(samples["peak_C"], [4, 1, 3, 10])
    np.testing.assert_array_equal(samples["area_m2"], [[25, 25], [0, 0], [25, 0], [50, 50]])
    rows = stats.summary(maps, samples)
    assert rows["peak_C"]["mean"] == pytest.approx(1.75)
    for i, area in enumerate(rows["areas"]):
        mass = maps["probability_gt"][i].sum()*25
        assert area["area_m2"]["mean"] == pytest.approx(mass)


def test_weighted_associations_and_prefixes_with_degenerate_cells():
    x = np.arange(5.)[:, None]
    k = np.power(10., x[:, :, None]-12.)
    t = 14.-x[:, :, None]
    w = np.array([.1, .3, .35, .15, .1])
    maps, samples = stats.fields(t, w, [11., 20.], 1)
    results, r = stats.sensitivity(k, t, np.column_stack((x, -x)), samples)
    np.testing.assert_allclose(results["local_log10_k_temperature_r"], -1.)
    np.testing.assert_allclose(results["kl_temperature_r"].ravel(), [-1., 1.])
    np.testing.assert_allclose(r[:, 0], [-1., 1.])
    assert np.isnan(r[:, 2]).all() and np.isnan(results["log10_k_area_r"][1]).all()
    conv = stats.convergence(t, maps, samples)
    assert [row["draws"] for row in conv[::2]] == [2, 4, 5]
    assert conv[0]["ess"] == pytest.approx(1.6)
    assert conv[0]["mean_peak_C"] == pytest.approx(13.25)
    assert conv[0]["peak_mean_mcse_C"] == pytest.approx(np.sqrt(2)*.1875)
    assert conv[0]["mean_cell_variance_C2"] == pytest.approx(.1875)
    assert conv[-1]["mean_map_rmse_C"] == pytest.approx(0.)
    assert conv[-1]["probability_map_rmse"] == pytest.approx(0.)
    constant, _ = stats.fields(np.full_like(t, 11.1), w, [11.1], 5)
    assert constant["variance_C2"].item() == 0
    assert constant["probability_gt"].item() == 0


@pytest.mark.parametrize("weights, limits", [
    ([.8, .8], [11.]), ([-.1, 1.1], [11.]), ([1.], [11.]), ([.5, .5], [np.nan]),
    ([.5, .5], []), ([.5, .5], [11., 11.])])
def test_bad_inputs(weights, limits):
    with pytest.raises(ValueError):
        stats.fields(np.ones((2, 2, 1)), weights, limits, 5)


def test_pce_out_of_sample_and_provenance(tmp_path, monkeypatch):
    # A quadratic with an interaction must be recovered exactly by the full basis.
    pilot = tmp_path/"pilot"
    pilot.mkdir()
    axes = np.arange(5.)
    generator = kl.BoundedKL.fit(axes, axes, [[1., 1.]], [-10.], order=4)
    design = kl.make_design(pilot, generator, SimpleNamespace(train=80, validation=4, seed=4))
    geometry = dict(shape_rc=[576, 544], roi_rc=[80, 64], pumps_rc=[[278, 272], [298, 272]],
                    years=27.5, cell_m=5)
    plan = dict(**geometry, seed=8, source_manifest_sha256="wells", model_file_hashes=["abc"],
                pressure_sha256="p", generator_sha256=study.sha(pilot/"generator.npz"))
    spec = dict(**geometry, dimensions=[10], seed=4, manifest_sha256="wells", train=80, validation=4)
    (pilot/"study.json").write_text(json.dumps(spec))
    (pilot/"model.json").write_text(json.dumps(dict(pressure_sha256="p", files_sha256={"m": "abc"})))

    def response(x):
        return (12.+x[:, 0]*x[:, 1]-2*x[:, 3])[:, None, None]

    train = design["train"][0]
    monkeypatch.setattr(kl, "read_predictions", lambda *args: response(train))
    x, w = generator.sample(25, np.random.SeedSequence(8).spawn(2)[1])
    x = x[:, :10]
    t = response(x)
    maps, _ = stats.fields(t, w, [11.1], 5)
    result = study.benchmark(tmp_path, pilot, plan, x, t, w, maps)
    quad = result["models"]["quadratic"]
    assert quad["rmse_C"] < 1.e-10 and quad["terms"] == 66
    assert quad["variance_ratio"] == pytest.approx(1.)
    assert result["models"]["linear"]["rmse_C"] > .01
    with pytest.raises(ValueError, match="matching"):
        study.benchmark(tmp_path, pilot, dict(plan, pressure_sha256="bad"), x, t, w, maps)
    with pytest.raises(ValueError, match="disjoint"):
        study.benchmark(tmp_path, pilot, plan, train[:25, :10], t, w, maps)
    with pytest.raises(ValueError, match="weights"):
        study.benchmark(tmp_path, pilot, plan, x, t, w[::-1], maps)
