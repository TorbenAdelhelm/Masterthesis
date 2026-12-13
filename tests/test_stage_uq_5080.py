"""Numerics, pairing and restart tests without private checkpoints."""
import csv
import json
import zipfile
from argparse import Namespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from examples.paired_pce_5080 import (conditional_kl as kl, gaussian_study as gs,
                                      stage_metrics as sm, stage_replay as sr, stage_uq)


def test_online_maps_equal_weighted_ensemble():
    rng = np.random.default_rng(42)
    fields = rng.normal(size=(8, 7, 9, 6))
    fields[:, 3] = np.hypot(fields[:, 1], fields[:, 2])
    fields[:, 4:6] = np.maximum(0., fields[:, 4:6])
    fields[:, -1] += 11.
    w = np.arange(8)/28.
    acc = sm.Moments(fields.shape[-2:])
    for x, weight in zip(fields, w):
        acc.add(x, weight)
    maps = acc.maps()
    mean = np.average(fields, weights=w, axis=0)
    dv = fields-mean
    sd = np.sqrt(np.average(dv**2, weights=w, axis=0))
    for j, name in enumerate(sm.FIELDS):
        np.testing.assert_allclose(maps[name+"_mean"], mean[j], atol=1e-6)
        np.testing.assert_allclose(maps[name+"_sd"], sd[j], atol=1e-6)
    for i, j in sm.PAIRS:
        cov = np.average(dv[:, i]*dv[:, j], weights=w, axis=0)
        den = sd[i]*sd[j]
        corr = np.divide(cov, den, out=np.full_like(cov, np.nan), where=den > 0)
        np.testing.assert_allclose(maps[f"r_{sm.FIELDS[i]}__{sm.FIELDS[j]}"], corr, atol=1e-6)
    for tag, good in [("center_probability", fields[:, 4] > 0),
                      ("outer_probability", fields[:, 5] > 0),
                      ("probability_gt11.1", fields[:, 6] > 11.1)]:
        np.testing.assert_allclose(maps[tag], np.average(good, weights=w, axis=0))


def test_direction_wraparound_stagnation_and_undefined_correlations():
    acc = sm.Moments((1, 4))
    a = np.zeros((7, 1, 4))
    for sign in (-1, 1):
        a[1, 0] = [sign*.001, 0, sign, 1+sign]
        a[2, 0] = [-1, 0, 0, 0]
        a[3] = np.hypot(a[1], a[2])
        acc.add(a, .5)
    m = acc.maps()
    assert abs(m["direction_deg"][0, 0]) == pytest.approx(180)
    assert m["direction_circular_variance"][0, 0] < 1e-5
    assert np.isnan(m["direction_deg"][0, 1:3]).all()
    assert np.isnan(m["direction_circular_variance"][0, 1])
    assert m["direction_circular_variance"][0, 2] == 1
    assert m["direction_valid_probability"][0, 3] == .5
    assert m["direction_deg"][0, 3] == 90
    assert np.isnan(m["r_speed_m_y__temperature_C"]).all()
    with pytest.raises(ValueError):
        acc.add(a, -1.)


def test_physical_alignment_reach_and_disconnected_cells():
    grid = kl.SiteGrid((608, 608))
    shape = tuple(n-188 for n in grid.shape)
    k = np.full(grid.shape, 1.e-10)
    r, c = grid.output_pumps[0]
    v = np.zeros((2, *shape))
    v[:, r+72, c+72] = [3., 4.]
    stream = np.zeros_like(v)
    stream[0, r+72:r+77, c+72] = .25
    stream[1, r+72, [c+71, c+75]] = [1.5, .2]
    t = np.full(grid.output, 10.6)
    t[r, c] = t[-1, -1] = 12.
    f = sm.align(grid, k, v, stream, t)
    s, sections = sm.measure(f, grid)
    assert s["pump1_speed_m_y"] == 5.
    assert s["center_reach_m"] == 20
    assert s["area_gt11.1_m2"] == 50 and s["pump_edge_gt11.1"] == 0
    assert sections[1, r] == 5 and np.isnan(sections[1, r+1])
    with pytest.raises(ValueError, match="geometry"):
        sm.align(grid, k, v[:, :-1], stream, t)


def test_conditional_sections_and_prefix_weights():
    x = np.array([[[1, np.nan]], [[np.nan, np.nan]], [[5, np.nan]]])
    w = np.array([.1, .6, .3])
    rows = sm.profiles(np.repeat(x, 2, axis=1), w, (0, 0))
    assert rows[0]["hit_probability"] == pytest.approx(.4)
    assert rows[0]["conditional_ess"] == pytest.approx(1.6)
    assert rows[0]["mean_offset_m"] == pytest.approx(4.)
    assert rows[1]["sd_offset_m"] is None and rows[1]["hit_probability"] == 0.
    records = [dict(x=i, y=-i, z=2) for i in range(3)]
    conv, pairs = sm.scalar_tables(records, w)
    assert conv[0]["draws"] == 2 and conv[0]["mean"] == pytest.approx(6/7)
    assert conv[3]["mean"] == pytest.approx(1.2)
    assert pairs[0]["correlation"] == pytest.approx(-1)
    assert pairs[1]["correlation"] is None


def fake_predict(field):
    inner = field[94:-94, 94:-94]
    v = np.stack((inner*1e10, inner*2e10))
    return v, np.maximum(0., v-1.), (21+np.log10(field[166:-167, 166:-167])).astype(np.float32)


@pytest.fixture()
def source(tmp_path):
    src = tmp_path/"gaussian"
    grid, sampling = kl.SiteGrid(), kl.SiteGrid((608, 608))
    args = Namespace(grid=grid, sampling=sampling, screen_only=False, seed=3, draws=4, threads=1)
    case = gs.scenarios([250], ["isotropic"], 3.)[0]
    site = (np.arange(608)*5., np.arange(608)*5., [[0., 0.]], [-10.])
    h = gs.plan_run(src, args, dict(device=dict(selected="cpu")), [case])

    def predict(k):
        x = dict(fraction_below=0., fraction_above=0.)
        return fake_predict(k)[2], dict(cnn1=x, cnn3=x)

    with threadpool_limits(1):
        sampler = gs.ConditionalGaussian(*site, lengths_m=(250., 250.))
        gs.infer(src/case["name"], case, sampler, predict, 4, 3, h, grid, sampling)
    return src, site, case


def test_replay_checks_sampling_parent_weights_and_temperature(source):
    src, site, case = source
    p, h, grid, sampling, count, _ = sr.read_plan(src, None, 3)
    files, w = sr.chunks(src, case, p, h, count)
    assert w.shape == (3,) and w.sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="changed"):
        sr.load_chunk(files[0], "bad")
    with threadpool_limits(1):
        sampler = gs.ConditionalGaussian(*site, lengths_m=(250., 250.))
        for key in ("sampling_sha256", "parent_sha256", "permeability_m2", "log_weight", "temperature_C"):
            rec = sr.load_chunk(files[0], sr.sha(files[0]))
            rec[key][1] = 42
            with pytest.raises(ValueError, match="mismatch"):
                sr.replay(case, 3, 1, rec, sampler, fake_predict, grid, sampling)
    with pytest.raises(ValueError, match="Unmatched"):
        sr.chunks(src, case, p, "bad", count)
    with pytest.raises(ValueError):
        sr.read_plan(src, ["../other"], None)
    with pytest.raises(ValueError):
        sr.read_plan(src, None, 5)
    with pytest.raises(ValueError, match="Missing"):
        sr.chunks(src/"not_available", case, p, h, count)


def test_reject_incompatible_metadata(source):
    src, _, _ = source
    plan = json.loads((src/"study.json").read_text())
    for key, value in (("cell_m", 15), ("pumps_output_rc", [[10, 4], [20, 4]]),
                       ("screen_only", True), ("schema", 1)):
        gs.write_json(src/"study.json", {**plan, key: value})
        with pytest.raises(ValueError):
            sr.read_plan(src, None, None)


def test_partial_checkpoint_resume_and_publication(source, tmp_path, monkeypatch):
    src, site, case = source
    out = tmp_path/"stage"
    folder = out/case["name"]
    calls = []

    def interrupted(k):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("interruption")
        return fake_predict(k)

    monkeypatch.setattr(sr, "prepare", lambda *a: (site, interrupted, dict(selected="cpu")))
    argv = ["--source", str(src), "--out", str(out), "--checkpoint-every", "2"]
    stage_uq.main([*argv, "--check-only"])
    assert not calls and not out.exists()
    with pytest.raises(RuntimeError, match="interruption"):
        stage_uq.main(argv)
    assert (folder/"progress.npz").is_file()
    assert not (out/"stage_review.zip").exists()
    stage_uq.main(argv)
    assert len(calls) == 5
    stage_uq.main(argv)
    assert len(calls) == 5 and not (folder/"progress.npz").exists()
    assert json.loads((folder/"summary.json").read_text())["exact_replays"] == 4
    with (folder/"samples.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    assert len(samples) == 4
    with np.load(src/case["name"]/"draws"/"0000000.npz") as original:
        w = gs.softmax(original["log_weight"])
        expected = np.average(original["temperature_C"], weights=w, axis=0)
    with np.load(folder/"maps.npz") as m:
        np.testing.assert_allclose(m["temperature_C_mean"], expected, atol=1e-6)
    with zipfile.ZipFile(out/"stage_review.zip") as z:
        assert z.testzip() is None
        assert case["name"]+"/stages.png" in z.namelist()
        assert case["name"]+"/maps.npz" not in z.namelist()
    with pytest.raises(SystemExit):
        stage_uq.main([*argv, "--draws", "2"])
    with pytest.raises(SystemExit):
        stage_uq.main([*argv, "--out", str(src/"overwrite")])
    (folder/"samples.csv").write_text("corrupted")
    with pytest.raises(SystemExit):
        stage_uq.main(argv)
