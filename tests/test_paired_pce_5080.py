import json

import numpy as np
import pytest

from subsurface_uq.experiments.legacy.paired_5080 import K_BOX, RUNS, T_BOX, select_pumps, window
from subsurface_uq.experiments.legacy.paired_pce_5080 import fit_and_evaluate
from subsurface_uq.experiments.legacy.paired_pce_audit import audit, load_fit
from subsurface_uq.io import sha256_file
from subsurface_uq.pce.multifidelity import PairedHermitePCE
from subsurface_uq.sampling.patch_copula import PatchCopula


def test_paired_field_recovery_and_moments():
    x = np.random.default_rng(99).normal(size=(30, 2))
    t = x[:, 0]
    low = (10 + 3*t + x[:, 1]**2)[:, None, None] * np.ones((1, 2, 3))
    high = low + (1 - 2*t)[:, None, None]
    ids = np.array([4, 18, 19, 3, 10, 26])
    model = PairedHermitePCE.fit(x, low, ids, high[ids])
    np.testing.assert_allclose(model.predict(x), high, atol=1e-12)
    mean, variance = model.moments()
    np.testing.assert_allclose(mean, 12.)
    np.testing.assert_allclose(variance, 3.)
    np.testing.assert_allclose(sum(model.variance_components()), variance)
    np.testing.assert_allclose(model.variance_components()[-1], -12.)
    with pytest.raises(ValueError, match="distinct"):
        PairedHermitePCE.fit(x,low,[1,1,3],high[:3])
    with pytest.raises(ValueError, match="Underdetermined"):
        PairedHermitePCE.fit(x,low,[1,2],high[:2])
    with pytest.raises(ValueError, match="Rank-deficient"):
        PairedHermitePCE.fit(x*0,low,ids,high[ids])


def test_truncated_copula_and_conditioning():
    rng = np.random.default_rng(75)
    k = 10**rng.normal(-9.5, .25, (40, 4, 5))
    bounds = [1e-11, 1e-8]
    c = PatchCopula.fit(k, bounds, 4)
    np.testing.assert_allclose(np.sum(c.modes**2, axis=-1), 1.)
    x = rng.normal(size=(1000, 4))
    kp = c.generate(x[:8])
    assert np.all((kp >= bounds[0]) & (kp <= bounds[1]))
    np.testing.assert_allclose(c.project(kp), x[:8], atol=1e-9)
    z = c.condition_one(x, (2,1), 2e-10)
    np.testing.assert_allclose(c.generate(z)[:,2,1], 2e-10, atol=0, rtol=1e-10)
    with pytest.raises(ValueError):
        c.condition_one(x, (2,1), 1e-12)


def test_pump_windows_exclude_neighbours_and_keep_origin():
    hp = np.ones((400,400))
    hp[20,20] = hp[80,90] = hp[135,190] = hp[136,190] = hp[330,80] = 2
    selected = select_pumps(hp,(25,25),(300,300))
    np.testing.assert_array_equal(selected, [[80,90]])
    assert window(selected[0],T_BOX,(25,25)) == (slice(56,96), slice(57,74))
    assert hp[window(selected[0],K_BOX)].shape == (64,33)


def test_pipeline_no_heldout_or_unpaired_label_leakage(tmp_path):
    rng = np.random.default_rng(36)
    folder = tmp_path / "pairs"
    folder.mkdir()
    recs = []
    for name in RUNS:
        path = folder / f"{name}.npz"
        k = 10**rng.normal(-9.6,.21,size=(12,64,33))
        low = 11 + rng.normal(size=(12,40,17))
        np.savez(path, k=k, low=low, high=low+.3, centers=np.zeros((12,2),dtype=int))
        recs.append(dict(run=name,input_box=K_BOX,output_box=T_BOX,years=27.5,
                         selected=len(k),pairs_sha256=sha256_file(path)))
    def fit(subdir):
        (folder/"pairs.json").write_text(json.dumps(dict(runs=recs,release="5080",bounds_m2=[1e-11,1e-8])))
        fit_and_evaluate(folder,tmp_path/subdir,dimension=2,budget=6,draws=500)
        with np.load(tmp_path/subdir/"model.npz") as f:
            return dict(f)
    first = fit("a")
    checks = audit(folder, tmp_path/"a", repeats=3, draws=128)
    assert RUNS[0] not in checks
    for name in RUNS[1:]:
        assert 0 <= checks[name]["beats_raw"] <= 3
        assert 0 <= checks[name]["one_cell"]["covered90"] <= 12
    copula, model, meta = load_fit(tmp_path/"a")
    with np.load(tmp_path/"a"/"samples.npz") as samples, np.load(tmp_path/"a"/"moments.npz") as maps:
        x = copula.condition_one(samples["coordinates"], (8,16), meta["one_cell_example"]["observed_k_m2"])
        fields = model.predict(x)
        np.testing.assert_allclose(fields.mean(axis=0), maps["one_cell_mean_C"])
        np.testing.assert_allclose(fields.var(axis=0, ddof=1), maps["one_cell_variance_C2"])
        np.testing.assert_allclose(fields.mean(axis=(1,2)), samples["conditioned_roi_mean_C"])
    for record in recs:
        path = folder / (record["run"]+".npz")
        with np.load(path) as f:
            data = dict(f)
        if record["run"] == RUNS[0]:
            data["high"][np.setdiff1d(np.arange(12),first["paired"])] += 500
        else:
            data["k"] *= 1.03
            data["low"] -= 50
            data["high"] += 50
        np.savez(path, **data)
        record["pairs_sha256"] = sha256_file(path)
    second = fit("b")
    for key in first:
        np.testing.assert_array_equal(first[key],second[key])
    with (folder/"RUN_1.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError,match="modified pairs"):
        fit_and_evaluate(folder,tmp_path/"bad")
