"""Input–error coupling on controlled fields and a mock PFLOTRAN HDF5 output."""
import csv
import json
import sys
import zipfile

import h5py
import numpy as np
import pytest

from examples.paired_pce_5080 import conditional_kl as kl
from examples.paired_pce_5080 import error_coupling as study
from examples.paired_pce_5080 import error_model as uq


def test_signed_error_fit_modes_and_sensitivity():
    x = study.axis_design([3, 1], 1.5)
    low = np.broadcast_to(np.exp(x[:, 1, None, None]), (5, 2, 3)).copy()
    high = low+(.4+2*x[:, 0]-x[:, 2])[:, None, None]
    model = uq.ErrorPCE.fit(x, low, high, [3, 1])
    np.testing.assert_allclose(model.coefficients[:, 0, 0], [.4, -1., 2.])
    np.testing.assert_allclose(model.sobol()[:, 0, 0], [.2, .8])
    other = np.ones((3, 10))
    other[:, 1] = [-10, 0, 10]
    np.testing.assert_allclose(model.predict_error(other), 1.4)
    with pytest.raises(ValueError, match="Rank-deficient"):
        uq.ErrorPCE.fit(x, low, high, [1, 2])
    with pytest.raises(ValueError, match="aligned"):
        uq.ErrorPCE.fit(x, low, high[:1], [1])


def test_weighted_risk_and_variance_decomposition():
    x = np.array([-1., 0., 1.])[:, None, None]
    e = np.broadcast_to(x, (3, 80, 64)).copy()
    low = 12.-2*e
    k = (2+e)*1e-10
    k[:, 28, 32] = 2.e-10
    original = low.copy()
    w = np.array([.1, .7, .2])
    maps = uq.coupling_maps(k, low, e, w, .5)
    np.testing.assert_array_equal(low, original)
    np.testing.assert_allclose(maps["mean_C"], .1)
    np.testing.assert_allclose(maps["variance_C2"], .29)
    np.testing.assert_allclose(maps["probability_abs_gt"], .3)
    np.testing.assert_allclose(maps["q05_C"], -1.)
    np.testing.assert_allclose(maps["q50_C"], 0.)
    np.testing.assert_allclose(maps["q95_C"], 1.)
    np.testing.assert_allclose(maps["upstream_pump_k_error_covariance_m2_C"], .29e-10)
    np.testing.assert_allclose(maps["downstream_pump_k_error_covariance_m2_C"], 0., atol=1e-24)
    np.testing.assert_allclose(maps["twice_lgcnn_error_covariance_C2"], -4*.29)
    np.testing.assert_allclose(maps["implied_variance_C2"], .29)
    assert not uq.error_maps(e, w, 1.)["probability_abs_gt"].any()
    with pytest.raises(ValueError, match="normalized"):
        uq.error_maps(e, w*2, .2)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    pilot = tmp_path/"kl"
    pilot.mkdir()
    study.write_json(pilot/"study.json", dict(**study.geometry(), seed=88, manifest_sha256="dummy"))
    (pilot/"generator.npz").write_bytes(b"fixture")
    root = tmp_path/"coupling"

    class Generator:
        dimension = 12

        def sample(self, n, seed):
            x = np.random.default_rng(seed).standard_normal((n, self.dimension))
            return x, np.ones(n)/n

        def generate(self, xi):
            return np.full(study.domain.PARENT, (100+np.dot(xi, np.arange(1, 11)))*1.e-12)

    def fake_predict(k):
        return np.full(study.ROI, 11.+k[0, 0]*1.e10)

    monkeypatch.setattr(kl.BoundedKL, "load", lambda _: Generator())
    monkeypatch.setattr(kl, "frozen_predictor", lambda *_: (
        fake_predict, {"pressure_sha256": "p", "files_sha256": {"m": "abc"}}))
    assert study.main(["prepare", "--kl-pilot", str(pilot), "--root", str(root),
                       "--draws", "14", "--zip"]) == 0
    with zipfile.ZipFile(root.with_suffix(".zip")) as z:
        assert len(z.namelist()) == 15
        assert "coupling.json" in z.namelist() and "samples.npz" in z.namelist()
    return root


@pytest.fixture
def solver(prepared, monkeypatch):
    calls = []
    _, samples = study.load_package(prepared)
    monkeypatch.setenv("PFLOTRAN_EXE", sys.executable)
    monkeypatch.setattr(study.domain.runner, "write_mesh", lambda *args: None)

    def launch(cmd, cwd, **kwargs):
        i = int(cwd.parent.name)
        calls.append(i)
        with h5py.File(cwd/"permeability.h5") as h:
            k = h["Permeability"][:]
        material = np.ones(k.size)
        for file in cwd.glob("*.vs"):
            material[int(file.read_text())-1] = 2
        x = samples["coordinates"][i]
        error = .3 + x[0]*.1 - x[1]*.2
        t = float(samples["lgcnn_C"][i, 0, 0])+error
        with h5py.File(cwd/"pflotran.h5", "w") as h:
            g = h.create_group("   9 Time  2.75000E+01 y")
            g["Permeability [m^2]"] = k
            g["Material ID"] = material
            g["Liquid Pressure [Pa]"] = np.full(k.size, 8.e5)
            g["Temperature [C]"] = np.full(k.size, t)
        return study.domain.runner.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(study.domain.runner.subprocess, "run", launch)
    return calls


def test_cost_control_reference_only_fit_validation_and_resume(prepared, solver, capsys):
    root = prepared
    common = ["--root", str(root), "--grid", "448x416"]
    args = ["run", *common]
    assert study.main([*args, "--dry-run"]) == 0
    assert "12 PFLOTRAN launches needed" in capsys.readouterr().out
    assert not solver and not (root/"tasks").exists()
    assert study.main([*args, "--task", "0"]) == 0
    first, = root.glob("coupling-report-*")
    assert solver == [0] and not (first/"error_pce.npz").exists()
    assert study.domain.read_json(first/"summary.json")["status"] == "incomplete_fit"
    with np.load(first/"fixed_reference_deviation.npz") as f, np.load(root/"samples.npz") as s:
        np.testing.assert_allclose(f["variance_C2"], s["lgcnn_C"][12:].astype(float).var(axis=0))
    assert study.main([*args, "--task", *map(str, range(1, 7))]) == 0
    second, = set(root.glob("coupling-report-*"))-{first}
    assert study.domain.read_json(second/"summary.json")["status"] == "incomplete_validation"
    assert not (second/"validation.csv").exists()
    assert study.main([*args, "--ipvs", "--exe", sys.executable, "--zip"]) == 0
    archive, = root.glob("coupling-report-*.zip")
    final = archive.with_suffix("")
    assert study.domain.read_json(final/"summary.json")["status"] == "complete"
    with zipfile.ZipFile(archive) as z:
        assert not any(n.endswith(".h5") for n in z.namelist())
    with (final/"validation.csv").open(newline="") as f:
        scores = {r["estimator"]: float(r["rmse_C"]) for r in csv.DictReader(f)}
    assert scores["pce"] < 1.e-11 and scores["zero"] > .05
    # Validation outputs have no influence on the estimated error coefficients.
    with np.load(second/"error_pce.npz") as a, np.load(final/"error_pce.npz") as b:
        np.testing.assert_array_equal(a["coefficients_C"], b["coefficients_C"])
    with np.load(final/"joint_samples.npz") as f, np.load(root/"samples.npz") as s:
        np.testing.assert_array_equal(f["lgcnn_C"], s["lgcnn_C"][12:])
        assert len(f["weights"]) == 14
    assert study.main(args) == 0
    assert study.main(["report", *common]) == 0
    assert study.main(["run", "--root", str(root), "--grid", "576x544", "--dry-run"]) == 0
    assert "12 PFLOTRAN launches needed on 576x544" in capsys.readouterr().out
    assert solver == list(range(12))


def test_preflight_guards_before_spending(prepared, solver):
    args = ["run", "--root", str(prepared), "--grid", "576x544"]
    assert study.main([*args, "--task", "0", "0"]) == 1
    assert study.main([*args, "--task", "12"]) == 1
    assert study.main([*args, "--threshold", "nan"]) == 1
    np.save(prepared/"fields/11.npy", np.ones(study.domain.PARENT))
    assert study.main(args) == 1
    assert not solver
    (prepared/"samples.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="samples"):
        study.load_package(prepared)


def test_standalone_uq_and_matched_validation(prepared, solver, tmp_path):
    from examples.paired_pce_5080 import permeability_uq as report

    # A two-file copy must suffice for direct UQ, even without any solver inputs.
    cached = tmp_path/"cached"
    cached.mkdir()
    for name in ("samples.npz", "coupling.json"):
        (cached/name).write_bytes((prepared/name).read_bytes())
    direct = tmp_path/"direct"
    args = ["--root", str(cached), "--out", str(direct), "--no-plots", "--zip"]
    assert report.main(args) == 0 and not solver
    assert report.main(args) == 1
    summary = json.loads((direct/"summary.json").read_text())
    assert summary["first_sample_row"] == 12 and summary["draws"] == 14
    assert "pce" not in summary and "validation" not in summary
    with np.load(cached/"samples.npz") as inputs, np.load(direct/"temperature.npz") as output:
        t = inputs["lgcnn_C"][12:].astype(float)
        np.testing.assert_allclose(output["mean_C"], t.mean(axis=0))
        np.testing.assert_allclose(output["variance_C2"], t.var(axis=0))
    with zipfile.ZipFile(direct.with_suffix(".zip")) as z:
        assert "report.html" in z.namelist() and "samples.npz" not in z.namelist()
    (cached/"samples.npz").write_bytes(b"bad")
    assert report.main(["--root", str(cached), "--no-plots"]) == 1

    common = ["--root", str(prepared), "--grid", "448x416"]
    out = tmp_path/"partial"
    assert report.main([*common, "--out", str(out), "--no-plots"]) == 0 and not solver
    assert not (out/"validation.npz").exists()
    assert json.loads((out/"summary.json").read_text())["validation"]["status"] == "incomplete"
    # No axis tasks are needed to measure held-out accuracy.
    assert study.main(["run", *common, "--task", "7", "8", "9", "10", "11", "--run-only"]) == 0
    full = tmp_path/"matched"
    assert report.main([*common, "--out", str(full), "--no-plots"]) == 0
    result = json.loads((full/"summary.json").read_text())
    assert result["validation"]["status"] == "complete"
    assert result["direct"] == summary["direct"] and solver == list(range(7, 12))
    with np.load(prepared/"samples.npz") as rec:
        x = rec["coordinates"][7:12]
        e = .3 + x[:, 0]*.1 - x[:, 1]*.2
        assert result["validation"]["rmse_C"] == pytest.approx(np.sqrt(rec["validation_weights"]@e**2))
