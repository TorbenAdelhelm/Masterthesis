"""Quantile forest on the paired validate-pairs fields, using the fake solver of the domain tests."""
import csv
import json
import sys
import zipfile

import h5py
import numpy as np
import pytest
from scipy.ndimage import uniform_filter

pytest.importorskip("sklearn")

from examples.pflotran_5080 import domain_study as study
from examples.pflotran_5080 import quantile_forest as qf


def smooth_field(scales, seed):
    z = uniform_filter(np.random.default_rng(seed).standard_normal(study.PARENT), size=9)
    return np.clip(10**(study.MU + study.SD*z/z.std()), *study.BOUNDS)


def fake_solver(monkeypatch):
    def launch(cmd, cwd, **kwargs):
        with h5py.File(cwd/"permeability.h5") as h:
            k = h["Permeability"][:]
        material = np.ones(k.size)
        for file in cwd.glob("*.vs"):
            material[int(file.read_text())-1] = 2
        with h5py.File(cwd/"pflotran.h5", "w") as h:
            g = h.create_group("   9 Time  2.75000E+01 y")
            g["Permeability [m^2]"] = k
            g["Material ID"] = material
            y, x = np.indices(json.loads((cwd/"run.json").read_text())["shape_rc"])
            g["Liquid Pressure [Pa]"] = 8.e5 + study.CELL * (2*x.ravel() - 3*y.ravel())
            g["Liquid X-Velocity [m_per_y]"] = np.full(k.size, 3.)
            g["Liquid Y-Velocity [m_per_y]"] = np.full(k.size, 4.)
            g["Temperature [C]"] = 10.6 + (material-1)*3 + k*1.e8
        return study.runner.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(study.runner.subprocess, "run", launch)
    monkeypatch.setenv("PFLOTRAN_EXE", sys.executable)
    monkeypatch.setattr(study.runner, "write_mesh", lambda *args: None)


@pytest.fixture(scope="module")
def solved_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("qrf") / "study"
    with pytest.MonkeyPatch.context() as monkeypatch:
        fake_solver(monkeypatch)
        monkeypatch.setattr(study, "permeability", smooth_field)
        assert study.main(["plan", "--root", str(root), "--draws", "4"]) == 0
        assert study.main(["validate-pairs", "--root", str(root), "--run-only"]) == 0
    return root


def reports(root):
    return sorted(p for p in root.glob("qrf-pairs-report-*") if p.is_dir())


FAST = ["--n-estimators", "20", "--stride", "4", "--threads", "1"]


def test_design_uses_the_fixed_pump_window_and_known_geometry():
    row = np.arange(study.PARENT[0], dtype=float)[:, None] * np.ones((1, study.PARENT[1]))
    parent = 10**(-10 + 0.001*row)  # log10 k grows linearly downstream
    for shape in (qf.TARGETS["candidate"], qf.TARGETS["reference"]):
        x, names = qf.design(parent, shape, [2, 7])
        r0 = qf.runner.pump_cells(shape, "along", study.SPACING)[0][0] + (study.PARENT[0]-shape[0])//2
        assert x.shape == (80*64, 7)
        assert names == [*qf.POSITION, "log10_k", "mean_log10_k_25m", "mean_log10_k_75m", "path_mean_log10_k"]
        grid = x.reshape(80, 64, -1)
        assert grid[8, 32, 0] == 0 and grid[8, 32, 1] == 0 and grid[8, 32, 2] == 0
        assert grid[-1, 0, 0] == 71*study.CELL and grid[0, 0, 1] == -32*study.CELL
        # linear field: a symmetric window mean reproduces the cell value, the path mean is the midpoint value
        np.testing.assert_allclose(grid[..., 4], grid[..., 3], atol=1e-9)
        midpoint = -10 + 0.001*(r0 + (np.arange(80)[:, None] - 8)/2) + np.zeros(64)
        np.testing.assert_allclose(grid[..., 6], midpoint, atol=1e-3)


def test_cross_validation_beats_the_position_only_forest_and_is_calibrated():
    pairs = []
    for index in range(5, 11):
        k = smooth_field(None, [3, index, 0])
        x, names = qf.design(k, qf.TARGETS["candidate"], [2, 7])
        rng = np.random.default_rng(index)
        spread = 0.02 + 0.03*(x[:, 1] > 0)  # heteroscedastic across the flow direction
        y = 10.6 + 40*(x[:, 5] - x[:, 5].mean()) + spread*rng.standard_normal(len(x))
        pairs.append(dict(task=index, scenario="long" if index % 2 else "short", draw=index, x=x, names=names,
                          y=y, sha256=str(index)))
    result = qf.cross_validate(pairs, n_estimators=40, stride=4, seed=1, keep_maps=True)

    assert len(result["rows"]) == 6 and set(result["maps"]) == {p["task"] for p in pairs}
    assert all(r["skill_pinball"] > 0.2 for r in result["rows"])
    overall = result["summary"][0]
    assert overall["scenario"] == "all" and overall["qrf_g_pooled"] > overall["position_g_pooled"]
    assert abs(overall["qrf_fraction_pooled"] - 0.9) < 0.1
    with pytest.raises(ValueError, match="multiple of 0.01"):
        qf.cross_validate(pairs, level=.905)
    with pytest.raises(ValueError, match="two held-out groups"):
        qf.cross_validate([dict(p, scenario="long") for p in pairs], holdout="scenario")


def test_dry_run_verifies_pairs_and_writes_nothing(solved_root, capsys):
    before = sorted(p.name for p in solved_root.iterdir())
    assert qf.main(["fit-pairs", "--root", str(solved_root), "--dry-run"]) == 0
    assert "12 of 12 pairs usable, 0 missing" in capsys.readouterr().out
    assert qf.main(["fit-pairs", "--root", str(solved_root), "--dry-run", "--target", "candidate"]) == 0
    assert sorted(p.name for p in solved_root.iterdir()) == before
    for options in (["--dry-run", "--zip"], ["--dry-run", "--maps"], ["--radii", "0"]):
        with pytest.raises(SystemExit):
            qf.main(["fit-pairs", "--root", str(solved_root), *options])


def test_fit_pairs_writes_a_verified_report_from_the_solver_pairs(solved_root, capsys):
    known = set(reports(solved_root))
    assert qf.main(["fit-pairs", "--root", str(solved_root), *FAST, "--maps", "--plot", "--zip"]) == 0
    out = capsys.readouterr().out
    (report,) = set(reports(solved_root)) - known
    assert (report.parent / (report.name + ".zip")).is_file()
    with zipfile.ZipFile(report.parent / (report.name + ".zip")) as archive:
        assert f"{report.name}/summary.csv" in archive.namelist()

    settings = json.loads((report/"study.json").read_text())
    assert settings["complete"] and settings["pairs_used"] == list(range(5, 17))
    assert settings["target_grid_rc"] == [576, 544] and len(settings["limitations"]) >= 5
    with (report/"realizations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["task"]) for r in rows] == list(range(5, 17))
    # held-out fields are predicted far better than from position alone, because the fake plume is local in k
    assert all(float(r["skill_pinball"]) > 0.3 for r in rows)
    assert len(list(report.glob("task-*-qrf.npz"))) == 12 and (report/"calibration.png").is_file()
    assert "Quantile forest study failed" not in out and "QRF report:" in out
    stored = np.load(next(report.glob("task-5-*-qrf.npz")))
    assert stored["mean_C"].shape == (80, 64) and np.all(stored["lower_C"] <= stored["upper_C"])
    # the source tree only gained report directories
    assert json.loads((solved_root/"plan.json").read_text())["tasks"][5]["scenario"] == "short"


def test_scenario_holdout_partial_pairs_and_too_few_pairs(solved_root, monkeypatch, capsys):
    assert qf.main(["fit-pairs", "--root", str(solved_root), *FAST, "--holdout", "scenario", "--no-baseline"]) == 0
    summary = capsys.readouterr().out
    assert "short" in summary and "across" in summary

    original = study.result_path
    monkeypatch.setattr(study, "result_path",
                        lambda d, t, s: None if int(d.name) > 8 else original(d, t, s))
    assert qf.main(["fit-pairs", "--root", str(solved_root), "--dry-run"]) == 0
    assert "4 of 12 pairs usable, 8 missing" in capsys.readouterr().out
    known = set(reports(solved_root))
    assert qf.main(["fit-pairs", "--root", str(solved_root), *FAST]) == 0
    (partial,) = set(reports(solved_root)) - known
    settings = json.loads((partial/"study.json").read_text())
    assert settings["complete"] is False and settings["pairs_used"] == [5, 6, 7, 8]
    monkeypatch.setattr(study, "result_path", lambda d, t, s: None if int(d.name) > 7 else original(d, t, s))
    assert qf.main(["fit-pairs", "--root", str(solved_root), *FAST]) == 1
    assert "At least four verified pairs" in capsys.readouterr().err
