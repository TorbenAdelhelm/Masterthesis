"""Domain-size checks on saved solver snapshots, including resume and matched crops."""
import csv
import json
import sys

import h5py
import numpy as np
import pytest

from examples.pflotran_5080 import domain_study as study


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_stationary_anisotropic_driver_and_marginal():
    k = study.permeability((150, 25), [5080, 0, 2])
    np.testing.assert_array_equal(k, study.permeability((150, 25), [5080, 0, 2]))
    assert study.BOUNDS[0] < k.min() < k.max() < study.BOUNDS[1]
    y = np.log10(k)
    assert abs(y.mean()-study.MU) < 0.1 and 0.4 < y.std() < 0.6
    assert np.corrcoef(y[:-10].ravel(), y[10:].ravel())[0, 1] > .8
    assert np.corrcoef(y[:, :-10].ravel(), y[:, 10:].ravel())[0, 1] < .4
    for shape in study.GRIDS:
        np.testing.assert_array_equal(study.crop(k, shape), study.crop(study.crop(k, study.GRIDS[-1]), shape))


def test_same_physical_cells_and_known_discrepancies():
    ref = np.full((384, 320), 10.6)
    ref[182, 160] += 1.5
    for shape in study.GRIDS:
        t = study.crop(ref, shape).copy()
        regions = study.regions(t)
        assert regions["roi"].shape == (80, 64)
        assert regions["axis"].shape == (72,)
        assert regions["axis"][0] == 12.1
        assert regions["roi"][8, 32] == 12.1
        assert study.compare(t, ref)["roi_max_C"] == 0
        t[shape[0]//2-10, shape[1]//2] -= .75
        result = study.compare(t, ref)
        assert result["axis_rmse_C"] == pytest.approx(.75/np.sqrt(72))
        assert result["roi_rmse_C"] == pytest.approx(.75/np.sqrt(80*64))
        assert result["disagreement_05_m2"] == 0
        assert result["disagreement_10_m2"] == 25
        assert result["ref_area_10_m2"] == 25 and result["area_10_m2"] == 0
    with pytest.raises(ValueError):
        study.regions(np.zeros((96, 80)))


@pytest.fixture
def solver(monkeypatch):
    launched = []

    def launch(cmd, cwd, **kwargs):
        launched.append(cwd)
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
    # Mesh formatting is covered by the separate runner tests.
    monkeypatch.setattr(study.runner, "write_mesh", lambda *args: None)
    return launched


def test_reuse_resume_partial_and_complete_reports(tmp_path, solver):
    root = tmp_path / "study"
    old = []
    for shape in study.GRIDS[2:]:
        path = tmp_path / study.label(shape)
        assert study.runner.main(["--case", "study", "--grid", *map(str, shape), "--out", str(path)]) == 0
        old.append(str(path))
    common = ["--root", str(root)]
    assert study.main(["plan", *common, "--draws", "1", "--reuse", *old]) == 0
    assert study.main(["plan", *common, "--draws", "1"]) == 1
    tasks = study.read_json(root / "plan.json")["tasks"]
    assert [t.get("lengths_rc_m") for t in tasks] == [None, [25, 25], [150, 150], [150, 25], [25, 150]]
    assert len({t["sha256"] for t in tasks}) == 5
    assert len(solver) == 3
    assert study.main(["run", *common, "--task", "0"]) == 0
    assert len(solver) == 5
    assert study.main(["report", *common, "--maps"]) == 0
    partial, = root.glob("report-*")
    assert len(read_rows(partial/"comparisons.csv")) == 4
    with np.load(partial/"task-0-128x96.npz") as a:
        assert not a["difference_C"].any()
    assert read_rows(partial/"summary.csv")[-1]["decision"] == "incomplete"
    assert study.main(["run", *common, "--task", "0", "1", "2", "3", "4"]) == 0
    assert len(solver) == 25
    assert study.main(["report", *common]) == 0
    complete, = set(root.glob("report-*")) - {partial}
    assert len(read_rows(complete/"comparisons.csv")) == 20
    assert len(read_rows(complete/"profiles.csv")) == 25*72
    assert all(r["decision"] == "pass" for r in read_rows(complete/"summary.csv"))
    assert study.main(["run", *common, "--task", "-1"]) == 1
    k = np.load(root / tasks[1]["field"])
    np.save(root / tasks[1]["field"], np.flipud(k))
    assert study.main(["run", *common, "--task", "1"]) == 1
    assert len(solver) == 25


def test_reject_wrong_metadata_inputs_and_deck(tmp_path, solver):
    folder = tmp_path / "previous"
    assert study.runner.main(["--case", "study", "--out", str(folder)]) == 0
    parent = np.full(study.PARENT, 2.4e-10)
    shape = (192, 160)
    with pytest.raises(ValueError, match="shape_rc"):
        study.checked(folder, (128, 96), parent)
    with pytest.raises(ValueError, match="parent crop"):
        study.checked(folder, shape, parent*2)
    (folder/"pflotran.in").write_text("different boundary conditions")
    assert study.main(["plan", "--root", str(tmp_path/"plan"), "--reuse", str(folder)]) == 1
    assert not (tmp_path/"plan"/"plan.json").exists()


def test_no_pass_on_incomplete_or_failed_samples():
    tasks = [dict(scenario="short"), dict(scenario="long")]
    rows = [dict(scenario="short", grid="128x96", roi_rmse_C=.001, roi_max_C=.002),
            dict(scenario="long", grid="128x96", roi_rmse_C=.002, roi_max_C=.25)]
    summary = study.summarize(rows, tasks, .05, .2)
    assert summary[-4]["decision"] == "fail"
    assert summary[-4]["passed"] == 1
    assert summary[-3]["decision"] == "incomplete"


def test_failed_attempt_is_preserved_and_task_can_resume(tmp_path, solver, monkeypatch):
    root = tmp_path / "study"
    monkeypatch.setattr(study, "GRIDS", ((128, 96), (160, 128)))
    assert study.main(["plan", "--root", str(root), "--draws", "1"]) == 0
    args = ["run", "--root", str(root), "--task", "0"]
    assert study.main([*args, "--exe", str(tmp_path / "absent")]) == 1
    failed = root / "tasks/0/160x128-000/run.json"
    assert json.loads(failed.read_text())["status"] == "failed"
    original = failed.read_bytes()
    assert study.main(args) == 0
    assert failed.read_bytes() == original
    assert [p.name for p in solver] == ["160x128-001", "128x96-000"]
    assert study.main(args) == 0
    assert len(solver) == 2


def test_reference_ladder_uses_old_fields_and_only_four_new_solves(tmp_path, solver):
    root = tmp_path / "study"
    common = ["--root", str(root)]
    assert study.main(["plan", *common, "--draws", "2"]) == 0
    original = (root/"plan.json").read_bytes()
    args = ["validate-reference", *common]
    assert study.main(["run", *common, "--task", "2"]) == 0
    assert study.main(args) == 1  # Preflight the second scenario before spending anything.
    assert len(solver) == 5
    assert study.main([*args, "--report-only"]) == 0
    partial, = root.glob("reference-report-*")
    assert len(read_rows(partial/"comparisons.csv")) == 4
    assert {r["temperature_screen"] for r in read_rows(partial/"summary.csv")} == {"incomplete"}
    assert study.main(["run", *common, "--task", "4"]) == 0
    assert study.main([*args, "--maps"]) == 0
    assert [(p.parent.name, p.name) for p in solver[10:]] == [
        (i, grid+"-000") for i in ("2", "4") for grid in ("576x544", "448x416")]
    report, = set(root.glob("reference-report-*")) - {partial}
    assert (root/"plan.json").read_bytes() == original
    assert len(read_rows(report/"runs.csv")) == 14
    rows = read_rows(report/"comparisons.csv")
    assert len(rows) == 18  # Per task: four pilot contrasts and five new contrasts.
    assert sum(r["reference"] == "576x544" for r in rows) == 6
    assert all(r["velocity_unit"] == "m_per_y" and float(r["speed_rmse"]) == 0 for r in rows)
    assert all(r["temperature_screen"] == "pass" for r in read_rows(report/"summary.csv"))
    with np.load(report/"task-2-576x544.npz") as a:
        assert a["speed"].shape == (80, 64)
        assert np.all(a["speed"] == 5)
        assert np.all(a["dp_dx_Pa_m"] == 2) and np.all(a["dp_dy_Pa_m"] == -3)
    with np.load(report/"task-4-384x320-vs-576x544.npz") as a:
        assert not a["angle_deg"].any() and not a["permeability_m2"].any()
    assert study.main(args) == 0
    assert len(solver) == 14
    previous = set(root.glob("reference-report-*"))
    with h5py.File(root/"tasks/2/448x416-000/pflotran.h5", "r+") as h:
        group = next(iter(h.values()))
        group["Temperature [C]"][...] += .3
        del group["Liquid X-Velocity [m_per_y]"], group["Liquid Y-Velocity [m_per_y]"]
    assert study.main([*args, "--report-only", "--task", "2"]) == 0
    changed, = set(root.glob("reference-report-*")) - previous
    row, = read_rows(changed/"summary.csv")
    assert row["temperature_screen"] == "fail" and row["passed"] == "1"
    assert row["old_vs_576_pass"] == "True" and row["larger_pair_pass"] == "False"
    assert row["velocities_complete"] == "False"
    assert all(r["speed_rmse"] == "" for r in read_rows(changed/"comparisons.csv")
               if "448x416" in (r["grid"], r["reference"]))
    assert len(solver) == 14
    # The original report must continue to use only the five pilot grids.
    assert study.main(["report", *common]) == 0
    old, = root.glob("report-*")
    assert len(read_rows(old/"comparisons.csv")) == 8
    assert {r["reference"] for r in read_rows(old/"comparisons.csv")} == {"384x320"}


def test_flow_metrics_wrap_angles_and_exclude_stagnation():
    def fields(degrees):
        angles = np.radians(degrees)
        a = np.zeros_like(angles)
        return dict(vx=np.cos(angles), vy=np.sin(angles), speed=np.ones_like(angles),
                    dp_dx_Pa_m=a, dp_dy_Pa_m=a, pressure_Pa=a, temperature_C=a, permeability_m2=a)

    a, b = fields([179, 0, 0, 0]), fields([-179, 90, 180, 90])
    a["vx"][-1] = a["speed"][-1] = 0
    a["dp_dx_Pa_m"] = a["dp_dx_Pa_m"] + 3
    a["dp_dy_Pa_m"] = a["dp_dy_Pa_m"] + 4
    result, delta = study.flow.compare(a, b)
    np.testing.assert_allclose(delta["angle_deg"], [2, 90, 180, np.nan])
    assert result["direction_cells"] == 3
    assert result["direction_mae_deg"] == pytest.approx(272/3)
    assert result["gradient_vector_rmse_Pa_m"] == 5
    assert result["speed_rmse"] == .5
    assert result["velocity_vector_rmse"] > 1
    with pytest.raises(ValueError, match="component"):
        study.flow.velocity_names(["Liquid X-Velocity [m_per_y]"])
    with pytest.raises(ValueError, match="units"):
        study.flow.velocity_names(["Liquid X-Velocity [m_per_y]", "Liquid Y-Velocity [m_per_s]"])
