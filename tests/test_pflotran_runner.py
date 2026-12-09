"""Solver-free checks plus an opt-in real PFLOTRAN smoke test."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "examples/pflotran_5080/run.py"
spec = importlib.util.spec_from_file_location("pflotran_runner", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.fixture
def stand_in(tmp_path):
    # Exercise a separate process and the actual working directory and HDF5 reader.
    path = tmp_path / "test solver.py"
    path.write_text("""
import sys
from pathlib import Path
import numpy as np
import h5py

assert Path('pflotran.in').is_file()
print('solver called')
mode = sys.argv[1]
if mode == 'nonzero':
    sys.exit(13)
if mode == 'no_output':
    sys.exit(0)
with h5py.File('permeability.h5') as f:
    k = f['Permeability'][:]
material = np.ones(k.size, dtype=int)
for file in Path('.').glob('*.vs'):
    material[int(file.read_text())-1] = 2
with h5py.File('pflotran.h5', 'w') as f:
    g = f.create_group('   1 Time  1.00000E-01 y' if mode=='early' else '   2 Time  1.00000E+00 y')
    g['Temperature [C]'] = np.full(k.size, np.nan if mode=='nan' else 11.)
    g['Liquid Pressure [Pa]'] = np.full(k.size, 800000.)
    g['Material ID'] = material if mode!='wrong_pumps' else np.ones_like(material)
    if mode not in ('scalar', 'wrong_scalar', 'missing_k'):
        g['Permeability X [m^2]'] = k if mode!='wrong_k' else 2*k
    if mode in ('scalar', 'wrong_scalar', 'conflicting'):
        g['Permeability [m^2]'] = k if mode=='scalar' else 2*k
""", encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("mode,code", [
    ("ok", 0), ("nonzero", 13), ("no_output", 1), ("early", 1),
    ("nan", 1), ("wrong_pumps", 1), ("wrong_k", 1), ("scalar", 0),
    ("wrong_scalar", 1), ("missing_k", 1), ("conflicting", 1)])
def test_launch_and_verify(tmp_path, stand_in, mode, code, monkeypatch):
    folder = tmp_path / "simulation with spaces"
    monkeypatch.setenv("PFLOTRAN_EXE", sys.executable)
    status = runner.main(["--out", str(folder), "--solver-arg", stand_in, "--solver-arg", mode])
    assert status == code
    run = json.loads((folder / "run.json").read_text())
    assert run["status"] == ("verified" if code == 0 else "failed")
    assert run["returncode"] == (13 if mode == "nonzero" else 0)
    assert "solver called" in (folder / "solver.log").read_text()
    assert run["pump_cells_rc"] == [[11, 12], [21, 12]]
    with pytest.raises(SystemExit):
        runner.main(["--out", str(folder), "--prepare-only"])
    assert json.loads((folder / "run.json").read_text()) == run


def test_recheck_existing_scalar_output_without_launch(tmp_path, stand_in, monkeypatch):
    folder = tmp_path / "previous case"
    source = tmp_path / "map.npy"
    np.save(source, np.linspace(1e-10, 3e-10, 20*24).reshape(20, 24))
    assert runner.main(["--out", str(folder), "--grid", "20", "24", "--layout", "triangle",
                        "--permeability", str(source), "--exe", sys.executable,
                        "--solver-arg", stand_in, "--solver-arg", "scalar"]) == 0
    source.unlink()  # The original map need not be available on the rechecking machine.
    path = folder / "run.json"
    run = json.loads(path.read_text())
    old_error = "Missing Permeability X [m^2] in final snapshot"
    run.update(status="failed", error=old_error)
    path.write_text(json.dumps(run))
    saved = {p: p.read_bytes() for p in folder.iterdir() if p != path}
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: pytest.fail("launched solver"))
    assert runner.main(["--verify-only", str(folder)]) == 0
    checked = json.loads(path.read_text())
    assert checked["status"] == "verified" and "error" not in checked
    assert checked["previous_verification_error"] == old_error
    assert checked["permeability_datasets"] == ["Permeability [m^2]"]
    assert checked["command"] == run["command"] and checked["elapsed_s"] == run["elapsed_s"]
    assert all(p.read_bytes() == data for p, data in saved.items())


@pytest.mark.parametrize("problem", ["nonzero", "wrong_scalar", "tampered_input", "wrong_pumps"])
def test_recheck_rejects_bad_runs_and_preserves_record(tmp_path, stand_in, problem):
    folder = tmp_path / "case"
    mode = "scalar" if problem == "tampered_input" else problem
    runner.main(["--out", str(folder), "--exe", sys.executable,
                 "--solver-arg", stand_in, "--solver-arg", mode])
    if problem == "tampered_input":
        with h5py.File(folder / "permeability.h5", "r+") as f:
            f["Permeability"][0] *= 2
    path = folder / "run.json"
    before = path.read_bytes()
    assert runner.main(["--verify-only", str(folder)]) == 1
    assert path.read_bytes() == before


def test_mesh_and_nested_input(tmp_path):
    path = tmp_path / "k.npy"
    k = np.arange(1, 21*24+1, dtype=float).reshape(21, 24)*1.e-12
    np.save(path, k[:20])
    folder = tmp_path / "case"
    assert runner.main(["--case", "study", "--grid", "16", "18", "--layout", "triangle",
                        "--spacing-m", "20", "--out", str(folder), "--permeability", str(path),
                        "--prepare-only"]) == 0
    run = json.loads((folder / "run.json").read_text())
    assert run["status"] == "prepared"
    assert run["pump_cells_rc"] == [[6, 7], [6, 11], [10, 9]]
    with h5py.File(folder / "permeability.h5") as h:
        np.testing.assert_array_equal(h["Cell Ids"][:], np.arange(1, 289))
        np.testing.assert_array_equal(h["Permeability"][:], k[2:18, 3:21].ravel())
    mesh = (folder / "mesh.uge").read_text().splitlines()
    assert mesh[0] == "CELLS 288"
    assert mesh[289] == "CONNECTIONS 542"
    assert len(mesh) == 290+542
    assert mesh[1] == "1 6357.5 6362.5 2.5 125.0"
    assert mesh[290:292] == ["1 2 6360 6362.5 2.5 25.0", "1 19 6357.5 6365 2.5 25.0"]
    assert (folder / "north.ex").read_text().splitlines()[1] == "271 6357.5 6440 2.5 25.0"
    assert int((folder / "heatpump_inject2.vs").read_text()) == 190
    deck = (folder / "pflotran.in").read_text()
    assert "FINAL_TIME 27.5 y" in deck and deck.count("SOURCE_SINK ") == 3 and "$" not in deck


def test_ipvs_batch_environment(tmp_path, monkeypatch):
    for key in ("PFLOTRAN_EXE", "PETSC_DIR", "PETSC_ARCH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(runner.getpass, "getuser", lambda: "testuser")
    monkeypatch.setattr(runner, "executable", lambda name: name)
    root = Path("/scratch/testuser/software")
    solver = root / "pflotran/src/pflotran/pflotran"
    original_path = os.environ["PATH"]

    def launch(cmd, **kwargs):
        assert cmd == ["srun", "-n", "2", str(solver)]
        env = kwargs["env"]
        assert env["PETSC_DIR"] == str(root / "petsc")
        assert env["PETSC_ARCH"] == "ubuntu-opt-gfortran13"
        assert str(solver.parent) in os.get_exec_path(env)
        return runner.subprocess.CompletedProcess(cmd, 3)

    monkeypatch.setattr(runner.subprocess, "run", launch)
    folder = tmp_path / "batch"
    assert runner.main(["--ipvs", "--launcher", "srun", "--ranks", "2", "--out", str(folder)]) == 3
    assert os.environ["PATH"] == original_path and "PETSC_DIR" not in os.environ
    assert json.loads((folder / "run.json").read_text())["ipvs"]["executable"] == str(solver)


def test_ipvs_respects_existing_environment(tmp_path, monkeypatch, stand_in):
    monkeypatch.setenv("PETSC_ARCH", "custom")
    monkeypatch.setenv("PETSC_DIR", "/opt/petsc")
    monkeypatch.setenv("PFLOTRAN_EXE", "ignored")
    folder = tmp_path / "overrides"
    assert runner.main(["--ipvs", "--exe", sys.executable, "--out", str(folder),
                        "--solver-arg", stand_in, "--solver-arg", "ok"]) == 0
    metadata = json.loads((folder / "run.json").read_text())["ipvs"]
    assert metadata == dict(executable=sys.executable, PETSC_DIR="/opt/petsc", PETSC_ARCH="custom")


def test_missing_solver(tmp_path):
    folder = tmp_path / "run"
    assert runner.main(["--exe", str(tmp_path / "missing"), "--out", str(folder)]) == 1
    run = json.loads((folder / "run.json").read_text())
    assert run["status"] == "failed" and "Cannot find executable" in run["error"]


@pytest.mark.parametrize("launcher", ["mpiexec", "mpirun", "srun"])
def test_mpi_arguments(tmp_path, monkeypatch, launcher):
    monkeypatch.setattr(runner, "executable", lambda name: "/bin/" + name)
    seen = []

    def launch(cmd, **kwargs):
        seen.append((cmd, kwargs["cwd"]))
        return runner.subprocess.CompletedProcess(cmd, 3)

    monkeypatch.setattr(runner.subprocess, "run", launch)
    folder = tmp_path / "mpi"
    assert runner.main(["--launcher", launcher, "--ranks", "4", "--exe", "pf",
                        "--launcher-arg=--opt", "--out", str(folder)]) == 3
    assert seen == [([f"/bin/{launcher}", "-n", "4", "--opt", "/bin/pf"], folder.resolve())]


@pytest.mark.skipif(not os.getenv("PFLOTRAN_TEST_EXE"), reason="requires an installed PFLOTRAN")
def test_real_solver(tmp_path):
    assert runner.main(["--exe", os.environ["PFLOTRAN_TEST_EXE"], "--out", str(tmp_path/"smoke")]) == 0
