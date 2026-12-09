"""Generate and run one small 5080-style PFLOTRAN heat-injection case."""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
from string import Template
import subprocess
import sys
import tempfile
import time

try:
    import h5py
    import numpy as np
except ImportError as exc:
    raise SystemExit(f"{exc}. Install the runner dependencies with python -m pip install numpy h5py")

HERE = Path(__file__).resolve().parent
CELL_M = 5
MATERIAL = """MATERIAL_PROPERTY {name}
  ID {number}
  POROSITY 0.25d0
  ROCK_DENSITY 2.8d3
  SPECIFIC_HEAT 2.0d3
  THERMAL_CONDUCTIVITY_DRY 0.65
  THERMAL_CONDUCTIVITY_WET 1.0
  LONGITUDINAL_DISPERSIVITY 1.0
  TRANSVERSE_DISPERSIVITY_H 0.1
  PERMEABILITY
    DATASET perm
  /
  CHARACTERISTIC_CURVES cc1
END"""


def pump_cells(shape, layout, spacing_m):
    rows, cols = shape
    if not all(8 <= n <= 2560 and n % 2 == 0 for n in shape):
        raise ValueError("Use even grid sizes from 8 to 2560 to preserve the same grid origin")
    if spacing_m <= 0 or spacing_m % CELL_M:
        raise ValueError("Spacing must be a positive multiple of 5 m")
    d = spacing_m // CELL_M
    r, c = rows // 2, cols // 2
    along = [(r-d//2, c), (r-d//2+d, c)]
    across = [(r, c-d//2), (r, c-d//2+d)]
    triangle = [(along[0][0], j) for _, j in across] + [along[1]]
    cells = {"along": along, "across": across, "triangle": triangle}[layout]
    if any(not (0 < i < rows-1 and 0 < j < cols-1) for i, j in cells):
        raise ValueError("Pumps must be inside the grid with at least one surrounding cell")
    return cells


def write_mesh(folder, shape):
    """Single 5 m layer. Cell IDs increase along X first, starting at one."""
    rows, cols = shape
    # Keep global coordinates and the original pressure datum on all nested domains.
    x0 = (2560-cols)//2 * CELL_M
    y0 = (2560-rows)//2 * CELL_M
    with (folder / "mesh.uge").open("w", encoding="ascii", newline="\n") as f:
        f.write(f"CELLS {rows*cols}\n")
        for r in range(rows):
            for c in range(cols):
                f.write(f"{1+r*cols+c} {x0+5*c+2.5} {y0+5*r+2.5} 2.5 125.0\n")
        f.write(f"CONNECTIONS {rows*(cols-1)+(rows-1)*cols}\n")
        for r in range(rows):
            for c in range(cols):
                i, x, y = 1+r*cols+c, x0+5*c, y0+5*r
                if c+1 < cols:
                    f.write(f"{i} {i+1} {x+5} {y+2.5} 2.5 25.0\n")
                if r+1 < rows:
                    f.write(f"{i} {i+cols} {x+2.5} {y+5} 2.5 25.0\n")
    for name, row, y in (("south", 0, y0), ("north", rows-1, y0+5*rows)):
        with (folder / f"{name}.ex").open("w", encoding="ascii", newline="\n") as f:
            f.write(f"CONNECTIONS {cols}\n")
            for c in range(cols):
                f.write(f"{1+row*cols+c} {x0+5*c+2.5} {y} 2.5 25.0\n")


def permeability(path, shape):
    if path is None:
        return np.full(shape, 2.4e-10)
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.ndarray) or data.ndim != 2 or data.dtype.kind not in "fiu":
        raise ValueError("Expected a numeric 2-D .npy permeability map in square metres")
    margins = np.subtract(data.shape, shape)
    if np.any(margins < 0) or np.any(margins % 2):
        raise ValueError("Map must cover the grid with equal integer margins on opposite sides")
    r, c = margins // 2
    k = np.ascontiguousarray(data[r:r+shape[0], c:c+shape[1]], dtype=np.float64)
    if not np.isfinite(k).all() or k.min() <= 0:
        raise ValueError("Permeability must be finite and positive in m^2")
    return k


def write_case(folder, k, cells, years):
    write_mesh(folder, k.shape)
    with h5py.File(folder / "permeability.h5", "w") as f:
        f["Cell Ids"] = np.arange(1, k.size+1, dtype=np.int32)
        f["Permeability"] = k.ravel()
    for i, (row, col) in enumerate(cells):
        name = f"heatpump_inject{i}"
        (folder / f"{name}.vs").write_text(f"{1+row*k.shape[1]+col}\n", encoding="ascii", newline="\n")
    (folder / "pflotran.in").write_text(render_deck(len(cells), years), encoding="ascii", newline="\n")


def render_deck(pumps, years):
    regions, sources, strata = [], [], []
    for i in range(pumps):
        name = f"heatpump_inject{i}"
        regions.append(f"REGION {name}\n  FILE {name}.vs\nEND")
        sources.append(f"SOURCE_SINK {name}\n  FLOW_CONDITION injection\n  REGION {name}\nEND")
        strata.append(f"STRATA\n  REGION {name}\n  MATERIAL gravel_inj\nEND")
    template = Template((HERE / "case.in.template").read_text(encoding="ascii"))
    return template.substitute(
        years=years, snapshots="0.1" if years == 1 else "0.1 1. 5.",
        materials="\n".join(MATERIAL.format(name=n, number=i)
                            for i, n in enumerate(("gravel", "gravel_inj"), 1)),
        pump_regions="\n".join(regions), sources="\n".join(sources), pump_strata="\n".join(strata))


def executable(name):
    result = shutil.which(os.path.expanduser(name))
    if not result:
        raise FileNotFoundError(f"Cannot find executable {name!r}. Check PATH, modules and --exe.")
    # Keep the name of the executable, including launcher-specific symlinks.
    return os.path.abspath(result)


def ipvs_environment():
    """Reproduce the IPVS shell defaults for the solver process only."""
    root = Path("/scratch") / getpass.getuser() / "software"
    env = os.environ.copy()
    directory = root / "pflotran/src/pflotran"
    if str(directory) not in os.get_exec_path(env):
        env["PATH"] = os.pathsep.join([*os.get_exec_path(env), str(directory)])
    env.setdefault("PFLOTRAN_EXE", str(directory / "pflotran"))
    env.setdefault("PETSC_DIR", str(root / "petsc"))
    env.setdefault("PETSC_ARCH", "ubuntu-opt-gfortran13")
    return env


def command(args):
    solver = args.exe or os.getenv("PFLOTRAN_EXE")
    if not solver:
        solver = "pflotran"
        if not shutil.which(solver) and os.getenv("PFLOTRAN_DIR"):
            solver = str(Path(os.environ["PFLOTRAN_DIR"]) / "src/pflotran/pflotran")
    prefix = []
    if args.launcher != "direct":
        prefix = [executable(args.launcher), "-n", str(args.ranks), *args.launcher_arg]
    # PFLOTRAN reads pflotran.in from the process working directory by default.
    return [*prefix, executable(solver), *args.solver_arg]


def checked_snapshot(folder, years, k, cells):
    path = folder / "pflotran.h5"
    if not path.is_file():
        raise ValueError("PFLOTRAN produced no pflotran.h5")
    with h5py.File(path, "r") as f:
        matches = []
        for name in f:
            parts = name.split()
            if len(parts) >= 3 and parts[-3] == "Time" and parts[-1] in ("y", "yr", "years"):
                if abs(float(parts[-2])-years) < 1.e-6:
                    matches.append(name)
        if len(matches) != 1:
            raise ValueError(f"Expected one snapshot at {years} years. Available groups: {list(f)[:12]}")
        group = f[matches[0]]

        def field(name):
            if name not in group:
                raise ValueError(f"Missing {name} in final snapshot. Found {list(group)}")
            a = group[name][:]
            if a.size != k.size or not np.isfinite(a).all():
                raise ValueError(f"Invalid size or non-finite values in {name}")
            return a.reshape(k.shape)

        temperature = field("Temperature [C]")
        field("Liquid Pressure [Pa]")
        # The deck supplies one isotropic field. Builds can report it as a
        # scalar or as a directional component. Check both if both are present.
        names = [name for name in ("Permeability [m^2]", "Permeability X [m^2]") if name in group]
        if not names:
            raise ValueError(f"Missing scalar or X permeability in final snapshot. Found {list(group)}")
        for name in names:
            if not np.allclose(field(name), k, rtol=2e-6, atol=0):
                raise ValueError(f"Permeability differs from the submitted field ({name})")
        actual = field("Material ID")
        expected = np.ones(k.shape, dtype=np.int32)
        for cell in cells:
            expected[tuple(cell)] = 2
        if not np.array_equal(actual, expected):
            raise ValueError("Pump locations differ from the submitted layout")
        if temperature.max() <= 10.6 + 1.e-6:
            raise ValueError("No temperature increase after injection")
        return {"snapshot": matches[0], "permeability_datasets": names,
                "temperature_min_C": float(temperature.min()),
                "temperature_max_C": float(temperature.max())}, temperature


def verify(folder, years, k, cells):
    return checked_snapshot(folder, years, k, cells)[0]


def finish_verification(folder, metadata, k):
    years = metadata["final_years"]
    cells = metadata["pump_cells_rc"]
    metrics = verify(folder, years, k, cells)
    if "error" in metadata:
        metadata["previous_verification_error"] = metadata.pop("error")
    metadata.update(status="verified", **metrics)
    path = folder / "run.json"
    with tempfile.NamedTemporaryFile("w", dir=folder, delete=False, encoding="utf-8") as tmp:
        tmp.write(json.dumps(metadata, indent=2)+"\n")
    Path(tmp.name).replace(path)
    print(f"Verified {years:g} y, {k.shape[0]} x {k.shape[1]}, {len(cells)} pumps. "
          f"Peak {metrics['temperature_max_C']:.4f} C. Output: {folder / 'pflotran.h5'}")


def saved_permeability(folder, metadata):
    shape = tuple(metadata["shape_rc"])
    with h5py.File(folder / "permeability.h5", "r") as f:
        k = f["Permeability"][:].reshape(shape)
        if not np.array_equal(f["Cell Ids"][:], np.arange(1, k.size+1)):
            raise ValueError("Unexpected cell ordering in permeability.h5")
    if hashlib.sha256(k.tobytes()).hexdigest() != metadata["permeability_sha256"]:
        raise ValueError("Saved permeability does not match the recorded input hash")
    return k


def recheck(folder):
    """Validate a completed launch using its saved inputs, without running PFLOTRAN."""
    metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if metadata.get("returncode") != 0 or metadata.get("status") not in ("failed", "verified"):
        raise ValueError("Rechecking requires a completed solver run with exit code zero")
    finish_verification(folder, metadata, saved_permeability(folder, metadata))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["smoke", "study"], default="smoke",
                        help="Default 32x24 for 1 year. Study uses 192x160 for 27.5 years.")
    parser.add_argument("--grid", nargs=2, type=int, metavar=("ROWS", "COLS"))
    parser.add_argument("--layout", choices=["along", "across", "triangle"], default="along")
    parser.add_argument("--spacing-m", type=int, help="Defaults to 50 m for smoke and 100 m for study")
    parser.add_argument("--permeability", type=Path, help="2-D .npy in m^2, centered on the simulation")
    parser.add_argument("--out", type=Path, help="New directory, created once. Default is unique per run.")
    parser.add_argument("--prepare-only", action="store_true", help="Write all inputs and skip execution")
    parser.add_argument("--verify-only", type=Path, metavar="RUN_DIR",
                        help="Recheck an existing solver run without launching PFLOTRAN")
    parser.add_argument("--exe", help="PFLOTRAN executable, overrides PFLOTRAN_EXE and PATH")
    parser.add_argument("--ipvs", action="store_true",
                        help="Use the IPVS PFLOTRAN and PETSc defaults under /scratch/<user>/software")
    parser.add_argument("--launcher", choices=["direct", "srun", "mpiexec", "mpirun"], default="direct")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--launcher-arg", action="append", default=[], help="Repeat e.g. --launcher-arg=--mpi=pmix")
    parser.add_argument("--solver-arg", action="append", default=[], help="Repeat for each extra PFLOTRAN argument")
    args = parser.parse_args(argv)
    if args.verify_only is not None:
        if args.out or args.prepare_only:
            parser.error("--verify-only cannot be combined with --out or --prepare-only")
        try:
            recheck(args.verify_only.resolve())
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            print(f"Output verification failed: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.ranks < 1 or (args.launcher == "direct" and (args.ranks != 1 or args.launcher_arg)):
        parser.error("Use positive ranks and select an MPI or srun launcher for multiple ranks or launcher flags")
    smoke = args.case == "smoke"
    shape = tuple(args.grid or ((32, 24) if smoke else (192, 160)))
    spacing = args.spacing_m if args.spacing_m is not None else (50 if smoke else 100)
    years = 1.0 if smoke else 27.5
    try:
        cells = pump_cells(shape, args.layout, spacing)
        k = permeability(args.permeability, shape)
        if args.out:
            folder = args.out.resolve()
            folder.mkdir(parents=True, exist_ok=False)
        else:
            parent = HERE.parents[1] / "run_output/pflotran_5080"
            parent.mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(dir=parent, prefix=f"{args.case}-{args.layout}-"))
    except (OSError, ValueError, EOFError) as exc:
        parser.error(str(exc))
    print("Working directory:", folder, flush=True)
    metadata = dict(case=args.case, shape_rc=shape, cell_m=CELL_M, layout=args.layout,
                    pump_cells_rc=cells, spacing_m=spacing, final_years=years,
                    permeability_source=str(args.permeability.resolve()) if args.permeability else "constant 2.4e-10 m^2",
                    permeability_sha256=hashlib.sha256(k.tobytes()).hexdigest())

    def record(status, **extra):
        metadata.update(status=status, **extra)
        (folder / "run.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")

    try:
        write_case(folder, k, cells, years)
        record("prepared")
        if args.prepare_only:
            print("Inputs ready. Solver skipped by --prepare-only.")
            return 0
        env = None
        if args.ipvs:
            env = ipvs_environment()
            args.exe = args.exe or env["PFLOTRAN_EXE"]
            metadata["ipvs"] = dict(executable=args.exe, PETSC_DIR=env["PETSC_DIR"],
                                    PETSC_ARCH=env["PETSC_ARCH"])
        cmd = command(args)
        print("Launching:", shlex.join(cmd), flush=True)
        print("Combined log:", folder / "solver.log", flush=True)
        record("running", command=cmd)
        start = time.monotonic()
        with (folder / "solver.log").open("wb") as stream:
            result = subprocess.run(cmd, cwd=folder, stdout=stream, stderr=subprocess.STDOUT,
                                    check=False, env=env)
        metadata.update(returncode=result.returncode, elapsed_s=time.monotonic()-start)
        if result.returncode:
            record("failed", error=f"Solver exited with {result.returncode}")
            print(f"Solver exited with {result.returncode}. See {folder / 'solver.log'}", file=sys.stderr)
            return result.returncode if result.returncode > 0 else 128-result.returncode
        finish_verification(folder, metadata, k)
        return 0
    except (OSError, ValueError, KeyError) as exc:
        record("failed", error=str(exc))
        print(f"PFLOTRAN run failed: {exc}\nDetails: {folder / 'run.json'}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        record("interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
