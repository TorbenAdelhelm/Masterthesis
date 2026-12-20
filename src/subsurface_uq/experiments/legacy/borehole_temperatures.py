"""Run the frozen surrogate on measured-well study draws under a common operating scenario."""
from __future__ import annotations

import argparse
from itertools import chain
import json
from pathlib import Path
import tempfile

import numpy as np
from filelock import FileLock

from ..localized_scan import atomic_json
from ...io import sha256_file
from ...surrogates.frozen_temperature import load_frozen_temperature_model


def temperature_run(site, dest, root, workers, arm):
    record = json.loads((site / "result.json").read_text())
    if record.get("interpolated_map_used") is not False:
        raise ValueError(f"Expected borehole-only inputs at {site}")
    shape = tuple(record["native_shape"])
    if record["cell_m"] != 5. or shape != (2560, 2560):
        raise ValueError("This controlled operating scenario uses the native 2560-square, 5 m grid")
    if arm == "exact" and (record["settings"]["kernel"] != "gaussian" or not record["settings"]["require_spatial"]):
        raise ValueError("Expected the spatial Gaussian workbook study")
    if arm == "residual" and record.get("arm") != arm:
        raise ValueError("Expected inputs from the fitted residual model")
    names = ("conditional_median_permeability_m2.npy", "conditional_draws_m2.npy")
    for name in names:
        if sha256_file(site / name) != record["outputs_sha256"][name]:
            raise ValueError(f"Permeability fingerprint changed for {site / name}")
    conditions = dict(source="Controlled hypothetical operating scenario shared across borehole sites",
                      pressure_at_00_pa=740000., gradient_rc_pa_per_m=[1., 0.], pump_cells_rc=[[1280, 1280]])
    config = root / "configs/frozen_temperature.by_reference.auto.example.yaml"
    model = load_frozen_temperature_model(config, asset_root=root, torch_threads=workers, reference_id=site.name,
                                          scenario_shape=shape, operating_conditions=conditions)
    settings = dict(site=site.name, arm=arm, source_result_sha256=sha256_file(site / "result.json"),
                    model=model.metadata, seeds=record["seeds"], code_sha256=sha256_file(Path(__file__)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest) + ".lock"):
        if dest.exists():
            saved = json.loads((dest / "temperature.json").read_text())
            if saved["settings"] != settings or any(sha256_file(dest / f) != h for f,h in saved["outputs_sha256"].items()):
                raise ValueError(f"Different or damaged temperature run at {dest}")
            return
        median, draws = (np.load(site / name, mmap_mode="r") for name in names)
        if draws.shape != (len(record["seeds"]), *shape) or median.shape != shape:
            raise ValueError("Inconsistent source field dimensions")
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            diagnostics = []
            for j, field in enumerate(chain((median,), draws)):
                print(f"{site.name} {arm} temperature {j}/{len(draws)}", flush=True)
                t = np.asarray(model.predict_temperature(field), dtype=np.float32)
                if t.ndim != 2 or not np.isfinite(t).all():
                    raise ArithmeticError("Nonfinite or invalid temperature output")
                if j == 0:
                    np.save(stage / "baseline_C.npy", t)
                    temperatures = np.lib.format.open_memmap(stage / "draws_C.npy", mode="w+", dtype="float32",
                                                              shape=(len(draws), *t.shape))
                else:
                    if t.shape != temperatures.shape[1:]:
                        raise ValueError("Output shape changed")
                    temperatures[j-1] = t
                diagnostics.append(model.normalization_diagnostics(field))
            temperatures.flush()
            del temperatures
            atomic_json(stage / "temperature.json", dict(settings=settings, input_normalization=diagnostics,
                        outputs_sha256={f.name: sha256_file(f) for f in stage.glob("*.npy")}))
            stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("exact", "residual"), required=True)
    parser.add_argument("--sites", nargs="+", default=[f"SITE_{i}" for i in range(1,6)])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for name in args.sites:
        temperature_run(args.input/name, args.out/name/args.arm, args.root.resolve(), args.workers, args.arm)


if __name__ == "__main__":
    main()
