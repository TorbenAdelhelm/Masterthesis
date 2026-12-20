r"""Check reduced grids and upstream sensitivity with 5080, without PFLOTRAN.

From the repo root, run .\.venv\Scripts\python.exe examples/paired_pce_5080/check_layouts.py
--dataset PATH. The optional --csv FILE records each comparison in degrees C.
All pumps in the original maps are replaced. No original temperature label
applies to the new layouts. Sizes and distances below are exploratory.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from subsurface_uq.experiments.legacy.paired_5080 import RUNS, SHAPE
from subsurface_uq.surrogates.frozen_temperature import load_frozen_temperature_model
from subsurface_uq.surrogates.release25_runtime import Release25FixedFields

# Coordinates in native grid cells, positive row in direction of regional flow.
LAYOUTS = {
    "across_50": [(0, -5), (0, 5)],
    "along_50": [(0, 0), (10, 0)],
    "along_100": [(0, 0), (20, 0)],
    "triangle": [(0, -5), (0, 5), (20, 0)],
}
GRIDS = [(448, 416), (576, 544), (704, 672)]


def fields(folder, run):
    with h5py.File(folder / run / "pflotran.h5") as h:
        def at(year):
            key, = [k for k in h if k.endswith(" y") and "Time" in k and float(k.split()[-2]) == year]
            return h[key]

        initial, final = at(0), at(27.5)
        k = torch.tensor(initial["Permeability X [m^2]"][:].reshape(SHAPE), dtype=torch.float32)
        p = torch.tensor(initial["Liquid Pressure [Pa]"][:].reshape(SHAPE), dtype=torch.float32)
        if not (torch.isfinite(p).all() and torch.isfinite(k).all() and k.min() > 0 and
                p[-1].mean() < p[0].mean()):
            raise ValueError(f"{run}: invalid fields or unexpected pressure direction")
        x, y = [final[f"Liquid {axis}-Velocity [m_per_y]"][:] for axis in "XY"]
        angle = np.rad2deg(np.abs(np.arctan2(x, y)))
        print(run, "archived fraction vy>0", np.mean(y > 0), "absolute angle p50/p90 (deg)",
              np.round(np.percentile(angle, [50, 90]), 2), flush=True)
    return k, p


def local_temperature(adapter, k, p, grid, pumps, upper, shift=None):
    """Align the same 80 x 64 region across two successive model crops."""
    h, w = grid
    a, b = (np.array(k.shape) - grid) // 2
    region = np.s_[a:a+h, b:b+w]
    field = k[region].clone()
    hp = torch.ones_like(field)
    row, col = h//2 - 24, w//2
    for dy, dx in pumps:
        hp[row+dy, col+dx] = 2
    if shift is not None:
        # Diagnostic only. Weight is zero outside a 50 m disk, with 2x at its center.
        i, j = np.ogrid[:h, :w]
        distance = np.hypot(i-row-shift, j-col)
        weight = (1 + np.cos(np.pi * np.minimum(1., distance/10.))) / 2
        field *= torch.as_tensor(2**weight, dtype=field.dtype)
        field.clamp_(max=upper)
    pred = adapter.predict(field, Release25FixedFields(hp, p[region]))
    velocity_shape = np.array(pred["velocity"].shape[-2:])
    t = pred["temperature"].detach().cpu().squeeze(0).numpy()
    origin = (np.array(grid)-velocity_shape)//2 + (velocity_shape-np.array(t.shape))//2
    y, x = np.array([row, col])-origin
    roi = t[y-8:y+72, x-32:x+32]
    if (t.shape != (h-333, w-333) or tuple(origin) != (166, 166)
            or roi.shape != (80, 64) or not np.isfinite(roi).all()):
        raise RuntimeError(f"Unexpected 5080 crop for {grid}, got {t.shape} at {origin}")
    return roi.astype(float)


def compare(run, layout, test, grid, field, reference):
    error = field-reference
    return dict(run=run, layout=layout, test=test, rows=grid[0], cols=grid[1],
                rmse_C=float(np.mean(error**2)**.5), max_abs_C=float(np.abs(error).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load((args.dataset / "inputs/settings.yaml").read_text())
    if settings["grid"]["ncells"][:2] != list(SHAPE) or settings["grid"]["size"][:2] != [12800]*2:
        parser.error("Expected the giant 5080 grid at 5 m spacing")
    upper = float(settings["permeability"]["max"])
    model = load_frozen_temperature_model(
        ROOT / "configs/frozen_temperature.random_k.by_reference.yaml", asset_root=ROOT,
        reference_id="RUN_4", prepared_pki_dir=ROOT / "data/synthetic_release/prepared_temperature",
        torch_threads=4)
    # Only use the checkpoint adapter. Pressure and material are supplied per case.
    adapter = model.surrogate.adapter
    rows = []
    for run in RUNS:
        k, p = fields(args.dataset, run)
        for layout, pumps in LAYOUTS.items():
            base = [local_temperature(adapter, k, p, g, pumps, upper) for g in GRIDS]
            for g, t in zip(GRIDS[:-1], base[:-1]):
                rows.append(compare(run, layout, "crop_vs_largest", g, t, base[-1]))
            if layout == "along_100":
                # Only cells strictly downstream of the first pump enter this test.
                for dy in (-20, -10, 10, 30):
                    t = local_temperature(adapter, k, p, GRIDS[1], pumps, upper, dy)
                    rows.append(compare(run, layout, f"shift_{dy*5:+d}m", GRIDS[1],
                                        t[9:], base[1][9:]))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for test, h in sorted({(r["test"], r["rows"]) for r in rows}):
        group = [r for r in rows if (r["test"], r["rows"]) == (test, h)]
        rms = [r["rmse_C"] for r in group]
        print(test, h, "n", len(group), "RMSE min/median/max", np.round(np.percentile(rms, [0,50,100]), 5),
              "peak range", np.round(np.percentile([r["max_abs_C"] for r in group], [0,100]), 5))


if __name__ == "__main__":
    main()
