"""Read the three raw 5080 PFLOTRAN simulations and replay the frozen LGCNN."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import yaml

from ...io import sha256_file

RUNS = ("RUN_1", "RUN_2", "RUN_4")
SHAPE = (2560, 2560)
# [start, stop) offsets from the injection cell. Flow is toward positive rows.
K_BOX = (-8, 56, -16, 17)
T_BOX = (1, 41, -8, 9)


def window(center, box, origin=(0, 0)):
    row, col = np.subtract(center, origin)
    a, b, c, d = box
    return np.s_[row+a:row+b, col+c:col+d]


def select_pumps(material, origin, output_shape):
    """Select by geometry alone, with disjoint input patches and complete output labels."""
    pumps = np.argwhere(material == 2)
    selected = []
    used = np.zeros(material.shape, dtype=bool)
    for center in pumps:
        patch = window(center, K_BOX)
        target = window(center, T_BOX, origin)
        if any(s.start < 0 or s.stop > n
               for ss, shape in ((patch, material.shape), (target, output_shape))
               for s, n in zip(ss, shape)):
            continue
        if np.count_nonzero(material[patch] == 2) != 1 or used[patch].any():
            continue
        selected.append(center)
        used[patch] = True
    if not selected:
        raise ValueError("No complete single-pump patches inside the prediction footprint")
    return np.array(selected)


def read_raw(file):
    import h5py
    with h5py.File(file, "r") as f:
        def at(year):
            keys = [k for k in f if "Time" in k and k.endswith(" y")
                    and float(k.split()[-2]) == year]
            if len(keys) != 1:
                raise ValueError(f"{file}: expected one snapshot at {year} years")
            return f[keys[0]]

        initial = at(0.)
        final = at(27.5)
        k = initial["Permeability X [m^2]"][:].reshape(SHAPE)
        p = initial["Liquid Pressure [Pa]"][:].reshape(SHAPE)
        hp = initial["Material ID"][:].reshape(SHAPE)
        temp = final["Temperature [C]"][:].reshape(SHAPE)
    if (not all(np.isfinite(a).all() for a in (k, p, hp, temp))
            or k.min() <= 0 or (hp == 2).sum() != 100
            or np.diff(p, axis=0).mean() >= 0 or np.abs(np.diff(p, axis=1)).max() > .1):
        raise ValueError(f"Unexpected grid, pressure direction or values in {file}")
    return k, p, hp, temp


def replay(root, dataset, dest, name, threads):
    from ...surrogates.release25_runtime import PreparedLGCNNScenario
    from ...surrogates.frozen_temperature import load_frozen_temperature_model
    from .compare_checkpoints import crop_origin

    file = dataset / name / "pflotran.h5"
    k, pressure, hp, high = read_raw(file)
    prepared = root / "data/synthetic_release/prepared_temperature"
    config = root / "configs/frozen_temperature.random_k.by_reference.yaml"
    model = load_frozen_temperature_model(config, asset_root=root, reference_id=name,
                                          prepared_pki_dir=prepared, torch_threads=threads)
    if not model.metadata["release25"]["random_k"] or model.metadata["fixed_run_id"] != name:
        raise ValueError("Expected 5080 with this run's prepared operating conditions")
    sc = PreparedLGCNNScenario.from_prepared_pki(prepared, name)
    np.testing.assert_array_equal(hp, model.surrogate.fixed_inputs.material_id.cpu().numpy())
    np.testing.assert_allclose(pressure, model.surrogate.fixed_inputs.pressure.cpu().numpy(), rtol=0, atol=.12)
    np.testing.assert_allclose(k, sc.original_permeability.numpy(), rtol=2e-6, atol=1e-17)
    del sc, pressure
    print(name, "verified K, pumps and pressure. Running 5080...", flush=True)
    low = model.predict_temperature(k.astype(np.float32))
    vs = model.surrogate.adapter.last_velocity_shape
    origin = tuple(map(int, np.add(crop_origin(k.shape, vs), crop_origin(vs, low.shape))))
    if origin != (166, 166) or low.shape != (2227, 2227) or not np.isfinite(low).all():
        raise ValueError(f"Unexpected 5080 output footprint {origin}, {low.shape}")
    centers = select_pumps(hp, origin, low.shape)
    inputs = np.stack([k[window(c, K_BOX)] for c in centers])
    l = np.stack([low[window(c, T_BOX, origin)] for c in centers])
    h = np.stack([high[window(c, T_BOX)] for c in centers])
    score = float(np.sqrt(np.mean((low[600:1628, 600:1628] - high[766:1794, 766:1794])**2)))
    target = dest / f"{name}.npz"
    np.savez_compressed(target, centers=centers, k=inputs, low=l, high=h)
    result = dict(run=name, selected=len(centers), file=str(file), input_box=K_BOX, output_box=T_BOX,
                  grid_m=5, years=27.5, origin=origin, center_rmse_C=score,
                  pairs_sha256=sha256_file(target), files_sha256=model.metadata["files_sha256"])
    print(name, "regions", len(centers), "central RMSE", score, flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    d = args.dataset.resolve()
    settings = yaml.safe_load((d / "inputs/settings.yaml").read_text())["permeability"]
    bounds = [float(settings[key]) for key in ("min", "max")]
    if settings["case"] != "perlin_v2" or not 0 < bounds[0] < bounds[1]:
        raise ValueError("Expected 5080 Perlin v2 permeability bounds")
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for name in RUNS:
        records.append(replay(args.root.resolve(), d, args.out, name, args.threads))
        gc.collect()
    manifest = dict(dataset=str(d), release="5080", bounds_m2=bounds, runs=records)
    (args.out / "pairs.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
