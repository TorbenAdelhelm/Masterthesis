"""Install the supplied 5081 checkpoints and prepare the 5064 RUN_112 operating conditions."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np
import torch
import yaml

from ..io import sha256_file
from ..surrogates.ddunet5081 import P, K, I, X, Y, CENTER, OUTER, T, PKI, STAGE3
from ..surrogates.release25_runtime import Release25Normalizer

SHAPE = (2560, 2560)
FIRST = "   0 Time  0.00000E+00 y"
FINAL = "   4 Time  2.75000E+01 y"


def install_folder(target, provenance, build):
    if target.exists():
        if (target / "provenance.json").is_file() and json.loads((target / "provenance.json").read_text()) == provenance:
            return
        raise FileExistsError(f"Different or incomplete installation at {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "asset"
        stage.mkdir()
        build(stage)
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2))
        stage.rename(target)


def channel_stats(names, bounds):
    return {key: {"index": i, "min": bounds[key][0], "max": bounds[key][1],
                  "norm": None if key in (CENTER, OUTER) else "Rescale"} for i, key in enumerate(names)}


def prepare(args):
    torch.set_num_threads(4)
    for name in ("DDUNet_randomK101dp_step1", "DDUNet_randomK101dp_step3"):
        source = args.models / name
        hashes = {f: sha256_file(source / f) for f in ("settings.yaml", "unet.pth")}
        def copy_model(target):
            for f in hashes:
                shutil.copyfile(source / f, target / f)
        install_folder(args.root / "models" / name, {"doi": "10.18419/DARUS-5081", "sha256": hashes}, copy_model)

    raw = args.sample
    run = raw.parent.name
    if run != "RUN_112":
        raise ValueError("This sample importer expects the 5064 RUN_112 archive layout")
    raw_hash = sha256_file(raw)
    with h5py.File(raw) as h:
        def read(group, key):
            return torch.from_numpy(h[group][key][:].astype(np.float32).reshape(SHAPE))
        p, k, ids = (read(FIRST, key) for key in PKI)
        if set(ids.unique().tolist()) != {1., 2.} or int((ids == 2).sum()) != 100:
            raise ValueError("Expected 100 pump cells in the full RUN_112 material-ID map")
        for example in (raw.parent / "hps").glob("heatpump_inject*.vs"):
            cell = int(example.read_text().strip())
            if cell < 1 or cell > ids.numel() or ids.flatten()[cell - 1].item() != 2:
                raise ValueError(f"{example} and the raw material map disagree")
        target_temperature = read(FINAL, T)
        bounds = {P: [float(p.min()), float(p.max())], K: [float(k.min()), float(k.max())],
                  I: [1., 2.], CENTER: [0., 1.], OUTER: [0., 1.], T: [10.6, 15.6]}
        for key in (X, Y):
            velocity = read(FINAL, key)
            bounds[key] = [float(velocity.min()), float(velocity.max())]
    grid = {"CellsNumber": list(SHAPE), "CellsSize": [5., 5., 5.]}
    info = {**grid, "Inputs": channel_stats(PKI, bounds), "Labels": channel_stats((T,), bounds),
            "reference_pilot_fixed_run": run}
    source = {"doi": "10.18419/DARUS-5064", "run": run, "sample_sha256": raw_hash,
              "input_time": FIRST.strip(), "label_time": FINAL.strip(), "pump_count": 100,
              "layout": "PFLOTRAN x-fast cell IDs, row=y, column=x"}
    def write_prepared(folder):
        (folder / "Inputs").mkdir()
        (folder / "Labels").mkdir()
        (folder / "info.yaml").write_text(yaml.safe_dump(info))
        norm = Release25Normalizer(info)
        torch.save(norm.transform(torch.stack((p, k, ids))), folder / "Inputs" / f"{run}.pt")
        torch.save(norm.transform(target_temperature[None], "Labels"), folder / "Labels" / f"{run}.pt")
    install_folder(args.root / "data/ddunet5081" / run / "prepared_pki", source, write_prepared)
    provenance = ({"kind": "supplied_training_metadata", "sha256": [sha256_file(p) for p in args.training_info]}
                  if args.training_info else {"kind": "provisional_RUN_112_scaling", **source,
                  "velocity_bounds": "RUN_112 final PFLOTRAN extrema, separately for x and y",
                  "temperature_bounds_C": [10.6, 15.6], "bounds": bounds})
    def write_norm(folder):
        if args.training_info:
            for src, name in zip(args.training_info, ("step1.yaml", "step3.yaml")):
                shutil.copyfile(src, folder / name)
        else:
            for name, ins, outs in (("step1", PKI, (X, Y)), ("step3", STAGE3, (T,))):
                table = {**grid, "Inputs": channel_stats(ins, bounds), "Labels": channel_stats(outs, bounds)}
                (folder / f"{name}.yaml").write_text(yaml.safe_dump(table))
    install_folder(args.root / args.normalization_dir, provenance, write_norm)
    print(f"Installed both checkpoints, {run} with 100 pumps, and {provenance['kind']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--models", type=Path, required=True, help="Local DaRUS 5081 directory")
    parser.add_argument("--sample", type=Path, required=True, help="RUN_112 PFLOTRAN output HDF5")
    parser.add_argument("--training-info", type=Path, nargs=2, metavar=("STEP1", "STEP3"))
    parser.add_argument("--normalization-dir", type=Path, default=Path("data/ddunet5081/normalization"))
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
