"""Prepare three PFLOTRAN permeability substitutions on one common RUN_4 operating scenario."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile

import h5py
import numpy as np

from ..localized_scan import atomic_json
from .run_recovery import FINAL, INITIAL, SHAPE, load_model
from ...io import sha256_file
from ...validation.temperature import center_crop_2d

CASES = (("SITE_2","exact"),("SITE_2","residual"),("SITE_3","exact"))


def deck_files(raw):
    pending=["pflotran.in"]
    seen=set()
    while pending:
        filename=pending.pop()
        if filename in seen or filename=="permeability.h5":
            continue
        if Path(filename).name != filename or not (raw/filename).is_file():
            raise ValueError(f"Unresolved deck file {filename}")
        seen.add(filename)
        if Path(filename).suffix in {".in",".txt"}:
            body=(raw/filename).read_text()
            for line in body.splitlines():
                line=re.split(r"[#!]",line,maxsplit=1)[0].strip()
                match=re.match(r"^(?:(?:EXTERNAL_FILE|FILE|FILENAME)|TYPE\s+UNSTRUCTURED_EXPLICIT)\s+(\S+)",line,re.I)
                if match:
                    pending.append(match[1])
    return sorted(seen)


def prepare(args):
    raw=args.raw/"RUN_4"
    source_root=args.root/"run_output/workbook_study"
    model=load_model(args,"RUN_4")
    ref=np.load(args.root/"data/reference_cases/RUN_4/RUN_4.reference.npy",mmap_mode="r")
    files=deck_files(raw)
    with h5py.File(raw/"permeability.h5") as h:
        index=h["Cell Ids"][:]-1
        if not np.array_equal(np.sort(index),np.arange(ref.size)):
            raise ValueError("PFLOTRAN cell ID coverage differs from the native grid")
        np.testing.assert_array_equal(h["permeability"][:].astype("float32"),ref.ravel()[index])
    for site,arm in CASES:
        case=site+"_"+arm
        parent=source_root/("boreholes_gaussian" if arm=="exact" else "nugget_comparison/inputs")/site
        record=json.loads((parent/"result.json").read_text())
        paths=parent/"conditional_draws_m2.npy"
        if sha256_file(paths)!=record["outputs_sha256"][paths.name]:
            raise ValueError("Source draw fingerprint changed")
        field=np.load(paths,mmap_mode="r")[0]
        dest=args.out/case
        if dest.exists():
            raise FileExistsError(dest)
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            stage=Path(tmp)/"stage"
            stage.mkdir()
            for name in files:
                shutil.copyfile(raw/name,stage/name)
            shutil.copyfile(raw/"permeability.h5",stage/"permeability.h5")
            with h5py.File(stage/"permeability.h5","r+") as h:
                h["permeability"][:]=field.ravel()[index]
            with h5py.File(stage/"permeability.h5") as h:
                np.testing.assert_array_equal(h["Cell Ids"][:]-1,index)
                np.testing.assert_array_equal(h["permeability"][:],field.ravel()[index])
            pred=model.predict_temperature(field)
            np.save(stage/"lgcnn_C.npy",pred)
            hashes={n:sha256_file(stage/n) for n in files+["permeability.h5","lgcnn_C.npy"]}
            atomic_json(stage/"case.json",dict(site=site,arm=arm,draw=1,seed=record["seeds"][0],
                status="prepared",operating_run="RUN_4",source_ensemble_sha256=record["outputs_sha256"][paths.name],
                purpose="Controlled texture transplant onto the RUN_4 grid and operating conditions",
                target_time_years=27.5,model=model.metadata,sha256=hashes))
            stage.rename(dest)
        print(f"Prepared {case}",flush=True)


def score(args):
    for site,arm in CASES:
        folder=args.out/(site+"_"+arm)
        manifest=json.loads((folder/"case.json").read_text())
        for name,digest in manifest["sha256"].items():
            if sha256_file(folder/name)!=digest:
                raise ValueError(f"Changed solver case input {folder/name}")
        pred=np.load(folder/"lgcnn_C.npy")
        with h5py.File(folder/"permeability.h5") as native,h5py.File(folder/"pflotran.h5") as h:
            idx=native["Cell Ids"][:]-1
            np.testing.assert_allclose(h[INITIAL]["Permeability X [m^2]"][:][idx],native["permeability"][:],
                                       rtol=2e-6,atol=0.)
            full=h[FINAL]["Temperature [C]"][:].reshape(SHAPE)
            truth=center_crop_2d(full,pred.shape)
        from .run_recovery_scores import temperature_metrics
        metrics=temperature_metrics(pred,truth)
        atomic_json(folder/"solver_scores.json",dict(metrics=metrics,output_sha256=sha256_file(folder/"pflotran.h5")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["prepare","score"])
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--raw",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    args.root=args.root.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    (prepare if args.phase=="prepare" else score)(args)


if __name__=="__main__":
    main()
