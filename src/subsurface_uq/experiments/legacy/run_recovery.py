"""Evaluate permeability reconstructions against the four historical raw PFLOTRAN temperature labels."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import csv
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import h5py
import numpy as np
from threadpoolctl import threadpool_limits

from .borehole_comparison import exact_law, generate
from ..localized_scan import atomic_json, seed_for
from ...io import sha256_file
from ...sampling.borehole_residual import fit_residual_law
from ...sampling.munich_measurements import load_munich_hydraulic_conductivity_measurements
from ...sampling.workbook_prior import fit_wells
from ...sampling.separable_gaussian import SeparableGaussianSampler
from ...sampling.gstools_reference import GSToolsReferenceFFTSampler
from ...surrogates.frozen_temperature import load_frozen_temperature_model
from ...validation.temperature import center_crop_2d

RUNS = ("RUN_0","RUN_2","RUN_3","RUN_4")
SHAPE = (2560,2560)
INITIAL = "   0 Time  0.00000E+00 y"
FINAL = "   1 Time  2.75000E+01 y"


def baseline(args, run, stage):
    root = args.root
    f = root/"data/reference_cases"/run/f"{run}.reference.npy"
    k = np.load(f,mmap_mode="r")
    model = load_model(args, run)
    h5path = args.raw/run/"pflotran.h5"
    with h5py.File(h5path) as h:
        raw = h[INITIAL]
        np.testing.assert_array_equal(raw["Permeability X [m^2]"][:].reshape(SHAPE).astype("float32"),k)
        fixed = model.surrogate.fixed_inputs
        pressure = raw["Liquid Pressure [Pa]"][:].reshape(SHAPE)
        np.testing.assert_allclose(fixed.pressure.cpu().numpy(),pressure,atol=.12,rtol=0)
        material = raw["Material ID"][:].reshape(SHAPE)
        np.testing.assert_array_equal(fixed.material_id.cpu().numpy(), material)
        pred = model.predict_temperature(k)
        label = h[FINAL]["Temperature [C]"][:].reshape(SHAPE)
        target = center_crop_2d(label,pred.shape)
        np.save(stage/"label_C.npy",target)
        np.save(stage/"prediction_C.npy",pred)
        pumps = np.argwhere(material==2)
    return dict(model=model.metadata, reference_sha256=sha256_file(f),raw_sha256=sha256_file(h5path),
                label_group=FINAL, pumps_rc=pumps.tolist(), target_shape=list(pred.shape),
                input_normalization=model.normalization_diagnostics(k))


def load_model(args, run):
    return load_frozen_temperature_model(args.root/"configs/frozen_temperature.by_reference.auto.example.yaml",
                                         asset_root=args.root,torch_threads=args.workers,reference_id=run)


def reconstruct(args, run, stage):
    source = args.root/"run_output/workbook_boreholes/all_runs/workbook_mapping.zip"
    with ZipFile(source) as archive:
        registration = json.loads(archive.read(f"{run}/registration.json"))
        if not registration["accepted"]:
            raise ValueError(f"{run} registration was rejected")
        table = list(csv.DictReader(io.StringIO(archive.read(f"{run}/workbook_matches.csv").decode("utf-8-sig"))))
    table = [r for r in table if r["eligible_positive_q_unconfined"].lower()=="true"]
    data,_ = load_munich_hydraulic_conductivity_measurements(args.workbook)
    book = {int(r):i for i,r in enumerate(data.excel_row)}
    rows = [int(r["excel_row"]) for r in table]
    kh = data.hydraulic_conductivity_m_s[[book[i] for i in rows]]
    np.testing.assert_allclose(kh,[float(r["hydraulic_conductivity_m_s"]) for r in table],rtol=1e-12,atol=0.)
    logs = np.log10(kh / 7.5e6)
    cells = np.array([[int(r["row"]),int(r["column"])] for r in table])
    pos = 5.*np.array([[float(r["fractional_row"]),float(r["fractional_column"])] for r in table])
    if len(np.unique(cells,axis=0))!=len(cells):
        raise ValueError("This benchmark requires one eligible reading per occupied cell")
    seeds = [seed_for(20261201,"run-recovery",run,i) for i in range(args.draws)]
    with threadpool_limits(limits=1,user_api="blas"):
        fit = fit_wells(pos,logs,kernel="gaussian",require_spatial=True)
        exact = exact_law(fit.mean,fit.sd,asdict(fit.covariance))
        residual,info = fit_residual_law(pos,logs,exact,fit.diagnostics)
        spec = {}
        for arm,law in [("exact",exact),("residual",residual)]:
            folder=stage/arm
            folder.mkdir()
            print(run,arm,law,flush=True)
            spec_k=law.correlation
            long_isotropic=spec_k.ell_row_m==spec_k.ell_col_m and spec_k.ell_row_m>=2000.
            backend=SeparableGaussianSampler if long_isotropic else GSToolsReferenceFFTSampler
            sampler=generate(folder,SHAPE,5.,law,cells,logs,seeds,args.workers,sampler_factory=backend)
            draws=np.load(folder/"conditional_draws_m2.npy",mmap_mode="r")
            drift=np.max(np.abs(np.log10(draws[:,cells[:,0],cells[:,1]].astype(float))-logs))
            if arm=="exact" and drift>1e-5:
                raise ArithmeticError("Exact conditioning missed a workbook value")
            spec[arm]=dict(law=law.metadata(),sampler=sampler,max_well_difference=float(drift))
            del draws
    return dict(seeds=seeds, excel_rows=rows, cells_rc=cells.tolist(),logs=logs.tolist(),
                workbook_sha256=sha256_file(args.workbook), mapping_sha256=sha256_file(source),
                registration=registration, exact_selection=fit.diagnostics,residual_selection=info,arms=spec)


def predict(args,run,stage):
    import itertools
    model=load_model(args,run)
    folder=args.out/run/"inputs"
    source=json.loads((folder/"manifest.json").read_text())
    for arm in ("exact","residual"):
        median=np.load(folder/arm/"conditional_median_permeability_m2.npy",mmap_mode="r")
        draws=np.load(folder/arm/"conditional_draws_m2.npy",mmap_mode="r")
        for i,k in enumerate(itertools.chain((median,),draws)):
            print(run,arm,i,flush=True)
            pred=model.predict_temperature(k)
            if not np.isfinite(pred).all():
                raise ArithmeticError("Nonfinite temperature")
            np.save(stage/f"{arm}_{i}_C.npy",pred)
    return dict(model=model.metadata,seeds=source["seeds"],inputs_sha256=sha256_file(folder/"manifest.json"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["baseline","inputs","predictions"])
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--raw",type=Path)
    parser.add_argument("--workbook",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--draws",type=int,default=4)
    parser.add_argument("--runs",nargs="+",choices=RUNS,default=RUNS)
    args=parser.parse_args()
    args.root=args.root.resolve()
    for run in args.runs:
        dest=args.out/run/args.phase
        if dest.exists():
            raise FileExistsError(f"Completed destination exists: {dest}")
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/"stage"
            stage.mkdir()
            action={"baseline":baseline,"inputs":reconstruct,"predictions":predict}[args.phase]
            record=action(args,run,stage)
            record["outputs_sha256"]={f.relative_to(stage).as_posix():sha256_file(f) for f in stage.rglob("*.npy")}
            atomic_json(stage/"manifest.json",record)
            stage.rename(dest)
            print(f"Completed {run} {args.phase}",flush=True)


if __name__=="__main__":
    main()
