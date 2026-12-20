"""Follow borehole-field paths toward a reference map conditioned on the same readings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
from scipy.linalg import cho_solve
from threadpoolctl import threadpool_limits

from ..localized_scan import atomic_json
from .run_recovery import RUNS, load_model
from .run_recovery_scores import rms, temperature_metrics, write_csv
from ...io import sha256_file
from ...sampling.borehole_residual import BoreholeLaw
from ...sampling.controlled_fields import physical_permeability
from ...sampling.gstools_reference import GSToolsReferenceSpec


def anchor_field(reference, cells, readings, spacing, law):
    """Posterior log mean with the reference as the prior mean, on the registered cell grid."""
    coords = cells * spacing
    residual = readings - reference[tuple(cells.T)]
    weights = cho_solve((law.factor(coords), True), residual)
    out = reference.copy()
    for start in range(0, reference.size, 8192):
        stop = min(start + 8192, reference.size)
        queries = np.column_stack(np.unravel_index(np.arange(start, stop), reference.shape))
        out.flat[start:stop] += law.cross(queries * spacing, coords) @ weights
    return out


def roughness(field):
    dr, dc = rms(np.diff(field, axis=0)), rms(np.diff(field, axis=1))
    return float(np.hypot(dr, dc) / np.sqrt(2))


def status(row, crop, plume):
    return row["rmse_C"] <= crop, row["plume_rmse_C"] <= plume


def scan_path(evaluate, coarse, depth, crop, plume):
    """Refine every detected single-metric crossing, including crossings outside joint acceptance."""
    size = coarse * 2**depth
    stride = 2**depth
    points = {}
    def sample(tick):
        if tick not in points:
            points[tick] = evaluate(tick / size)
    for tick in range(0, size+1, stride):
        sample(tick)
    for _ in range(depth):
        ticks = sorted(points)
        for left, right in zip(ticks, ticks[1:]):
            if right-left > 1 and status(points[left],crop,plume) != status(points[right],crop,plume):
                sample((left+right)//2)
    return [points[tick] for tick in sorted(points)]


def read_checked(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Fingerprint changed: {path}")
    return np.load(path, mmap_mode="r")


def checkpoint(folder, key, field, reference, cells, readings, label, model, cached=None):
    """The JSON commits a point only after its complete temperature array is on disk."""
    record = folder / (key+".json")
    if record.exists():
        row=json.loads(record.read_text())
        if sha256_file(folder/row["temperature_file"])!=row["temperature_sha256"]:
            raise ValueError(f"Changed temperature array at {record}")
        return row
    if cached is None:
        pred = model.predict_temperature(field)
    else:
        pred = cached
    logs = np.log10(np.asarray(field, dtype=float))
    errors = logs[tuple(cells.T)] - readings
    row = dict(logk_rmse=rms(logs-reference), roughness_5m=roughness(logs),
               borehole_rmse=rms(errors), max_borehole_difference=float(np.max(abs(errors))),
               **temperature_metrics(pred,label))
    temperature_file=key+"_C.npy"
    np.save(folder/temperature_file, pred)
    row.update(temperature_file=temperature_file,temperature_sha256=sha256_file(folder/temperature_file))
    atomic_json(record,row)
    return row


def verify_model(actual, original):
    # Thread count can affect floating-point results; require the archived numerical configuration.
    for key in ("files_sha256","fixed_run_id","release25","streamlines","torch_threads","inference_numerics"):
        if actual[key] != original[key]:
            raise ValueError(f"Model context differs from historical comparison: {key}")
    if actual["inference_device"]["selected"]!=original["inference_device"]["selected"]:
        raise ValueError("Selected inference device differs from archived predictions")


def run_case(args, run):
    root, previous = args.root, args.recovery/run
    dest=args.out/run
    dest.mkdir(parents=True,exist_ok=True)
    records={p:json.loads((previous/p/"manifest.json").read_text()) for p in ("baseline","inputs","predictions")}
    base,inputs,old=(records[k] for k in ("baseline","inputs","predictions"))
    if old["inputs_sha256"]!=sha256_file(previous/"inputs/manifest.json") or inputs["seeds"]!=old["seeds"]:
        raise ValueError("Archived predictions do not match starting draws")
    setup=dict(run=run,source_manifests={p:sha256_file(previous/p/"manifest.json") for p in records},
               thresholds_C=[args.crop,args.plume],coarse_intervals=args.coarse,refinement_depth=args.depth,
               implementation=sha256_file(Path(__file__)))
    with FileLock(str(dest/".lock")),threadpool_limits(limits=1,user_api="blas"):
        setup_file=dest/"setup.json"
        if setup_file.exists() and json.loads(setup_file.read_text())!=setup:
            raise ValueError("Different settings in output directory")
        atomic_json(setup_file,setup)
        model=load_model(args,run)
        verify_model(model.metadata,base["model"])
        verify_model(model.metadata,old["model"])
        kref=read_checked(root/"data/reference_cases"/run/f"{run}.reference.npy",base["reference_sha256"])
        reference=np.log10(kref.astype(float))
        label=read_checked(previous/"baseline/label_C.npy",base["outputs_sha256"]["label_C.npy"])
        cells,readings=np.asarray(inputs["cells_rc"]),np.asarray(inputs["logs"])
        raw_t=read_checked(previous/"baseline/prediction_C.npy",base["outputs_sha256"]["prediction_C.npy"])
        raw=checkpoint(dest,"reference",kref,reference,cells,readings,label,model,raw_t)
        rows=[]
        for arm in ("exact","residual"):
            pars=inputs["arms"][arm]["law"]
            law=BoreholeLaw(pars["mean"],pars["total_sd"],GSToolsReferenceSpec(**pars["correlation"]),pars["residual_fraction"])
            anchor=anchor_field(reference,cells,readings,5.,law)
            np.save(dest/(arm+"_anchor_log10.npy"),anchor)
            anchor_k=physical_permeability(anchor)
            end=checkpoint(dest,arm+"_anchor",anchor_k,reference,cells,readings,label,model)
            if arm=="exact" and end["max_borehole_difference"]>1e-5:
                raise ArithmeticError("Exact anchor misses a borehole")
            name=arm+"/conditional_draws_m2.npy"
            fields=read_checked(previous/"inputs"/name,inputs["outputs_sha256"][name])
            for i,field in enumerate(fields,1):
                start=np.log10(field.astype(float))
                firstname=f"{arm}_{i}_C.npy"
                initial_t=read_checked(previous/"predictions"/firstname,old["outputs_sha256"][firstname])
                def evaluate(alpha):
                    if alpha==1.:
                        row=end
                    else:
                        k=field if alpha==0. else physical_permeability((1-alpha)*start+alpha*anchor)
                        key=f"{arm}_{i}_{round(alpha*args.coarse*2**args.depth):04d}"
                        row=checkpoint(dest,key,k,reference,cells,readings,label,model,initial_t if alpha==0. else None)
                    if arm=="exact" and row["max_borehole_difference"]>1e-5:
                        raise ArithmeticError("Exact path misses a borehole")
                    return dict(run=run,arm=arm,draw=i,seed=inputs["seeds"][i-1],alpha=alpha,
                                accepted=all(status(row,args.crop,args.plume)),**row)
                points=scan_path(evaluate,args.coarse,args.depth,args.crop,args.plume)
                passes=[r for r in points if r["accepted"]]
                best=max(passes,key=lambda r:r["logk_rmse"]) if passes else None
                print(run,arm,i,"tested",len(points),"best",None if best is None else (best["alpha"],best["logk_rmse"]),flush=True)
                rows.extend(points)
        write_csv(dest/"path_scores.csv",rows)
        atomic_json(dest/"complete.json",dict(n_rows=len(rows),scores_sha256=sha256_file(dest/"path_scores.csv"),
                    reference=raw,thresholds_C=setup["thresholds_C"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--recovery",type=Path,default=Path("run_output/run_recovery"))
    parser.add_argument("--out",type=Path,default=Path("run_output/gradual_matching"))
    parser.add_argument("--runs",nargs="+",choices=RUNS,default=RUNS)
    parser.add_argument("--crop",type=float,default=.20)
    parser.add_argument("--plume",type=float,default=.60)
    parser.add_argument("--coarse",type=int,default=4)
    parser.add_argument("--depth",type=int,default=2)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.coarse<2 or not 0<=args.depth<=12 or not np.isfinite([args.crop,args.plume]).all() or min(args.crop,args.plume)<=0:
        parser.error("Use positive limits, at least two coarse intervals and refinement depth 0 to 12")
    args.root=args.root.resolve()
    for run in args.runs:
        run_case(args,run)


if __name__=="__main__":
    main()
