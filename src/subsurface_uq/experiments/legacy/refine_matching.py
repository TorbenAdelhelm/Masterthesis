"""Narrow detected joint temperature-tolerance crossings in a completed gradual-matching scan."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from filelock import FileLock
import numpy as np

from .gradual_matching import checkpoint, read_checked, status, verify_model
from ..localized_scan import atomic_json
from .run_recovery import RUNS, load_model
from .run_recovery_scores import write_csv
from ...io import sha256_file
from ...sampling.controlled_fields import physical_permeability


def refine_joint(points,evaluate,width):
    """Continue until adjacent joint pass/fail observations are at most width apart."""
    points={row["alpha"]:row for row in points}
    while True:
        ticks=sorted(points)
        refine=[(a+b)/2 for a,b in zip(ticks,ticks[1:]) if b-a>width and points[a]["accepted"]!=points[b]["accepted"]]
        if not refine:
            return [points[a] for a in sorted(points)]
        for alpha in refine:
            points[alpha]=evaluate(alpha)


def refine(args,run):
    dest=args.out/run
    src=args.recovery/run
    with FileLock(str(dest/".lock")):
        setup=json.loads((dest/"setup.json").read_text())
        previous=json.loads((dest/"complete.json").read_text())
        if previous["scores_sha256"]!=sha256_file(dest/"path_scores.csv"):
            raise ValueError(f"Changed coarse scan for {run}")
        limits=setup["thresholds_C"]
        n=setup["coarse_intervals"] * 2**(setup["refinement_depth"]+args.extra_depth)
        refine_setup=dict(original_score_sha256=previous["scores_sha256"], denominator=n,
                          implementation=sha256_file(Path(__file__)))
        saved=dest/"refinement_setup.json"
        if saved.exists() and json.loads(saved.read_text())!=refine_setup:
            raise ValueError("Different refinement settings at destination")
        atomic_json(saved,refine_setup)
        model=load_model(args,run)
        inputs=json.loads((src/"inputs/manifest.json").read_text())
        baseline=json.loads((src/"baseline/manifest.json").read_text())
        verify_model(model.metadata,baseline["model"])
        label=read_checked(src/"baseline/label_C.npy",baseline["outputs_sha256"]["label_C.npy"])
        field=read_checked(args.root/"data/reference_cases"/run/f"{run}.reference.npy",baseline["reference_sha256"])
        reference=np.log10(field.astype(float))
        cells=np.asarray(inputs["cells_rc"]); readings=np.asarray(inputs["logs"])
        with (dest/"path_scores.csv").open(newline="",encoding="utf-8") as stream:
            original=list(csv.DictReader(stream))
        for r in original:
            r["alpha"]=float(r["alpha"])
            r["accepted"]=r["accepted"]=="True"
        results=[]
        for arm in ("exact","residual"):
            name=arm+"/conditional_draws_m2.npy"
            fields=read_checked(src/"inputs"/name,inputs["outputs_sha256"][name])
            anchor=np.load(dest/(arm+"_anchor_log10.npy"),mmap_mode="r")
            for draw,field in enumerate(fields,1):
                subset=[r for r in original if r["arm"]==arm and int(r["draw"])==draw]
                start=np.log10(field.astype(float))
                def evaluate(alpha):
                    k=physical_permeability((1-alpha)*start+alpha*anchor)
                    key=f"{arm}_{draw}_fine_{round(alpha*n):04d}"
                    row=checkpoint(dest,key,k,reference,cells,readings,label,model)
                    if arm=="exact" and row["max_borehole_difference"]>1e-5:
                        raise ArithmeticError("Exact refined field missed a borehole")
                    return dict(run=run,arm=arm,draw=draw,seed=inputs["seeds"][draw-1],alpha=alpha,
                                accepted=all(status(row,*limits)),**row)
                points=refine_joint(subset,evaluate,1/n)
                results.extend(points)
                print(run,arm,draw,"added",len(points)-len(subset),flush=True)
        write_csv(dest/"refined_scores.csv",results)
        atomic_json(dest/"refined_complete.json",dict(n_rows=len(results),joint_bracket_width=1/n,
                    scores_sha256=sha256_file(dest/"refined_scores.csv")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--recovery",type=Path,default=Path("run_output/run_recovery"))
    parser.add_argument("--out",type=Path,default=Path("run_output/gradual_matching"))
    parser.add_argument("--runs",nargs="+",choices=RUNS,default=RUNS)
    parser.add_argument("--extra-depth",type=int,default=2)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    args.root=args.root.resolve()
    if not 0<=args.extra_depth<=10:
        parser.error("Use an additional depth between zero and ten")
    for run in args.runs:
        refine(args,run)


if __name__=="__main__":
    main()
