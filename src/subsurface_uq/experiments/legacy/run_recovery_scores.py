"""Spatial input descriptors and same-scenario recovery of historical temperature labels."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

from .run_recovery import RUNS
from ...validation.temperature import center_crop_2d

PLUME_C=11.1  # 0.5 degrees above the historical 10.6 C background
CELL_KM2=.005**2


def rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=float))))


def temperature_metrics(pred,truth):
    pred=np.asarray(pred,dtype=float)
    truth=np.asarray(truth,dtype=float)
    if pred.shape!=truth.shape or not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Temperature grids must be aligned and finite")
    error=pred-truth
    a,b=pred>=PLUME_C,truth>=PLUME_C
    if not b.any():
        raise ValueError("Reference plume is empty at 11.1 C")
    return dict(rmse_C=rms(error),mae_C=float(np.mean(abs(error))),bias_C=float(error.mean()),
                plume_rmse_C=rms(error[b]),plume_iou=float((a&b).sum()/(a|b).sum()),
                peak_C=float(pred.max()),label_peak_C=float(truth.max()),peak_error_C=float(pred.max()-truth.max()),
                plume_km2=float(a.sum()*CELL_KM2),label_plume_km2=float(b.sum()*CELL_KM2))


def describe(logk, near, plume, high):
    q=np.quantile(logk,[.01,.5,.99])
    row=dict(logk_q01=q[0],logk_q50=q[1],logk_q99=q[2],logk_mean=logk.mean(dtype=float),
             logk_sd=logk.std(dtype=float))
    for lag in (1,10,50):
        dr=rms(logk[lag:]-logk[:-lag])
        dc=rms(logk[:,lag:]-logk[:,:-lag])
        row[f"increment_row_{5*lag}m"]=dr
        row[f"increment_col_{5*lag}m"]=dc
        if lag==1:
            row["roughness_5m"]=np.hypot(dr,dc)/np.sqrt(2.)
    crop=center_crop_2d(logk,near.shape)
    # Connectivity is restricted to the output crop. A four-neighbour path must
    # stay above the historical crop's 75th-percentile permeability.
    components,_=ndimage.label(crop>=high)
    touched=np.unique(components[near])
    touched=touched[touched!=0]
    downstream=plume & ~near
    path=np.isin(components[downstream],touched)
    row["connected_warm_fraction"]=float(np.mean(path))
    return row


def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def score_run(root,out,run):
    folder=out/run
    base=folder/"baseline"
    truth=np.load(base/"label_C.npy")
    bp=np.load(base/"prediction_C.npy")
    info=json.loads((base/"manifest.json").read_text())
    inputs=json.loads((folder/"inputs/manifest.json").read_text())
    pumps=np.asarray(info["pumps_rc"])
    ref=np.log10(np.load(root/"data/reference_cases"/run/f"{run}.reference.npy").astype(float))
    crop=center_crop_2d(ref,truth.shape)
    pumpmask=np.zeros(ref.shape,dtype=bool)
    pumpmask[tuple(pumps.T)]=True
    # A halo retains nearby sources just outside the cropped output.
    halo=20
    expanded=center_crop_2d(pumpmask,tuple(np.array(truth.shape)+2*halo))
    near=ndimage.distance_transform_edt(~expanded)[halo:-halo,halo:-halo]<=20
    plume=truth>=PLUME_C
    downstream=plume&~near
    high=np.quantile(crop,.75)
    reference=describe(ref,near,plume,high)
    temperature_metrics(bp,truth)  # validates the baseline prediction
    cells=np.asarray(inputs["cells_rc"])
    well_ref=rms(ref[tuple(cells.T)]-np.asarray(inputs["logs"]))
    def row(arm,i,descr,t,kerr,ne,kpl,welle):
        return dict(run=run,arm=arm,field=i,observed_cells=len(cells),logk_rmse=kerr,near_pump_logk_rmse=ne,
                    warm_away_logk_rmse=kpl,borehole_logk_rmse=welle,
                    tail_distance_log10=(abs(descr["logk_q01"]-reference["logk_q01"])+
                                         abs(descr["logk_q99"]-reference["logk_q99"]))/2,
                    roughness_ratio=descr["roughness_5m"]/reference["roughness_5m"],
                    connected_fraction_difference=abs(descr["connected_warm_fraction"]-reference["connected_warm_fraction"]),
                    **descr,**temperature_metrics(t,truth),temperature_shift_from_baseline_C=rms(t.astype(float)-bp))
    rows=[row("reference","reference",reference,bp,0.,0.,0.,well_ref)]
    if not (folder/"predictions/manifest.json").exists():
        raise FileNotFoundError(f"Incomplete predictions for {run}")
    for arm in ("exact","residual"):
        inp=folder/"inputs"/arm
        median=np.load(inp/"conditional_median_permeability_m2.npy",mmap_mode="r")
        draws=np.load(inp/"conditional_draws_m2.npy",mmap_mode="r")
        for i in range(len(draws)+1):
            k=np.log10((median if i==0 else draws[i-1]).astype(float))
            t=np.load(folder/"predictions"/f"{arm}_{i}_C.npy")
            descr=describe(k,near,plume,high)
            diff=k-ref
            diff_crop=center_crop_2d(diff,truth.shape)
            rows.append(row(arm,"median" if i==0 else str(i),descr,t,rms(diff),rms(diff_crop[near]),
                            rms(diff_crop[downstream]),rms(k[tuple(cells.T)]-np.asarray(inputs["logs"]))))
    ranks=[]
    for feature in ["logk_rmse","tail_distance_log10","roughness_ratio","near_pump_logk_rmse",
                    "warm_away_logk_rmse","connected_fraction_difference"]:
        draws=[r for r in rows if r["field"].isdigit()]
        vals=np.asarray([r[feature] for r in draws])
        if feature=="roughness_ratio":
            vals=abs(np.log10(vals))
        errors=[r["plume_rmse_C"] for r in draws]
        rho=float(stats.spearmanr(vals,errors).statistic) if len(np.unique(vals))>1 else None
        ranks.append(dict(run=run, input_difference=feature, spearman_vs_plume_rmse=rho, n_draws=len(draws)))
    return rows,ranks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rows,ranks=[],[]
    for run in RUNS:
        case,rs=score_run(args.root,args.out,run)
        rows.extend(case)
        ranks.extend(rs)
    write_csv(args.out/"field_scores.csv",rows)
    write_csv(args.out/"input_error_associations.csv",ranks)


if __name__=="__main__":
    main()
