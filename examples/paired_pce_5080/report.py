"""Render the paired pump-region pilot. Requires only NumPy and Matplotlib."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ink, grey, blue, teal, red = "#132E43", "#465F71", "#004F8E", "#00796E", "#A63C20"
rule = "#CDDAE3"
mpl.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "text.color":ink,
                     "axes.labelcolor":grey, "xtick.color":grey, "ytick.color":grey,
                     "axes.edgecolor":rule, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False, "font.size":11})


def label(f,x,y,s,size=12,color=ink,bold=False,center=False):
    f.text(x,y,s,fontsize=size,ha="center" if center else "left",va="top",
           fontweight="bold" if bold else "normal",color=color,linespacing=1.38)


def page(number,section,title,sub):
    f=plt.figure(figsize=(15,8.5))
    label(f,.042,.965,"GROUNDWATER HEAT PLUMES     /     5080     /     "+section.upper(),10,blue,True)
    label(f,.042,.907,title,23,ink,True)
    label(f,.042,.835,sub,13,grey)
    f.add_artist(Line2D([.042,.958],[.068,.068],transform=f.transFigure,lw=.8,color=rule))
    label(f,.042,.047,"University of Stuttgart    /    Institute for Parallel and Distributed Systems",9,grey)
    label(f,.897,.047,f"{number}   /   4",9,blue,True)
    return f


def heat(f,x,top,h,v,title,cmap,limits):
    w=h*8.5/15*v.shape[1]/v.shape[0]
    ax=f.add_axes([x-w/2,top-h,w,h])
    pic=ax.imshow(v,vmin=limits[0],vmax=limits[1],interpolation="nearest",cmap=cmap)
    ax.set_axis_off()
    label(f,x,top+.043,title,11,ink,True,True)
    return ax,pic


def bar(f,x,y,w,image,ticks):
    c=f.colorbar(image,cax=f.add_axes([x,y,w,.012]),orientation="horizontal",ticks=ticks)
    c.outline.set_visible(False)
    c.ax.tick_params(labelsize=9,length=2)


def main(folder):
    folder=Path(folder)
    results=folder/"results"
    summary=json.loads((results/"summary.json").read_text())
    audit=json.loads((results/"audit.json").read_text())
    with (results/"metrics.csv").open() as h:
        metrics={(r["run"],r["method"]):r for r in csv.DictReader(h)}
    with (results/"intervals.csv").open() as h:
        intervals=[r for r in csv.DictReader(h) if r["run"]=="RUN_4" and r["law"]=="one_cell"]
    with np.load(folder/"pairs/RUN_4.npz") as p, np.load(results/"RUN_4_predictions.npz") as y:
        k,low,high,mf=p["k"][0],p["low"][0],p["high"][0],y["mf_pce"][0]
        r,c=p["centers"][0]
    count=[summary["splits"][s]["patches"] for s in ("RUN_1","RUN_2","RUN_4")]
    n=summary["paired_samples"]
    def err(run,key,what="field_rmse_C"):
        return float(metrics[run,key][what])
    pdf=folder/"LGCNN_5080_Paired_PCE.pdf"
    with PdfPages(pdf,metadata={"Title":"5080 and PFLOTRAN — paired polynomial chaos pilot"}) as writer:
        f=page(1,"Design","Predicting temperature around a heat pump",
               "The archive has three Perlin fields with different pump layouts. Each example is a region within a run.")
        label(f,.042,.743,"Initial permeability and temperature after 27.5 years",14,blue,True)
        label(f,.042,.686,f"First eligible pump in RUN_4, row {r}, column {c}. Flow runs down the page.",11,grey)
        ax,im=heat(f,.124,.57,.324,np.log10(k),"log₁₀(k/m²)","viridis",(-11,-8.25))
        ax.add_patch(Rectangle((7.5,8.5),17,40,fill=False,color="white",lw=1.3))
        ax.scatter(16,8,s=25,color=ink,edgecolor="white",linewidth=.9)
        bar(f,.057,.198,.134,im,[-11,-10,-9,-8.25])
        for x,v,t in zip([.311,.464,.617],[low,mf,high],["5080","Combined PCE","PFLOTRAN"]):
            _,im=heat(f,x,.57,.324,v,t,"RdBu_r",(10.5,14.5))
        bar(f,.265,.198,.399,im,[10.5,11.5,12.5,13.5,14.5])
        label(f,.464,.134,"Temperature (°C)",10,grey,center=True)
        label(f,.715,.742,"Matched regions",14,blue,True)
        label(f,.715,.685,"The white outline covers 40 × 17 cells,\n5 to 200 m downstream. Inference uses\nthe full grid before cropping.",11)
        label(f,.715,.535,"Training on RUN_1",14,blue,True)
        label(f,.715,.478,f"Fit a polynomial chaos expansion (PCE)\nto {count[0]} local 5080 outputs. Fit a correction\nto {n} matched PFLOTRAN − 5080 fields.",11)
        label(f,.715,.328,"Separate evaluation",14,blue,True)
        label(f,.715,.271,f"RUN_2 provides {count[1]} validation regions.\nRUN_4 provides {count[2]} test regions. Regions\nwithin a run share one simulation.",11)
        writer.savefig(f);plt.close(f)

        f=page(2,"Accuracy","Does the correction help on a different run?",
               "Errors use every cell in the downstream windows. Lower RMSE means closer agreement with PFLOTRAN.")
        methods=["raw_5080","raw_plus_bias","raw_plus_delta","lf_pce","mf_pce","direct_hf_pce"]
        names=["5080","5080 + mean error map","5080 + fitted correction","PCE of 5080","Combined PCE","Direct PFLOTRAN PCE"]
        label(f,.042,.754,"Temperature field RMSE (°C)",14,blue,True)
        for i,(run,color) in enumerate([("RUN_2",blue),("RUN_4",teal)]):
            ax=f.add_axes([.232+.236*i,.305,.186,.34])
            values=[err(run,m) for m in methods]
            ax.set_xlim(0,1.22*max(err(r,m) for r in ("RUN_2","RUN_4") for m in methods))
            ax.barh(range(6),values,height=.55,color=[color if j in (0,4) else "#BBCDD9" for j in range(6)])
            ax.set_yticks(range(6),names if i==0 else [""]*6,fontsize=10.4)
            ax.tick_params(left=False,bottom=False,labelbottom=False,pad=9)
            ax.spines["bottom"].set_visible(False)
            ax.set_ylim(5.5,-.5)
            ax.set_title(run,loc="left",color=color,fontsize=12,fontweight="bold",pad=12)
            for j,v in enumerate(values):
                ax.text(v+.018,j,f"{v:.3f}",ha="left",va="center",fontsize=10,color=ink)
        label(f,.042,.231,f"All three correction methods use the same {n} paired regions. The direct PCE fits PFLOTRAN alone.",10.7,grey)
        label(f,.042,.17,"The combined PCE adds the fitted discrepancy to the PCE of 5080. The mean error map is constant across pumps.",10.4,grey)
        label(f,.718,.754,"Test run",14,blue,True)
        label(f,.718,.694,"RMSE of the regional mean",11.6,ink,True)
        label(f,.718,.637,"5080\nCombined PCE",11.5)
        label(f,.871,.637,"%.3f °C\n%.3f °C"%(err("RUN_4","raw_5080","roi_mean_rmse_C"),err("RUN_4","mf_pce","roi_mean_rmse_C")),11.5,ink,True)
        z=audit["RUN_4"]
        label(f,.718,.49,"Sensitivity to training pairs",12,ink,True)
        label(f,.718,.431,f"The combined PCE beat 5080 in\n{z['beats_raw']} of {audit['repeats']} selections of {n} pairs.\nEach selection reused RUN_1.",11.5)
        label(f,.718,.27,"The correction depends on which\npumps supply simulation labels.\nThe trials share the same test run.",11,grey)
        writer.savefig(f);plt.close(f)

        f=page(3,"Variance","Where does permeability uncertainty affect temperature?",
               "Each map shows the variance of the PCE temperature at each cell. The two maps use the same scale.")
        with np.load(results/"moments.npz") as moments:
            prior=moments["variance_C2"]
            posterior=moments["one_cell_variance_C2"]
        a,b=summary["prior"],summary["one_cell_example"]
        vmax=float(max(prior.max(),posterior.max()))
        vmax=np.ceil(vmax*2)/2
        for x,v,t in zip([.165,.407],[prior,posterior],["Before conditioning","With pump-cell permeability"]):
            _,im=heat(f,x,.688,.422,v,t,"magma",(0,vmax))
        bar(f,.081,.204,.41,im,np.linspace(0,vmax,5))
        label(f,.286,.137,"Temperature variance (°C²)",10.5,grey,center=True)
        label(f,.565,.751,"First test region",14,blue,True)
        label(f,.565,.692,f"At the pump in row {r}, column {c}, we reveal\nk = {b['observed_k_m2']:.3g} m² from the Perlin field.\nThe PFLOTRAN temperature stays hidden.",11.4)
        label(f,.565,.54,"Standard deviation of the regional mean",12.3,ink,True)
        label(f,.565,.483,f"Before conditioning       {a['sd_C']:.3f} °C\nWith one known cell       {b['mc_sd_C']:.3f} °C",11.6)
        label(f,.565,.377,"We average the 680 temperatures in each draw\nbefore computing the standard deviation.",11,grey)
        label(f,.565,.255,"A physical check",12,ink,True)
        label(f,.565,.207,f"{a['fraction_below_10_6_C']:.1%} of prior draws give a regional mean below\nthe initial 10.6 °C. The polynomial has no lower bound.",11,red)
        writer.savefig(f);plt.close(f)

        f=page(4,"Uncertainty","How much does one permeability value tell us?",
               "For each RUN_4 region, we reveal permeability at its pump cell and predict a 90% interval for the regional mean temperature.")
        label(f,.042,.75,"Regional temperature (°C)",14,blue,True)
        label(f,.042,.699,"Regions ordered by the predicted median. Each line spans the 5th to 95th percentiles.",10.7,grey)
        intervals.sort(key=lambda t:float(t["p50_C"]))
        def column(k):return np.array([float(i[k]) for i in intervals])
        x=np.arange(len(intervals))+1
        ax=f.add_axes([.075,.30,.553,.314])
        ax.grid(axis="y",color=rule,lw=.7)
        ax.set_axisbelow(True)
        ax.vlines(x,column("p05_C"),column("p95_C"),color="#9BBED4",lw=2.1)
        ax.plot(x,column("p50_C"),color=blue,lw=1.9)
        inside=column("covered")>0
        for cond,color in [(inside,teal),(~inside,red)]:
            ax.scatter(x[cond],column("pf_mean_C")[cond],c=color,s=15,zorder=3)
        ax.set_xlim(.1,len(x)+1)
        ax.set_xlabel("Test region in median order",fontsize=10)
        ax.tick_params(length=0,pad=6,labelsize=9.6)
        for i,(title,color) in enumerate([("PCE median",blue),("PFLOTRAN inside",teal),("PFLOTRAN outside",red)]):
            label(f,.076+i*.178,.2,title,10.6,color,True)
        label(f,.042,.129,"These intervals propagate permeability uncertainty only. They omit unresolved flow and model error.",10.4,grey)
        z=audit["RUN_4"]
        label(f,.678,.75,"Coverage and width",14,blue,True)
        for i,(key,name) in enumerate([("prior","Before conditioning"),("one_cell","With one known cell")]):
            a=z[key];top=.685-i*.128
            label(f,.678,top,name,11.6,ink,True)
            label(f,.678,top-.05,f"{a['covered90']} / {a['n']} inside     ·     {a['mean_width_C']:.2f} °C mean width",11.4)
        label(f,.678,.406,"What the spread represents",12.5,blue,True)
        label(f,.678,.352,f"The Gaussian copula uses bounded\nlognormal marginals and {summary['coordinates']} coordinates\nfitted on RUN_1. Each interval uses {audit['draws']:,}\nPCE draws.",11)
        label(f,.678,.198,f"After conditioning, coverage is {100*z['one_cell']['covered90']/z['one_cell']['n']:.1f}%.\nA single test run limits this estimate.",11,red,True)
        writer.savefig(f);plt.close(f)
    print(pdf)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=ROOT/"run_output/paired_pce_5080")
    main(parser.parse_args().folder)
