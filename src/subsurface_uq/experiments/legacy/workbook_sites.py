"""Documented Munich workbook sites in registered native permeability grids."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import yaml
from filelock import FileLock

from ...sampling.darus_real import load_release25_raw_permeability_run
from ...sampling.historical_realistic import (
    HISTORICAL_HYDRAULIC_TO_PERMEABILITY_DIVISOR as DIVISOR,
    HISTORICAL_PARENT_CRS,
    load_parent_hydraulic_conductivity_tif,
)
from ...sampling.munich_measurements import load_munich_hydraulic_conductivity_measurements
from ...sampling.raster_registration import register_reference


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()


def read_sites(workbook, metadata):
    from openpyxl import load_workbook
    measurements, qc = load_munich_hydraulic_conductivity_measurements(workbook)
    accepted = set(measurements.excel_row.tolist())
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        source = book[qc["sheet_name"]].values
        columns = {name: i for i, name in enumerate(next(source))}
        rows = []
        a, _, c, _, e, f = metadata["affine_transform"]
        for i, row in enumerate(source, 2):
            east, north, kh = [row[columns[k]] for k in ("Rechtswert", "Hochwert", "KF Wert")]
            if not all(isinstance(v, (int,float)) and np.isfinite(v) for v in (east,north)):
                continue
            pr, pc = (north-f)/e-.5, (east-c)/a-.5
            entry = dict(excel_row=i, object_id=row[columns["Ob_Id"]], easting_m=east,
                         northing_m=north, hydraulic_conductivity_m_s=kh if isinstance(kh,(int,float)) and np.isfinite(kh) else None,
                         stratigraphy=row[columns["Strategrap"]], groundwater_state=row[columns["GW_Zustand"]],
                         eligible_positive_q_unconfined=i in accepted, parent_row=int(np.floor(pr+.5)),
                         parent_column=int(np.floor(pc+.5)))
            rows.append(entry)
    finally:
        book.close()
    return rows, qc


def project_sites(rows, metadata, registration, shape):
    """Project workbook positions using the continuous affine before assigning native cells."""
    a, _, c, _, e, f = metadata["affine_transform"]
    result = []
    for site in rows:
        rec = dict(site, inside_run=None, row=None, column=None,
                   fractional_row=None, fractional_column=None)
        if registration["accepted"]:
            parent_rc = np.array([(site["northing_m"]-f)/e-.5, (site["easting_m"]-c)/a-.5])
            rc = np.linalg.solve(registration["native_rc_to_parent_rc"],
                                 parent_rc - registration["parent_rc_offset"])
            rec["inside_run"] = bool(np.all(rc >= -.5) and np.all(rc < np.asarray(shape)-.5))
            if rec["inside_run"]:
                rec["fractional_row"], rec["fractional_column"] = map(float, rc)
                rec["row"], rec["column"] = map(int, np.floor(rc + .5))
        result.append(rec)
    return result


def inventory(workbook, metadata, registration, shape):
    rows, qc = read_sites(workbook, metadata)
    return project_sites(rows, metadata, registration, shape), qc


MATCH_COLUMNS = ("run", "excel_row", "object_id", "easting_m", "northing_m", "row", "column",
                 "fractional_row", "fractional_column", "distance_to_run_edge_m",
                 "within_one_parent_cell_of_edge", "hydraulic_conductivity_m_s",
                 "workbook_log10_permeability_m2", "stratigraphy", "groundwater_state",
                 "eligible_positive_q_unconfined")

READING_COLUMNS = ("row", "column", "log10_permeability", "record_count", "excel_rows",
                   "min_hydraulic_conductivity_m_s", "max_hydraulic_conductivity_m_s")


def matched_rows(name, sites, geo, registration, shape, cell_m):
    matches = []
    for site in project_sites(sites, geo, registration, shape):
        if not site["inside_run"]:
            continue
        rc = np.array([site["fractional_row"], site["fractional_column"]])
        distance = float(np.min(np.minimum(rc+.5, np.asarray(shape)-.5-rc))*cell_m)
        kh = site["hydraulic_conductivity_m_s"]
        log_k = float(np.log10(kh/DIVISOR)) if kh is not None and kh > 0 else None
        row = dict(site, run=name, distance_to_run_edge_m=distance,
                   within_one_parent_cell_of_edge=distance <= geo["resolution_m"][0],
                   workbook_log10_permeability_m2=log_k)
        matches.append({k:row[k] for k in MATCH_COLUMNS})
    return matches


def eligible_cell_readings(matches):
    groups = defaultdict(list)
    for row in matches:
        if row["eligible_positive_q_unconfined"]:
            groups[row["row"],row["column"]].append(row)
    result = []
    for (r,c), rows in sorted(groups.items()):
        kh = [v["hydraulic_conductivity_m_s"] for v in rows]
        result.append(dict(row=r,column=c,log10_permeability=float(np.mean(
            [v["workbook_log10_permeability_m2"] for v in rows])),record_count=len(rows),
            excel_rows="|".join(str(v["excel_row"]) for v in rows),
            min_hydraulic_conductivity_m_s=min(kh),max_hydraulic_conductivity_m_s=max(kh)))
    return result


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_sources(args):
    if args.reference is not None:
        path = args.reference
        name = path.stem.removesuffix(".reference")
        if not name or name in (".",".."):
            raise ValueError("Reference needs a usable filename")
        return (5. if args.cell_m is None else args.cell_m), [(name,path)]
    settings = yaml.safe_load((args.dataset_root/"settings.yaml").read_text(encoding="utf8"))
    cell_m = float(settings["grid"]["resolution"])
    dirs = sorted((p for p in args.dataset_root.iterdir() if p.is_dir()
                   and re.fullmatch(r"RUN_[0-9]+", p.name)), key=lambda p:int(p.name[4:]))
    if not dirs:
        raise ValueError("No RUN_* folders in dataset")
    return cell_m, [(p.name,p/("pflotran.h5" if (p/"pflotran.h5").is_file() else "permeability.h5"))
                    for p in dirs]


def overview(path, panels, footprints):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    show_overlap = len(footprints) > 1
    count = len(panels) + int(show_overlap)
    cols = min(3,count)
    rows = (count+cols-1)//cols
    fig = Figure(figsize=(4.3*cols,4.2*rows+1.1),layout="constrained")
    grid = fig.add_gridspec(rows+1,cols,height_ratios=[1]*rows+[.18])
    values = [small.ravel() for _,small,_,_ in panels if small is not None]
    limits = np.percentile(np.concatenate(values),[1,99]) if values else (0,1)
    axes = []
    for i,(name,small,shape,matches) in enumerate(panels):
        ax = fig.add_subplot(grid[i//cols,i%cols])
        axes.append(ax)
        if small is None:
            ax.set_title(name)
            ax.text(.5,.5,"Registration unavailable",ha="center",transform=ax.transAxes)
            ax.set_axis_off()
            continue
        nr,nc = shape
        im = ax.imshow(small, extent=[-.5,nc-.5,nr-.5,-.5], cmap="viridis",
                       vmin=limits[0],vmax=limits[1],interpolation="nearest")
        for eligible, marker, color in [(True,"o","#f8fbff"),(False,"s","#ff963b")]:
            g = [v for v in matches if v["eligible_positive_q_unconfined"] == eligible]
            ax.scatter([v["column"] for v in g],[v["row"] for v in g],marker=marker,
                       s=18, c=color, edgecolors="#212121", linewidths=.6)
        ax.set(xlabel="Native column", ylabel="Native row", title=f"{name}   ·   {len(matches)} records",
               xlim=(-.5,nc-.5),ylim=(nr-.5,-.5))
        ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
    if show_overlap:
        i = len(panels)
        area = fig.add_subplot(grid[i//cols,i%cols])
        for name, xy in footprints:
            area.plot(*xy.T, linewidth=1.5, label=name)
        positions = {(v["easting_m"],v["northing_m"]) for _,_,_,matches in panels for v in matches}
        if positions:
            area.scatter(*(np.asarray(sorted(positions))/1000).T, s=6, c="#474747",alpha=.7)
        area.set(xlabel="GK4 easting (km)",ylabel="GK4 northing (km)",
                 title="Overlapping RUN footprints",aspect="equal")
        area.xaxis.set_major_locator(MaxNLocator(4,integer=True))
        area.yaxis.set_major_locator(MaxNLocator(4,integer=True))
        area.ticklabel_format(useOffset=False)
        area.legend(fontsize=8, loc="best", ncol=2)
    if values:
        fig.colorbar(im,ax=axes,shrink=.72,label="Map log₁₀ permeability (m²)")
    legend_ax = fig.add_subplot(grid[-1,:])
    legend_ax.axis("off")
    legend_ax.legend(handles=[Line2D([],[],marker=m,markerfacecolor=c,markeredgecolor="#212121",
        linestyle="none",label=l) for m,c,l in [("o","#f8fbff","Eligible workbook reading"),
        ("s","#ff963b","Other workbook record")]], loc="center", ncol=2,frameon=False)
    fig.suptitle("Documented workbook locations in the native permeability fields", fontsize=15)
    fig.savefig(path,dpi=155)


def map_workbook(args):
    cell_m, sources = run_sources(args)
    parent, geo = load_parent_hydraulic_conductivity_tif(args.parent)
    psize = geo["resolution_m"][0]
    a,b,_,d,e,_ = geo["affine_transform"]
    if geo["crs"] != HISTORICAL_PARENT_CRS or (b,d) != (0.,0.) or a <= 0 or e >= 0 or not np.isclose(a,-e):
        raise ValueError("Expected north-up square EPSG:5678 parent pixels")
    if not np.isfinite(cell_m) or cell_m <= 0 or not np.isclose(round(psize/cell_m)*cell_m,psize):
        raise ValueError("Native cell size must be positive and divide the parent pixel size")
    sites,qc = read_sites(args.workbook,geo)
    summary = dict(workbook=args.workbook.name, workbook_sha256=sha(args.workbook),
                   workbook_qc=qc, workbook_crs_assumption="GK4 easting/northing in metres",
                   parent=args.parent.name, parent_crs=geo["crs"],parent_sha256=geo["sha256"],
                   parent_affine=geo["affine_transform"],parent_cell_m=psize,native_cell_m=cell_m,
                   conductivity_to_training_permeability_divisor=DIVISOR, runs=[])
    all_matches, panels, footprints = [], [], []
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for name,path in sources:
            per_run = stage/name
            per_run.mkdir()
            info = dict(run=name,source=path.name,status="unavailable",records=None,
                        distinct_xy=None,eligible_records=None,eligible_cells=None,edge_records=None)
            summary["runs"].append(info)
            try:
                if args.reference is None:
                    field = load_release25_raw_permeability_run(args.dataset_root,name,cell_size_m=cell_m)
                else:
                    field = np.load(path,allow_pickle=False,mmap_mode="r")
                if field.ndim != 2 or not np.isfinite(field).all() or np.any(field<=0):
                    raise ValueError("Expected finite positive native permeability in two dimensions")
                info["shape"] = list(field.shape)
                info["native_values_sha256"] = hashlib.sha256(np.ascontiguousarray(field).view(np.uint8)).hexdigest()
                info["native_dtype"] = str(field.dtype)
                reg = register_reference(parent,field,cell_m,psize)
            except (OSError,ValueError,KeyError) as exc:
                reg = dict(accepted=False,reason=str(exc))
            (per_run/"registration.json").write_text(json.dumps(reg,indent=2,allow_nan=False),encoding="utf8")
            if not reg["accepted"]:
                info["reason"] = reg.get("reason","registration failed spatial validation thresholds")
                panels.append((name,None,None,[]))
                continue
            matches = matched_rows(name,sites,geo,reg,field.shape,cell_m)
            readings = eligible_cell_readings(matches)
            info.update(status="registered",records=len(matches),
                        distinct_xy=len({(v["easting_m"],v["northing_m"]) for v in matches}),
                        eligible_records=sum(v["eligible_positive_q_unconfined"] for v in matches),
                        eligible_cells=len(readings),
                        edge_records=sum(v["within_one_parent_cell_of_edge"] for v in matches),
                        correlation=reg["correlation"],rmse_log10=reg["rmse_log10"])
            write_table(per_run/"workbook_matches.csv",MATCH_COLUMNS,matches)
            write_table(per_run/"eligible_readings.csv",READING_COLUMNS,readings)
            nr,nc = field.shape
            corners = np.array([[0,0],[0,nc],[nr,nc],[nr,0],[0,0]])-.5
            pr,pc = (corners @ np.asarray(reg["native_rc_to_parent_rc"]).T + reg["parent_rc_offset"]).T
            x0,y0 = geo["affine_transform"][2],geo["affine_transform"][5]
            footprints.append((name,np.column_stack((x0+a*(pc+.5),y0+e*(pr+.5)))/1000))
            all_matches.extend(matches)
            # Sample near the centres of display pixels. The CSV keeps full precision.
            axes = [((np.arange(min(n,384))+.5)*n/min(n,384)).astype(int) for n in field.shape]
            panels.append((name,np.log10(field[np.ix_(*axes)].astype(float)),field.shape,matches))
        summary.update(match_count=len(all_matches),
                       distinct_workbook_records=len({r["excel_row"] for r in all_matches}),
                       distinct_xy=len({(r["easting_m"],r["northing_m"]) for r in all_matches}),
                       distinct_eligible_records=len({r["excel_row"] for r in all_matches
                                                      if r["eligible_positive_q_unconfined"]}))
        table, img, bundle = "workbook_matches.csv","workbook_locations.png","workbook_mapping.zip"
        write_table(stage/table,MATCH_COLUMNS,all_matches)
        (stage/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
        (stage/"README.txt").write_text(MAPPING_NOTES,encoding="utf8")
        overview(stage/img,panels,footprints)
        with ZipFile(stage/bundle,"w",compression=ZIP_DEFLATED) as z:
            for file in sorted(stage.rglob("*")):
                if file.is_file() and file.name != bundle:
                    z.write(file,file.relative_to(stage))
        with FileLock(out/".workbook_mapping.lock"):
            for name in (table,img,bundle):
                (stage/name).replace(out/name)
    return summary


MAPPING_NOTES = """Workbook-only borehole mapping

workbook_matches.csv contains one row per native RUN and matching original Excel row.
A shared well can appear in several overlapping RUN footprints. excel_row identifies
the original workbook record. Distinct projected positions and eligible records are
counted separately in summary.json. Each registered RUN has its own files.

row and column index native permeability input cells from zero. fractional_row and
fractional_column use the cell centre as integer origin. Coordinates are estimated
by matching the native field to the EPSG:5678 TIFF. The workbook CRS is a working
GK4 assumption. within_one_parent_cell_of_edge marks mapped sites within one
parent pixel of a RUN edge; this is a sensitivity flag, not a survey error bound.

hydraulic_conductivity_m_s is the workbook value. workbook_log10_permeability_m2
converts positive workbook values to the historical training convention. The overview
background is the interpolated reference map. Every location marker is a workbook site.

eligible_readings.csv is an input for the covariance-orientation --readings-csv
option for the same RUN. It uses positive Quaternary, explicitly unconfined
workbook readings. There is one row per native cell. For repeated eligible records
in a cell, log10_permeability is their mean in log space. The contributing workbook
rows and the conductivity range are preserved. Review repeated records before
treating the combined value as an exact constraint. Radius or conductivity scores
do not select sites. Links to the historical upstream interpolation inputs are unknown.

registration.json contains the fitted transform and spatial validation diagnostics.
A failed registration has no per-RUN measurement tables and has null counts in the
summary. A successfully registered RUN with zero sites has header-only tables.
"""
