"""Map documented workbook sites onto one native reference or every RUN in a dataset."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

from ...sampling.historical_realistic import (
    HISTORICAL_HYDRAULIC_TO_PERMEABILITY_DIVISOR as DIVISOR,
    HISTORICAL_PARENT_CRS,
    load_parent_hydraulic_conductivity_tif,
)
from .workbook_sites import inventory, map_workbook, sha
from ...sampling.raster_registration import register_reference


def local_variance(field, radius):
    """Population variance of finite log values within a square physical window."""
    valid = np.isfinite(field)
    size = 2 * radius + 1
    def box(x):
        return uniform_filter(x, size=size, mode="constant", cval=0., output=np.float64)
    # Centre before squaring to avoid cancellation in nearly constant areas.
    values = np.where(valid, field - np.nanmean(field), 0.)
    fraction = box(valid.astype(float))
    denom = np.maximum(fraction, 1e-12)
    variance = np.maximum(box(values * values)/denom - (box(values)/denom)**2, 0.)
    variance[(fraction < .8 - 1e-10) | ~valid] = np.nan
    return variance


def percentile(reference, values):
    """Midrank empirical CDF. Constant features carry no ranking information."""
    return (np.searchsorted(reference, values, side="left") +
            np.searchsorted(reference, values, side="right")) / (2 * len(reference))


def features(level, variance, distributions):
    high = percentile(distributions[0], level)
    variable = percentile(distributions[1], variance)
    return {"high_k": high, "variance": variable, "both": (high + variable) / 2}


def recovery(points, ranked, known, count, spacing_m, cell_m):
    """Hide every site, select at the prescribed density, then measure spatial recall."""
    chosen = np.array(select_locations(points, ranked, [], count, spacing_m/cell_m))
    distances = cKDTree(chosen).query(known)[0] * cell_m
    return dict(proposals=count, recall_20m=float(np.mean(distances <= 20)),
                recall_100m=float(np.mean(distances <= 100)),
                median_distance_m=float(np.median(distances)))


def evaluate_scores(rows, level, variance, distributions, block, omitted_blocks,
                    density_m2, spacing_m, cell_m):
    """Within-block presence/background concordance; random ranking has expectation 0.5."""
    grouped = defaultdict(set)
    for row in rows:
        r,c = row["parent_row"],row["parent_column"]
        key = (r//block, c//block)
        if (row["eligible_positive_q_unconfined"] and key not in omitted_blocks and
                0 <= r < level.shape[0] and 0 <= c < level.shape[1] and np.isfinite(variance[r,c])):
            grouped[key].add((r,c))
    records = []
    for (br,bc), sites in sorted(grouped.items()):
        roi = np.s_[br*block:(br+1)*block, bc*block:(bc+1)*block]
        valid = np.isfinite(variance[roi])
        r,c = np.array(sorted(sites)).T
        background = features(level[roi][valid], variance[roi][valid], distributions)
        observed = features(level[r,c], variance[r,c], distributions)
        points = np.argwhere(valid)
        known = np.column_stack((r - br*block, c - bc*block))
        budget = max(1, min(len(points), round(len(points)*cell_m**2*density_m2)))
        # Stable order for ties. A seeded, equally spaced random ranking supplies a baseline.
        rng = np.random.default_rng(np.random.SeedSequence([1409,br,bc]))
        background["random"] = rng.random(len(points))
        observed["random"] = background["random"][np.searchsorted(
            np.flatnonzero(valid), np.ravel_multi_index(known.T, valid.shape))]
        for name, values in observed.items():
            ranks = percentile(np.sort(background[name]), values)
            records.append(dict(method=name, block_row=br, block_column=bc, sites=len(sites),
                                background_cells=int(valid.sum()), concordance=float(np.mean(ranks)),
                                top_decile_fraction=float(np.mean(ranks >= .9)),
                                **recovery(points, background[name], known, budget, spacing_m, cell_m)))
    if not records:
        raise ValueError("No external workbook sites with usable local variance for score comparison")
    scores = {}
    for method in ("high_k","variance","both","random"):
        part = [v for v in records if v["method"] == method]
        scores[method] = dict(blocks=len(part), sites=sum(v["sites"] for v in part),
                              equal_block_recall_20m=float(np.mean([v["recall_20m"] for v in part])),
                              equal_block_recall_100m=float(np.mean([v["recall_100m"] for v in part])),
                              equal_block_concordance=float(np.mean([v["concordance"] for v in part])),
                              equal_block_top_decile_fraction=float(np.mean([v["top_decile_fraction"] for v in part])))
    return records, scores


def select_locations(points, scores, documented, count, spacing):
    """Keep distinct documented cells first, then greedily rank spaced proxy candidates."""
    selected = list(documented)[:count]
    if len(selected) == count:
        return selected
    tree = cKDTree(points)
    selectable = np.ones(len(points), dtype=bool)
    # Exact spacing is permitted. Native cell distances are in index units.
    distance = max(0., np.nextafter(float(spacing), -np.inf))
    for site in selected:
        selectable[tree.query_ball_point(site, distance)] = False
    order = np.argsort(-scores, kind="stable")
    for i in order:
        if selectable[i]:
            selected.append(tuple(map(int,points[i])))
            if len(selected) == count:
                return selected
            selectable[tree.query_ball_point(points[i], distance)] = False
    raise ValueError(f"Only {len(selected)} distinct sites fit this spacing and candidate grid")


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if (args.count < 1 or not all(np.isfinite(x) and x>0 for x in
            (args.cell_m,args.radius_m,args.block_m,args.min_spacing_m))):
        raise ValueError("Use positive finite physical settings and a positive count")
    parent, geo = load_parent_hydraulic_conductivity_tif(args.parent)
    psize = geo["resolution_m"][0]
    a,b,_,d,e,_ = geo["affine_transform"]
    if geo["crs"] != HISTORICAL_PARENT_CRS or (b,d) != (0.,0.) or a <= 0 or e >= 0 or not np.isclose(a,-e):
        raise ValueError("Expected a north-up square EPSG:5678 Munich conductivity raster")
    ref = np.load(args.reference, allow_pickle=False, mmap_mode="r")
    if ref.ndim != 2 or not np.isfinite(ref).all() or np.any(ref <= 0):
        raise ValueError("Expected a positive finite native intrinsic-permeability map in m2")
    stride = round(psize / args.cell_m)
    if stride < 1 or not np.isclose(stride*args.cell_m, psize):
        raise ValueError("Native cell size must divide the parent pixel size")
    registration = register_reference(parent, ref, args.cell_m, psize)
    rows, qc = inventory(args.workbook, geo, registration, ref.shape)
    doc = defaultdict(list)
    for row in rows:
        if row["inside_run"]:
            doc[(row["row"],row["column"])].append(row)
    # Score on the same physical support in both rasters. One proposed cell per parent-scale lattice point.
    radius, block = round(args.radius_m/psize), round(args.block_m/psize)
    if radius < 1 or block < 1:
        raise ValueError("Window radius and block width must span at least one parent cell")
    parent[parent <= 0] = np.nan
    np.log10(parent, out=parent)
    level = parent
    var = local_variance(level, radius)
    valid = np.isfinite(var[::4,::4])
    if not valid.any():
        raise ValueError("No usable parent cells for feature percentiles")
    distributions = [np.sort(image[::4,::4][valid]) for image in (level,var)]
    omit = set()
    if registration["accepted"]:
        corners = np.array([[r,c] for r in (-.5,ref.shape[0]-.5) for c in (-.5,ref.shape[1]-.5)])
        rc = corners @ np.asarray(registration["native_rc_to_parent_rc"]).T + registration["parent_rc_offset"]
        low, high = np.floor((rc.min(axis=0)+.5)/block).astype(int), np.floor((rc.max(axis=0)+.5)/block).astype(int)
        omit = {(r,c) for r in range(low[0],high[0]+1) for c in range(low[1],high[1]+1)}
    blocks, comparison = evaluate_scores(rows, level, var, distributions, block, omit,
                                        args.count / (ref.size * args.cell_m**2),
                                        args.min_spacing_m, psize)
    method = args.method
    if method == "auto":
        method = max(("high_k","variance","both"),
                     key=lambda m:(comparison[m]["equal_block_recall_100m"],
                                   comparison[m]["equal_block_concordance"]))
    offset = stride//2
    small = np.log10(ref[offset::stride,offset::stride].astype(float)*DIVISOR)
    local = local_variance(small, radius)
    inds = np.argwhere(np.isfinite(local))
    points = inds*stride + offset
    values = features(small[tuple(inds.T)], local[tuple(inds.T)], distributions)
    # When a requested cap is smaller than the inventory, prefer eligible sites, then workbook row.
    ordered = sorted(doc, key=lambda k:(not any(v["eligible_positive_q_unconfined"] for v in doc[k]),
                                         min(v["excel_row"] for v in doc[k])))
    selection = select_locations(points, values[method], ordered, args.count, args.min_spacing_m/args.cell_m)
    blind = {}
    target_sites = [k for k in ordered if any(v["eligible_positive_q_unconfined"] for v in doc[k])]
    if target_sites:
        blind_scores = dict(values, random=np.random.default_rng(1409).random(len(points)))
        for name, ranked in blind_scores.items():
            blind[name] = recovery(points, ranked, target_sites, args.count,
                                   args.min_spacing_m, args.cell_m)
    candidates = []
    for rank,(r,c) in enumerate(selection,1):
        documented = doc.get((r,c), [])
        eligible = any(v["eligible_positive_q_unconfined"] for v in documented)
        origin = ("workbook_eligible" if eligible else "workbook_other_record") if documented else "ranked_proxy"
        rr,cc = np.clip(np.rint((np.array([r,c])-offset)/stride).astype(int), 0, np.array(small.shape)-1)
        lv = local[rr,cc]
        fs = features(small[rr,cc], lv, distributions) if np.isfinite(lv) else {}
        east = north = None
        if registration["accepted"]:
            pr,pc = np.asarray(registration["native_rc_to_parent_rc"]) @ [r,c] + registration["parent_rc_offset"]
            ax,_,cx,_,ay,cy = geo["affine_transform"]
            east,north = ax*(pc+.5)+cx, ay*(pr+.5)+cy
        candidates.append(dict(rank=rank, row=r, column=c, location_source=origin,
            estimated_cell_easting_m=east, estimated_cell_northing_m=north,
            excel_rows="|".join(str(v["excel_row"]) for v in documented),
            workbook_conductivity_m_s="|".join(str(v["hydraulic_conductivity_m_s"])
                if v["hydraulic_conductivity_m_s"] is not None else "" for v in documented),
            log10_permeability=float(np.log10(float(ref[r,c]))), value_source="interpolated_RUN_map",
            local_variance_log10=float(lv) if np.isfinite(lv) else None,
            high_k_score=fs.get("high_k"), variance_score=fs.get("variance"), both_score=fs.get("both")))
    summary = dict(reference=args.reference.name, reference_sha256=sha(args.reference),
        workbook=args.workbook.name, workbook_sha256=sha(args.workbook), parent_sha256=geo["sha256"],
        parent_crs=geo["crs"], workbook_crs_assumption="GK4 easting/northing in metres",
        native_shape=list(ref.shape), native_cell_m=args.cell_m, parent_cell_m=psize,
        radius_m=radius*psize, block_m=block*psize, min_proxy_spacing_m=args.min_spacing_m,
        workbook_qc=qc, total_distinct_projected_xy=len({(v["easting_m"],v["northing_m"]) for v in rows}),
        eligible_distinct_xy=len({(v["easting_m"],v["northing_m"]) for v in rows if v["eligible_positive_q_unconfined"]}),
        in_footprint_records=sum(map(len,doc.values())) if registration["accepted"] else None,
        registration=registration, documented_native_cells=len(doc) if registration["accepted"] else None,
        method=method, comparison=comparison, blind_run_recovery=blind, blind_eligible_sites=len(target_sites), excluded_geographic_blocks=sorted(omit),
        selected={kind:sum(v["location_source"]==kind for v in candidates)
                  for kind in ("workbook_eligible","workbook_other_record","ranked_proxy")},
        count=len(candidates), empirical_scoring="Descriptive within-block presence/background ranks; no probability calibration.")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        write_csv(staging/"candidates.csv", candidates)
        write_csv(staging/"workbook_locations.csv", rows)
        write_csv(staging/"score_by_block.csv", blocks)
        (staging/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
        plot(staging/"locations.png", small, candidates, stride, offset, ref.shape, args.reference.name)
        with FileLock(out / ".publish.lock"):
            # A summary denotes a complete bundle. Publish it last, including on a retry.
            (out / "summary.json").unlink(missing_ok=True)
            for file in ("candidates.csv","workbook_locations.csv","score_by_block.csv","locations.png","summary.json"):
                (staging/file).replace(out/file)
    return summary


def plot(path, small, candidates, stride, offset, shape, name):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8,7), layout="constrained")
    ax = fig.subplots()
    first = offset-stride/2
    im = ax.imshow(small-np.log10(DIVISOR), cmap="viridis", origin="upper",
                   extent=[first,first+small.shape[1]*stride,first+small.shape[0]*stride,first])
    for kind,label,style,color,size in (
            ("ranked_proxy","Ranked proxy","o","white",10),
            ("workbook_other_record","Other workbook record","s","#ffb24a",23),
            ("workbook_eligible","Eligible workbook site","x","#fd618a",33)):
        group = [v for v in candidates if v["location_source"] == kind]
        if group:
            ax.scatter([v["column"] for v in group],[v["row"] for v in group],s=size,
                       marker=style,color=color,linewidths=.8,label=f"{label} ({len(group)})")
    ax.set(xlabel="Native column",ylabel="Native row",title=f"{name.split('.')[0]} | {len(candidates)} selected locations",
           xlim=(-.5,shape[1]-.5),ylim=(shape[0]-.5,-.5))
    ax.legend(loc="upper left", fontsize=9, facecolor="#282828",labelcolor="white",framealpha=.88)
    fig.colorbar(im, ax=ax, shrink=.80, label="log10 intrinsic permeability (m²)")
    fig.savefig(path,dpi=180)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--reference", type=Path, help="Single native intrinsic-permeability NPY")
    target.add_argument("--dataset-root", type=Path, help="Dataset with settings.yaml and RUN_* fields")
    parser.add_argument("--rank-proxies", action="store_true", help="Run the historical single-reference candidate experiment")
    for name in ("workbook","parent","output-dir"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--cell-m", type=float, help="Native cell size for a single reference (default 5 m)")
    parser.add_argument("--radius-m", type=float, default=100.)
    parser.add_argument("--block-m", type=float, default=4000.)
    parser.add_argument("--min-spacing-m", type=float, default=200.)
    parser.add_argument("--method", choices=("auto","high_k","variance","both"), default="auto")
    args = parser.parse_args(argv)
    if args.dataset_root and args.cell_m is not None:
        parser.error("--dataset-root reads grid resolution from settings.yaml")
    if args.dataset_root and args.rank_proxies:
        parser.error("--rank-proxies requires a single --reference")
    if not args.rank_proxies:
        summary = map_workbook(args)
        for record in summary["runs"]:
            print(record["run"], record["status"], "workbook records:", record["records"],
                  "eligible:", record["eligible_records"])
        return 0 if all(r["status"] == "registered" for r in summary["runs"]) else 1
    if args.cell_m is None:
        args.cell_m = 5.
    result = run(args)
    print(json.dumps({k:result[k] for k in ("reference","method","selected","count")},indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
