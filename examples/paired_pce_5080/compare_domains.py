"""Compare paired Gaussian 5080 runs on nested physical domains, one chunk at a time."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from examples.paired_pce_5080 import gaussian_study as study


def load_plan(folder):
    path = folder/"study.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan["schema"] != 2 or plan["screen_only"]:
        raise ValueError("Both runs must contain 5080 inference and sampling hashes")
    return plan, study.kl.SiteGrid(tuple(plan["shape_rc"])), study.sha(path)


def compare(small, large):
    a, inner, hash_a = load_plan(small)
    b, outer, hash_b = load_plan(large)
    if inner == outer:
        raise ValueError("Choose different nested grids, smaller one first")
    rows, cols = inner.window_in(outer)
    overlap = (slice(None), slice(rows.start, rows.start + inner.output[0]),
               slice(cols.start, cols.start + inner.output[1]))
    for key in ("seed", "draws", "sampling_shape_rc", "sampling_origin_global_rc", "cell_m",
                "years", "thresholds_C", "kernel", "code_sha256", "numpy", "threads"):
        if a[key] != b[key]:
            raise ValueError(f"Unmatched study setting {key}")
    for key in ("manifest_sha256", "files_sha256", "pressure_run", "device"):
        if a["model"][key] != b["model"][key]:
            raise ValueError(f"Unmatched model setting {key}")
    results = []
    n = a["draws"]
    for case in a["cases"]:
        name = case["name"]
        if case not in b["cases"]:
            raise ValueError(f"Missing matching case {name}")
        logw = np.empty(n)
        mse, roi_mse = np.empty(n), np.empty(n)
        areas = np.empty((n, len(a["thresholds_C"]), 3))
        for start in range(0, n, study.CHUNK):
            part = slice(start, min(start+study.CHUNK, n))
            path = Path(name)/"draws"/f"{start:07d}.npz"
            with np.load(small/path) as left, np.load(large/path) as right:
                for rec, expected in ((left, hash_a), (right, hash_b)):
                    if (rec["study"].item() != expected or rec["case"].item() != name
                            or not np.array_equal(rec["index"], np.arange(part.start, part.stop))):
                        raise ValueError(f"Unmatched chunk {path}")
                for key in ("sampling_sha256", "log_weight"):
                    if not np.array_equal(left[key], right[key]):
                        raise ValueError(f"Unmatched {key} in {path}")
                if not np.array_equal(left["permeability_m2"], right["permeability_m2"][overlap]):
                    raise ValueError(f"Unaligned permeability in {path}")
                logw[part] = left["log_weight"]
                x, y = left["temperature_C"].astype(float), right["temperature_C"].astype(float)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Nonfinite temperature in {path}")
            squared = (y[overlap]-x)**2
            mse[part] = squared.mean(axis=(1, 2))
            roi_mse[part] = squared[(slice(None), *inner.roi)].mean(axis=(1, 2))
            for j, limit in enumerate(a["thresholds_C"]):
                for k, field in enumerate((x, y[overlap], y)):
                    areas[part, j, k] = (field > limit).sum(axis=(1, 2))*a["cell_m"]**2
        if not np.isfinite(logw).all():
            raise ValueError(f"Nonfinite weights in {name}")
        w = softmax(logw)
        for j, limit in enumerate(a["thresholds_C"]):
            original, shared, extended = areas[:, j].T
            delta = extended - original
            results.append(dict(case=name, threshold_C=limit, draws=n, ess=1/(w@w),
                                small_area_m2=w@original, large_area_m2=w@extended,
                                change_m2=w@delta, change_mcse_m2=study.metrics.stats.mean_mcse(delta, w),
                                outside_m2=w@(extended-shared), overlap_change_m2=w@(shared-original),
                                overlap_rmse_C=np.sqrt(w@mse), roi_rmse_C=np.sqrt(w@roi_mse)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path)
    parser.add_argument("large", type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.small, args.large)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=result[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    main()
