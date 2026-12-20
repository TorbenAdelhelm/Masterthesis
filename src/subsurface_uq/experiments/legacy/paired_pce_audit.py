"""Paired-subset sensitivity and one-observation predictive interval diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .paired_5080 import K_BOX, RUNS
from .paired_pce_5080 import average, read_pairs, rmse, write_csv
from ...pce.multifidelity import PairedHermitePCE
from ...sampling.patch_copula import PatchCopula


def load_fit(results):
    with np.load(results / "model.npz", allow_pickle=False) as f:
        c = PatchCopula(f["bounds"], float(f["mu"]), float(f["sigma"]), f["modes"],
                        float(f["retained"]), float(f["tail"]))
        meta = json.loads((results / "summary.json").read_text())
        model = PairedHermitePCE(f["indices"], f["low"], f["discrepancy"], f["direct"],
                                 tuple(meta["condition_numbers"]))
    return c, model, meta


def interval_rows(copula, model, data, draws, seed):
    """Use one observed K per held-out patch. No temperature enters the conditioning."""
    x = np.random.default_rng(seed).standard_normal((draws, copula.dimension))
    anchor = (-K_BOX[0], -K_BOX[2])
    q = average(model.corrected)
    marginal = model.predict(x, q)
    for name in RUNS[1:]:
        block = data[name]
        for j, (r, col) in enumerate(block["centers"]):
            observed = float(block["k"][j][anchor])
            target = average(block["high"][j])
            for label in ("prior", "one_cell"):
                samples = marginal
                if label == "one_cell":
                    conditioned = copula.condition_one(x, anchor, observed)
                    samples = model.predict(conditioned, q)
                lo, med, hi = np.quantile(samples, [.05, .5, .95])
                # Empirical CRPS via sorted samples, without an N x N matrix.
                weights = (2*np.arange(draws)+1-draws)/draws
                score = np.mean(abs(samples-target)) - np.mean(np.sort(samples)*weights)
                yield dict(run=name, row=int(r), column=int(col), law=label, k_m2=observed,
                           pf_mean_C=target, mean_C=samples.mean(), sd_C=samples.std(ddof=1),
                           p05_C=lo, p50_C=med, p95_C=hi, covered=int(lo<=target<=hi),
                           width_C=hi-lo, crps_C=score)


def audit(pairs, results, repeats=100, draws=8192, seed=7301):
    if repeats < 1 or draws < 2:
        raise ValueError("Need at least one subset and two interval draws")
    _, data = read_pairs(pairs)
    copula, model, meta = load_fit(results)
    x = {name: copula.project(d["k"]) for name, d in data.items()}
    train = data[RUNS[0]]
    args = dict(degree=meta["low_degree"], correction_degree=meta["correction_degree"])
    with np.load(results / "model.npz") as f:
        ids = f["paired"]
    refit = PairedHermitePCE.fit(x[RUNS[0]], train["low"], ids, train["high"][ids], **args)
    np.testing.assert_allclose(refit.corrected, model.corrected, atol=1e-10)
    rows = list(interval_rows(copula, model, data, draws, seed))
    write_csv(results/"intervals.csv", rows)
    sample_rows = []
    rng = np.random.default_rng(seed+1)
    for j in range(repeats):
        ids = rng.permutation(len(train["low"]))[:meta["paired_samples"]]
        fit = PairedHermitePCE.fit(x[RUNS[0]], train["low"], ids, train["high"][ids], **args)
        for name in RUNS[1:]:
            high, low = data[name]["high"], data[name]["low"].astype(float)
            pred = fit.predict(x[name])
            corrected = low + fit.predict(x[name], fit.discrepancy)
            sample_rows.append(dict(run=name, repeat=j, raw_rmse_C=rmse(low-high),
                                    raw_plus_delta_rmse_C=rmse(corrected-high),
                                    lf_pce_rmse_C=rmse(fit.predict(x[name], fit.low)-high),
                                    mf_pce_rmse_C=rmse(pred-high),
                                    direct_hf_rmse_C=rmse(fit.predict(x[name], fit.direct)-high),
                                    roi_mean_rmse_C=rmse(average(pred-high))))
    write_csv(results/"subset_trials.csv", sample_rows)
    summary = dict(repeats=repeats, draws=draws, seed=seed)
    for name in RUNS[1:]:
        selected = [s for s in sample_rows if s["run"]==name]
        summary[name] = dict(
            beats_raw=sum(r["mf_pce_rmse_C"]<r["raw_rmse_C"] for r in selected),
            beats_lf_pce=sum(r["mf_pce_rmse_C"]<r["lf_pce_rmse_C"] for r in selected),
            beats_direct=sum(r["mf_pce_rmse_C"]<r["direct_hf_rmse_C"] for r in selected),
            delta_improves_raw=sum(r["raw_plus_delta_rmse_C"]<r["raw_rmse_C"] for r in selected),
            mf_rmse_p05_median_p95_C=np.quantile([r["mf_pce_rmse_C"] for r in selected],
                                                  [.05,.5,.95]).tolist())
        for law in ("prior","one_cell"):
            group = [r for r in rows if r["run"]==name and r["law"]==law]
            summary[name][law] = dict(n=len(group), covered90=sum(r["covered"] for r in group),
                                      mean_width_C=float(np.mean([r["width_C"] for r in group])),
                                      crps_C=float(np.mean([r["crps_C"] for r in group])))
    (results/"audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7301)
    with threadpool_limits(limits=2, user_api="blas"):
        print(json.dumps(audit(**vars(parser.parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()
