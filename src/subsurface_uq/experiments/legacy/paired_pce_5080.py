"""Train, test and sample the local 5080 / PFLOTRAN multi-fidelity PCE."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .paired_5080 import RUNS, K_BOX, T_BOX
from ...io import sha256_file
from ...sampling.patch_copula import PatchCopula
from ...pce.basis import evaluate_orthonormal_hermite
from ...pce.multifidelity import PairedHermitePCE


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_pairs(directory):
    manifest = json.loads((directory / "pairs.json").read_text(encoding="utf-8"))
    if manifest["release"] != "5080" or [r["run"] for r in manifest["runs"]] != list(RUNS):
        raise ValueError("Expected distinct RUN_1 / RUN_2 / RUN_4 pairs from release 5080")
    data = {}
    for rec in manifest["runs"]:
        run = rec["run"]
        path = directory / f"{run}.npz"
        if (rec["pairs_sha256"] != sha256_file(path) or tuple(rec["input_box"]) != K_BOX
                or tuple(rec["output_box"]) != T_BOX or rec["years"] != 27.5):
            raise ValueError(f"{run}: modified pairs or incompatible geometry")
        with np.load(path, allow_pickle=False) as z:
            fields = {k: z[k] for k in ("centers", "k", "low", "high")}
        n = rec["selected"]
        for key, shape in (("centers", (n, 2)), ("k", (n, 64, 33)),
                           ("low", (n, 40, 17)), ("high", (n, 40, 17))):
            if fields[key].shape != shape or not np.isfinite(fields[key]).all():
                raise ValueError(f"{run}: invalid {key}")
        data[run] = fields
    return manifest, data


def rmse(a):
    return float(np.sqrt(np.mean(np.square(a, dtype=float))))


def average(field):
    return field.mean(axis=(-2, -1), dtype=float)


def diagnostics(model, c, data, run, ids, output, train_bias):
    fields = data[run]
    x = c.project(fields["k"])
    low = fields["low"].astype(float)
    high = fields["high"]
    d = model.predict(x, model.discrepancy)
    pred = {"raw_5080": low, "raw_plus_bias": low + train_bias,
            "raw_plus_delta": low+d, "lf_pce": model.predict(x, model.low),
            "mf_pce": model.predict(x), "direct_hf_pce": model.predict(x, model.direct)}
    rows = []
    for key, a in pred.items():
        e = a - high
        rows.append(dict(run=run, method=key, count=len(x), field_rmse_C=rmse(e),
                         field_mae_C=float(np.mean(abs(e))), mean_bias_C=float(e.mean()),
                         roi_mean_rmse_C=rmse(average(e)),
                         across_patch_roi_sd_C=float(average(a).std(ddof=1))))
    label = "training" if run == RUNS[0] else "validation" if run == RUNS[1] else "test"
    details = []
    for j, (r, col) in enumerate(fields["centers"]):
        details.append(dict(run=run, split=label, row=int(r), column=int(col),
                            used_for_correction=bool(run == RUNS[0] and j in ids),
                            pflotran_C=average(high[j]), **{k+"_C": average(a[j]) for k,a in pred.items()}))
    np.savez_compressed(output / f"{run}_predictions.npz", coordinates=x, **pred)
    extra = dict(role=label, patches=len(x), pf_mean_C=float(average(high).mean()),
                 pf_across_patch_sd_C=float(average(high).std(ddof=1)),
                 log10_k_reconstruction_rmse=rmse(np.log10(c.generate(x))-np.log10(fields["k"])),
                 low_pce_vs_5080_rmse_C=rmse(pred["lf_pce"]-low),
                 discrepancy_fit_rmse_C=rmse(d-(high-low)),
                 delta_vs_constant_skill=1-(rmse(d-(high-low))/rmse(high-low-train_bias))**2
                 if rmse(high-low-train_bias)>0 else None)
    return rows, details, extra


def fit_and_evaluate(pairs, output, *, dimension=5, budget=20, degree=2,
                     correction_degree=1, draws=100000, seed=5080):
    manifest, data = read_pairs(pairs)
    train = data[RUNS[0]]
    n = len(train["k"])
    if not 1 <= budget <= n or draws < 2:
        raise ValueError("Invalid number of paired samples or Monte Carlo draws")
    output.mkdir(parents=True, exist_ok=True)
    copula = PatchCopula.fit(train["k"], manifest["bounds_m2"], dimension)
    x = copula.project(train["k"])
    # A nested, label-blind subset. No held-out rows enter selection or fitting.
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.permutation(n)[:budget])
    model = PairedHermitePCE.fit(x, train["low"], ids, train["high"][ids],
                                 degree=degree, correction_degree=correction_degree)
    bias = (train["high"][ids]-train["low"][ids]).mean(axis=0)
    field_mean, field_variance = model.moments()
    low_var, delta_var, cross = model.variance_components()
    np.testing.assert_allclose(low_var+delta_var+cross, field_variance, atol=1e-12)
    np.savez_compressed(output/"model.npz", indices=model.indices, low=model.low,
                        discrepancy=model.discrepancy, direct=model.direct, paired=ids,
                        bounds=copula.bounds, mu=copula.mu, sigma=copula.sigma,
                        tail=copula.tail, modes=copula.modes, retained=copula.retained)
    # First average the field coefficients, then square them for the variance
    # of the regional mean. The average of cell variances is a different QoI.
    q = average(model.corrected)
    coords = rng.standard_normal((draws, dimension))
    values = model.predict(coords, q)
    percentiles = np.quantile(values,[.05,.5,.95])
    # Additional example: reveal one local permeability at the pump, and
    # propagate its exact conditional law within the fitted reduced model.
    anchor = (-K_BOX[0], -K_BOX[2])
    held = data[RUNS[2]]
    obs = float(held["k"][0][anchor])
    conditional = copula.condition_one(coords, anchor, obs)
    conditioned = model.predict(conditional, q)
    # Compute field moments without storing draws x rows x columns predictions.
    # After conditioning the Hermite basis is no longer orthonormal.
    phi = evaluate_orthonormal_hermite(conditional, model.indices)
    coefficients = model.corrected.reshape(len(model.indices), -1)
    conditional_mean = (phi.mean(axis=0) @ coefficients).reshape(field_mean.shape)
    phi -= phi.mean(axis=0)
    covariance = phi.T @ phi / (len(phi)-1)
    conditional_var = np.sum(coefficients * (covariance @ coefficients), axis=0)
    np.savez_compressed(output/"moments.npz", mean_C=field_mean, variance_C2=field_variance,
                        variance_lf_C2=low_var, variance_delta_C2=delta_var, twice_cov_C2=cross,
                        one_cell_mean_C=conditional_mean,
                        one_cell_variance_C2=conditional_var.reshape(field_mean.shape))
    k_examples = copula.generate(conditional[:4])
    np.testing.assert_allclose(k_examples[(slice(None), *anchor)], obs, rtol=1e-8, atol=0)
    np.savez_compressed(output/"samples.npz", coordinates=coords, roi_mean_C=values,
                        first_patches=copula.generate(coords[:4]), first_T_C=model.predict(coords[:4]),
                        conditioned_roi_mean_C=conditioned, conditioned_patches=k_examples)
    meta = dict(train=RUNS[0], validation=RUNS[1], test=RUNS[2],
                unit="local pump patch, not independent simulation", seed=seed,
                coordinates=dimension, low_degree=degree, correction_degree=correction_degree,
                low_samples=n, paired_samples=budget, low_terms=len(model.low),
                correction_terms=len(model.discrepancy), condition_numbers=model.condition_numbers,
                marginal_bounds_m2=copula.bounds.tolist(), log10_location=copula.mu,
                log10_scale=copula.sigma, retained_score_second_moment=copula.retained,
                prior=dict(draws=draws, mean_C=float(q[0]), variance_C2=float(q[1:]@q[1:]),
                           sd_C=float(np.linalg.norm(q[1:])), mc_mean_C=float(values.mean()),
                           mc_variance_C2=float(values.var(ddof=1)),
                           fraction_below_10_6_C=float(np.mean(values < 10.6)), p05_p50_p95_C=percentiles.tolist(),
                           spatial_mean_of_variance_C2=float(field_variance.mean())),
                one_cell_example=dict(run=RUNS[2], center=held["centers"][0].tolist(),
                                      observed_k_m2=obs, mc_mean_C=float(conditioned.mean()),
                                      mc_sd_C=float(conditioned.std(ddof=1)),
                                      p05_p50_p95_C=np.quantile(conditioned,[.05,.5,.95]).tolist(),
                                      pf_roi_mean_C=float(average(held["high"][0]))),
                splits={})
    scores, details = [], []
    for run in RUNS:
        rows, points, extra = diagnostics(model, copula, data, run, ids, output, bias)
        scores.extend(rows)
        details.extend(points)
        meta["splits"][run] = extra
    write_csv(output/"metrics.csv", scores)
    write_csv(output/"regions.csv", details)
    (output/"summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for k, v in (("dimension",5),("budget",20),("degree",2),("correction-degree",1),
                 ("draws",100000),("seed",5080)):
        parser.add_argument("--"+k, type=int, default=v)
    with threadpool_limits(limits=2, user_api="blas"):
        result = fit_and_evaluate(**{("output" if k=="out" else k):v
                                     for k,v in vars(parser.parse_args(argv)).items()})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
