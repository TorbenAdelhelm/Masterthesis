"""Output-targeted screening of paired ensembles; association is not attribution.

Features are linear aggregates of the *saved numerical* log10(K) previews.
No interpolated pixels, pooled laws, independent-cell assumptions or model calls.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .spatial_explorer import selection_geometry


def options(value):
    target = value.get("target", "qoi")
    qoi = value.get("qoi", "mean_warming_C")
    grid = int(value.get("grid", 8))
    boot = int(value.get("bootstrap", 80))
    seed = int(value.get("seed", 1729))
    if target not in {"qoi", "field_spread"} or not isinstance(qoi, str):
        raise ValueError("Invalid influence target")
    if grid not in {4, 8, 12, 16} or not 20 <= boot <= 200 or not 0 <= seed < 2**32:
        raise ValueError("Invalid screening budget")
    return dict(target=target, qoi=qoi, grid=grid, bootstrap=boot, seed=seed)


def matched_previews(path, records_path, n):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    records = json.loads(Path(records_path).read_text(encoding="utf8"))
    if isinstance(records, dict):
        records = records.get("records", [])
    if a.ndim != 3 or len(a) != n or len(records) != n or not np.isfinite(a).all():
        raise ValueError("Matching complete input previews and prediction records required")
    for i, (field, row) in enumerate(zip(a, records, strict=False)):
        checksum = sha256(np.ascontiguousarray(field).view(np.uint8)).hexdigest()
        if row.get("sample_index") != i or row.get("input_preview_sha256") != checksum:
            raise ValueError("Input/output pairing or input preview checksum mismatch")
    return a


def patch_features(previews, input_shape, grid):
    """Same linspace/truncation coordinates as ensemble_browser._thumbnail."""
    n, h, w = previews.shape
    if min(h, w) < grid:
        raise ValueError("Preview resolution is smaller than the candidate grid")
    rr = np.linspace(0, input_shape[0] - 1, h).astype(int)
    cc = np.linspace(0, input_shape[1] - 1, w).astype(int)
    re = np.linspace(0, h, grid + 1).astype(int)
    ce = np.linspace(0, w, grid + 1).astype(int)

    # Partition native cell edges at midpoints between adjacent preview sites.
    def edges(sites, part, size):
        return [0] + [int((sites[k - 1] + sites[k] + 1) // 2) for k in part[1:-1]] + [size]

    rb = edges(rr, re, input_shape[0])
    cb = edges(cc, ce, input_shape[1])
    features = []
    patches = []
    for i in range(grid):
        for j in range(grid):
            r = rr[re[i] : re[i + 1]]
            c = cc[ce[j] : ce[j + 1]]
            cells = np.stack(np.meshgrid(r, c, indexing="ij"), axis=-1).reshape(-1, 2)
            features.append(np.asarray(previews[:, re[i] : re[i + 1], ce[j] : ce[j + 1]], float).mean(axis=(1, 2)))
            patches.append(
                dict(
                    id=f"p{i:02d}-{j:02d}",
                    grid_row=i,
                    grid_column=j,
                    bbox=[rb[i], rb[i + 1], cb[j], cb[j + 1]],
                    cells=cells.tolist(),
                    feature="mean_log10_at_preview_cells",
                    n_sites=len(cells),
                )
            )
    return np.array(features).T, patches


def target_values(path, base, grid, opt, max_probes=64):
    if opt["target"] == "qoi":
        if opt["qoi"] not in base["samples"]:
            raise ValueError("Analyze this regional quantity first")
        return np.asarray(base["samples"][opt["qoi"]], float)[:, None], dict(
            kind="qoi", qoi=opt["qoi"], definition="Variance of one regional quantity across complete fields"
        )
    _, bbox, mask = selection_geometry(base["selection"], grid, "output")
    r0, r1, c0, c1 = bbox
    # Stratified deterministic probe lattice; do not pretend to integrate every native cell.
    side = int(np.sqrt(max_probes))
    rows = np.linspace(0, mask.shape[0], side + 1).astype(int)
    cols = np.linspace(0, mask.shape[1], side + 1).astype(int)
    sites = []
    for a, b in zip(rows[:-1], rows[1:], strict=False):
        for c, d in zip(cols[:-1], cols[1:], strict=False):
            valid = np.argwhere(mask[a:b, c:d])
            if len(valid):
                center = np.array([(b - a - 1) / 2, (d - c - 1) / 2])
                p = valid[np.argmin(np.sum((valid - center) ** 2, axis=1))]
                sites.append([int(p[0] + a + r0), int(p[1] + c + c0)])
    if not sites:
        raise ValueError("Empty output probe selection")
    sites = np.unique(sites, axis=0)
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    y = np.empty((len(source), len(sites)))
    for i, field in enumerate(source):
        y[i] = field[sites[:, 0], sites[:, 1]]
    y -= np.asarray(base["reference"]["values_C"])[:, None]
    return y, dict(
        kind="field_spread",
        probe_cells=sites.tolist(),
        n_probes=len(sites),
        native_mean_cell_variance=base["cell_spread"]["mean_cell_variance"],
        definition="Mean pointwise temperature/anomaly variance at the listed output probes; spatial approximation, not variance of a regional mean",
    )


def _scores(x, y):
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    xx = np.sum(xc * xc, axis=0)
    yy = float(np.sum(yc * yc))
    cross = xc.T @ yc
    score = (
        np.divide(np.sum(cross * cross, axis=1), xx * yy, out=np.zeros(x.shape[1]), where=xx > 0)
        if yy > 0
        else np.zeros(x.shape[1])
    )
    return np.clip(score, 0, 1), cross, xx, yy


def cross_validated_scores(x, y, seed):
    """Held-out SSE improvement versus each training fold's constant predictor."""
    folds = np.array_split(np.random.default_rng(seed).permutation(len(x)), 5)
    sse = np.zeros(x.shape[1])
    baseline = 0.0
    for test in folds:
        train = np.setdiff1d(np.arange(len(x)), test)
        xt = x[train]
        yt = y[train]
        mx = xt.mean(axis=0)
        my = yt.mean(axis=0)
        xc = xt - mx
        yc = yt - my
        xx = np.sum(xc * xc, axis=0)
        slope = np.divide(xc.T @ yc, xx[:, None], out=np.zeros((x.shape[1], y.shape[1])), where=xx[:, None] > 0)
        a = x[test] - mx
        b = y[test] - my
        error = float(np.sum(b * b))
        baseline += error
        sse += error - 2 * np.sum(slope * (a.T @ b), axis=1) + np.sum(slope * slope, axis=1) * np.sum(a * a, axis=0)
    return 1 - sse / baseline if baseline > 0 else np.zeros(x.shape[1])


def screen(previews, temperature_path, base, grid, value, *, progress=None):
    from threadpoolctl import threadpool_limits

    opt = options(value)
    if base["domain"] != "output" or base["n"] < 20:
        raise ValueError("Output screening requires at least 20 paired complete draws")
    x, patches = patch_features(previews, grid.input_shape, opt["grid"])
    y, target = target_values(temperature_path, base, grid, opt)
    if len(x) != len(y) or not np.isfinite(y).all():
        raise ValueError("Finite paired targets required")
    with threadpool_limits(limits=1):
        score, cross, xx, yy = _scores(x, y)
        # Numerical zero regional contrasts (e.g. draw-centred regional means) have no useful ranking.
        if yy <= len(y) * y.shape[1] * 1e-24:
            raise ValueError("Chosen output target has no resolvable ensemble variance; choose another quantity")
        cv = cross_validated_scores(x, y, opt["seed"])
        rng = np.random.default_rng(opt["seed"])
        draws = []
        wins = np.zeros(len(patches))
        ranks = []
        active = np.flatnonzero(xx > len(x) * 1e-24)
        top = min(5, len(active))
        for b in range(opt["bootstrap"]):
            ids = rng.integers(0, len(x), len(x))
            s = _scores(x[ids], y[ids])[0]
            draws.append(s)
            order = active[np.argsort(-s[active], kind="stable")]
            rank = np.full(len(patches), len(patches), int)
            rank[order] = np.arange(1, len(order) + 1)
            ranks.append(rank)
            wins[order[:top]] += 1
            if progress:
                progress((b + 1) / opt["bootstrap"])
    limits = np.quantile(draws, [0.025, 0.975], axis=0)
    rank_limits = np.quantile(ranks, [0.1, 0.9], axis=0)
    rho = (
        np.divide(cross[:, 0], np.sqrt(xx * yy), out=np.zeros(len(patches)), where=xx > 0) if y.shape[1] == 1 else None
    )
    for j, p in enumerate(patches):
        p.update(
            score=float(score[j]),
            cv_r2=float(cv[j]),
            score_ci95=limits[:, j].tolist(),
            rank_interval80=rank_limits[:, j].tolist(),
            top5_frequency=float(wins[j] / opt["bootstrap"]),
            correlation=float(rho[j]) if rho is not None else None,
            feature_sd_log10=float(x[:, j].std(ddof=1)),
            usable=bool(j in active),
        )
    patches.sort(key=lambda p: (not p["usable"], -p["score"], p["id"]))
    for i, p in enumerate(patches):
        p["rank"] = i + 1
    target["variance"] = float(y.var(axis=0, ddof=1).mean())
    return dict(
        schema="input-influence-v1",
        status="screened",
        n=len(x),
        options=opt,
        target=target,
        candidates=patches,
        definitions=dict(
            feature="Mean of log10(K/m²) at listed numerical preview sites, not a native patch average or one borehole.",
            score="Squared covariance divided by input-feature variance and total target variance; scalar target: Pearson correlation squared. Field target: variance-weighted linear association across output probes.",
            cv_r2="Five-fold held-out linear prediction gain relative to training-fold means. Negative values mean worse prediction. Ranking uses the full ensemble and remains exploratory.",
            stability="Whole-draw bootstrap preserves spatial dependence. Marginal 95% score intervals and top-5 selection frequencies describe ranking stability, not causal probabilities or simultaneous confidence.",
            limits="Correlated regions share information: scores do not add to a variance decomposition. Low linear association does not exclude nonlinear effects. No historical locations or causal contributions are inferred.",
        ),
    )


def write_map(folder, result):
    from matplotlib import colormaps
    from PIL import Image

    opt = result["options"]
    a = np.zeros((opt["grid"], opt["grid"]))
    for p in result["candidates"]:
        a[p["grid_row"], p["grid_column"]] = p["score"]
    hi = max(float(a.max()), 1e-12)
    rgba = colormaps["magma"](a / hi)
    Image.fromarray(np.round(rgba[::-1] * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.NEAREST).save(
        Path(folder) / "influence.png"
    )
    np.savez_compressed(Path(folder) / "influence_scores.npz", linear_association=a)
    return dict(
        file="influence.png",
        limits=[0.0, hi],
        unit="linear association R²",
        palette=[list(colormaps["magma"](v)) for v in np.linspace(0, 1, 9)],
    )


def confirmation_plan(result, base, study, case, source_manifest_sha256, input_summary_sha256):
    return dict(
        schema="goal-oriented-conditioning-v1",
        status="planned",
        study_id=study["study_id"],
        reference_id=study["reference"],
        source_manifest_sha256=source_manifest_sha256,
        input_summary_sha256=input_summary_sha256,
        case={k: case[k] for k in ["id", "profile", "trial", "design", "observations", "directory"]},
        input_shape=study["input_shape"],
        output_shape=study["spatial"]["native_temperature_shape"],
        cell_size_m=study["cell_size_m"],
        selection=base["selection"],
        settings=base["settings"],
        fixed_reference_C=base["reference"]["mean_C"],
        target=result["target"],
        candidates=[
            {k: p[k] for k in ["id", "rank", "bbox", "cells", "feature", "n_sites"]}
            for p in result["candidates"][:3]
            if p["usable"]
        ],
        budget=dict(baseline_samples=64, outer_samples=8, inner_samples=16, noise_sd_log10=0.0, seed=81729),
        interpretation="Pilot: each candidate is a separate hypothetical reading of its sampled log-permeability mean, not a borehole or joint campaign. Draw future readings from the current posterior, condition the complete field, rerun the fixed model, and average conditional target variance. No variance-reduction claim until executed. Frozen case/ROI/reference retained; fresh independent validation draws. Candidates selected adaptively, not a globally optimal design.",
    )
