"""RBF-HSIC screening of independent paired realizations, not variance attribution."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def centered_rbf(values):
    """Gaussian Gram matrix, sigma²=median positive squared pairwise distance."""
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("At least four finite paired observations required")
    x = x - x.mean(axis=0)
    squared = np.maximum(np.sum(x * x, axis=1)[:, None] + np.sum(x * x, axis=1)[None, :] - 2 * x @ x.T, 0)
    distances = squared[np.triu_indices(len(x), 1)]
    positive = distances[distances > 0]
    if not len(positive):
        return np.zeros_like(squared), 0.0
    bandwidth2 = float(np.median(positive))
    gram = np.exp(-squared / (2 * bandwidth2))
    centered = gram - gram.mean(0)[None, :] - gram.mean(1)[:, None] + gram.mean()
    return centered, bandwidth2


def _normalized_grams(x):
    grams, bandwidths, active = [], [], []
    for column in x.T:
        # Constant features are unusable, rather than evidence of independence.
        if np.ptp(column) <= 1e-14:
            kernel, bandwidth = np.zeros((len(x), len(x))), 0.0
        else:
            kernel, bandwidth = centered_rbf(column)
        norm = float(np.linalg.norm(kernel))
        usable = norm > 1e-12
        grams.append((kernel / norm if usable else kernel).ravel())
        bandwidths.append(bandwidth)
        active.append(usable)
    return np.asarray(grams), np.asarray(bandwidths), np.asarray(active)


def _alignment(x, y):
    grams, bandwidths, active = _normalized_grams(x)
    target, target_bandwidth = centered_rbf(y)
    norm = float(np.linalg.norm(target))
    if norm <= 1e-12:
        return np.zeros(x.shape[1]), grams, target, bandwidths, active, target_bandwidth
    target /= norm
    score = np.clip(grams @ target.ravel(), 0, 1)
    return score, grams, target, bandwidths, active, target_bandwidth


def dependence_screen(features, target, *, permutations=1999, seed=20261116, permutation_batch=16, progress=None):
    """Exact centered-RBF kernel alignment with whole-draw permutation tests.

    The normalized *biased* HSIC statistic is kernel alignment in [0,1]. It
    detects linear and nonlinear dependence, but does not identify which kind
    caused the score. Permutations retain all input features together, shuffling
    the scalar target across independent field identities. Bonferroni correction
    is over usable features for a fixed predeclared target/feature set. A region
    chosen after looking at the outputs makes the resulting screen exploratory.
    """
    x = np.asarray(features, float)
    y = np.asarray(target, float)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(y) < 8 or x.shape[1] < 1:
        raise ValueError("Finite paired feature matrix and scalar target with N >= 8 required")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Finite paired observations required")
    if np.ptp(y) <= 1e-12:
        raise ValueError("Target is constant; no meaningful dependence ranking")
    if not isinstance(permutations, int) or permutations < 0 or not 1 <= permutation_batch <= 64:
        raise ValueError("Invalid permutation budget")
    scores, grams, target_kernel, bandwidths, active, target_bandwidth = _alignment(x, y)
    xc, yc = x - x.mean(0), y - y.mean()
    denominator = np.sum(xc * xc, 0) * float(yc @ yc)
    linear = np.divide((xc.T @ yc) ** 2, denominator, out=np.zeros(x.shape[1]), where=denominator > 0)
    rng = np.random.default_rng(seed)
    exceedances = np.zeros(x.shape[1], dtype=np.int64)
    for start in range(0, permutations, permutation_batch):
        size = min(permutation_batch, permutations - start)
        shuffled = np.empty((len(y) ** 2, size))
        for j in range(size):
            indices = rng.permutation(len(y))
            shuffled[:, j] = target_kernel[np.ix_(indices, indices)].ravel()
        null_scores = grams @ shuffled
        exceedances += np.sum(null_scores >= scores[:, None] - 1e-12, axis=1)
        if progress:
            progress((start + size) / max(permutations, 1))
    pvalues = (1 + exceedances) / (permutations + 1) if permutations else np.full(x.shape[1], np.nan)
    pvalues[~active] = 1.0
    corrected = np.minimum(1.0, pvalues * int(active.sum()))
    # Independent halves give a cheap ranking-stability diagnostic, not a CI.
    halves = np.array_split(np.random.default_rng(seed + 1).permutation(len(y)), 2)
    del grams
    half_scores = [_alignment(x[ids], y[ids])[0] for ids in halves]
    top = min(5, int(active.sum()))
    half_top = [np.flatnonzero(active)[np.argsort(-s[active], kind="stable")[:top]] for s in half_scores]
    overlap = len(set(half_top[0]) & set(half_top[1])) / top if top else 0.0
    ranks = [rankdata(-s[active], method="average") for s in half_scores]
    correlation = float(np.corrcoef(*ranks)[0, 1]) if active.sum() > 1 and all(np.std(v) > 0 for v in ranks) else None
    return dict(
        n=len(y),
        feature_count=x.shape[1],
        scores=scores.tolist(),
        pearson_r2=np.clip(linear, 0, 1).tolist(),
        usable=active.tolist(),
        bandwidth_squared=bandwidths.tolist(),
        target_bandwidth_squared=target_bandwidth,
        permutations=permutations,
        seed=seed,
        permutation_p=pvalues.tolist(),
        bonferroni_p=corrected.tolist(),
        minimum_adjusted_p=float(active.sum() / (permutations + 1)) if permutations else None,
        half_scores=[s.tolist() for s in half_scores],
        half_top5_overlap=overlap,
        half_rank_spearman=correlation,
        definitions=dict(
            score="Centered Gaussian-kernel alignment (normalized biased HSIC); not a fraction of output variance.",
            bandwidth="For each feature and scalar target: median of positive off-diagonal squared distances; RBF exp(-d²/(2 sigma²)).",
            inference="Whole-realization permutations, p=(1+exceedances)/(B+1); Bonferroni over usable features. Fixed-target assumptions exclude adaptive region/feature selection.",
            interpretation="Associative screening includes linear and nonlinear dependence. Correlated patches share information. Not a causal attribution, nonlinear-effect certificate or optimal measurement ranking.",
            stability="Two independent halves of draw identities; scores/bandwidths refitted separately. Rank agreement is descriptive.",
        ),
    )
