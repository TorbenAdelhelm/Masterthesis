"""Quantile regression forest and validation of its predictive distributions.

Implements Meinshausen (2006) as used by Szatmari & Pasztor (2019, Geoderma 337),
Sec. 2.2-2.4: every leaf keeps all training responses, so the forest yields the
conditional law ``F(z | x) = sum_i w_i(x) 1{y_i <= z}`` instead of a single mean.
The weights ``w_i(x)`` are stored sparsely, so tens of thousands of training rows
and 500 trees stay tractable.

The forest assumes independent observations and does not model spatially
correlated residuals. Use ``score_quantiles`` or ``accuracy_plot`` on held-out
control data before trusting the intervals: calibration is an empirical
property, not guaranteed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse

Array = np.ndarray


@dataclass(frozen=True)
class AccuracyPlot:
    """Observed fraction ``xi(p)`` of control values inside the ``p`` interval."""

    levels: Array
    observed: Array
    g_statistic: float


@dataclass(frozen=True)
class QuantileScores:
    """Held-out quantile forecasts and the scores derived from them.

    ``quantiles`` has shape [M,len(taus)]; ``inside`` has shape [M,len(levels)]
    and flags ``lower < z <= upper`` for each symmetric interval; ``pinball`` is
    the mean quantile loss over the interior ``taus`` for each control value.
    """

    levels: Array
    taus: Array
    quantiles: Array
    inside: Array
    pinball: Array

    def limits(self, level: float) -> tuple[Array, Array]:
        """Lower and upper limit of the symmetric interval at a grid ``level``."""
        low, high = (self._column((1.0 - level) / 2.0), self._column((1.0 + level) / 2.0))
        return self.quantiles[:, low], self.quantiles[:, high]

    def _column(self, tau: float) -> int:
        index = int(np.searchsorted(self.taus, round(tau, 12)))
        if index >= self.taus.size or not np.isclose(self.taus[index], tau, atol=1e-9):
            raise ValueError("level is not on the scoring grid")
        return index


def _as_features(x: Array, *, name: str = "x") -> Array:
    values = np.asarray(x, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"{name} must have shape [N,F] with N >= 1, got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains non-finite values")
    return values


def _as_probabilities(probs: float | Sequence[float] | Array) -> Array:
    values = np.atleast_1d(np.asarray(probs, dtype=float))
    if values.ndim != 1 or values.size == 0:
        raise ValueError("probabilities must be a non-empty scalar or 1-D sequence")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("probabilities must be finite and within [0,1]")
    return values


class QuantileRegressionForest:
    """Random forest that returns conditional quantiles, not only the mean.

    Defaults mirror the regression defaults of R's ``quantregForest``: 500 trees,
    ``mtry = F/3`` and leaf size 5. R's ``nodesize`` stops splitting nodes of that
    size, whereas ``min_samples_leaf`` guarantees at least that many in-bag
    samples per leaf, so trees are slightly shallower than in R. As in Meinshausen's reference implementation,
    all training observations (not only the in-bag ones) are dropped through
    each tree to define the weights.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 500,
        min_samples_leaf: int = 5,
        max_features: float | int | str | None = 1.0 / 3.0,
        chunk_size: int = 512,
        random_state: int | None = None,
        n_jobs: int | None = None,
    ) -> None:
        if n_estimators < 1 or min_samples_leaf < 1 or chunk_size < 1:
            raise ValueError("n_estimators, min_samples_leaf and chunk_size must be >= 1")
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.chunk_size = int(chunk_size)
        self.random_state = random_state
        self.n_jobs = n_jobs
        self._forest = None
        self._lookups: list[Array] = []
        self._leaf_to_obs: sparse.csr_matrix | None = None
        self._y_sorted: Array | None = None

    @property
    def is_fitted(self) -> bool:
        return self._forest is not None

    @property
    def feature_importances_(self) -> Array:
        """Impurity-based feature importances of the underlying forest."""
        if self._forest is None:
            raise ValueError("fit must be called before reading feature importances")
        return np.asarray(self._forest.feature_importances_)

    def fit(self, x: Array, y: Array) -> QuantileRegressionForest:
        try:
            from sklearn.ensemble import RandomForestRegressor
        except ImportError as error:  # pragma: no cover - depends on environment
            raise ImportError(
                'QuantileRegressionForest requires scikit-learn; install it with `pip install -e ".[qrf]"`'
            ) from error

        features = _as_features(x)
        response = np.asarray(y, dtype=float)
        if response.shape != (features.shape[0],):
            raise ValueError(f"y must have shape [{features.shape[0]}], got {response.shape}")
        if not np.all(np.isfinite(response)):
            raise ValueError("y contains non-finite values")

        forest = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        ).fit(features, response)
        leaves = forest.apply(features)
        order = np.argsort(response, kind="stable")
        rank = np.empty(order.size, dtype=np.int64)
        rank[order] = np.arange(order.size)

        # Sparse leaf-to-observation matrix with columns in ascending-y order:
        # entry (leaf, rank_i) = 1 / (|leaf| * T), so a query row of one-hot
        # leaves multiplied into it gives w_i(x).
        lookups, rows, values, offset = [], [], [], 0
        for tree, estimator in enumerate(forest.estimators_):
            unique, inverse, counts = np.unique(leaves[:, tree], return_inverse=True, return_counts=True)
            lookup = np.full(estimator.tree_.node_count, -1, dtype=np.int64)
            lookup[unique] = offset + np.arange(unique.size)
            lookups.append(lookup)
            rows.append(offset + inverse)
            values.append(1.0 / (counts[inverse] * self.n_estimators))
            offset += unique.size
        self._leaf_to_obs = sparse.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.tile(rank, self.n_estimators))),
            shape=(offset, order.size),
        )
        self._lookups = lookups
        self._y_sorted = response[order]
        self._forest = forest
        return self

    def _check_fitted(self, x: Array) -> Array:
        if not self.is_fitted:
            raise ValueError("fit must be called before predicting")
        features = _as_features(x)
        assert self._forest is not None
        if features.shape[1] != self._forest.n_features_in_:
            raise ValueError(f"expected {self._forest.n_features_in_} features, got {features.shape[1]}")
        return features

    def _chunks(self, features: Array):
        """Yield (slice, sparse weights [M,N] in ascending-y column order)."""
        assert self._forest is not None and self._leaf_to_obs is not None
        leaves = self._forest.apply(features)
        n_trees = leaves.shape[1]
        for start in range(0, features.shape[0], self.chunk_size):
            block = slice(start, start + self.chunk_size)
            ids = np.stack([self._lookups[t][leaves[block, t]] for t in range(n_trees)], axis=1)
            if ids.min() < 0:
                raise RuntimeError("query leaf not found among training leaves")
            query = sparse.csr_matrix(
                (np.ones(ids.size), ids.ravel(), np.arange(0, ids.size + 1, n_trees)),
                shape=(ids.shape[0], self._leaf_to_obs.shape[0]),
            )
            weights = query @ self._leaf_to_obs
            weights.sort_indices()
            yield block, weights

    def predict_mean(self, x: Array) -> Array:
        """Conditional mean ``sum_i w_i(x) y_i``."""
        features = self._check_fitted(x)
        assert self._y_sorted is not None
        out = np.empty(features.shape[0])
        for block, weights in self._chunks(features):
            out[block] = weights @ self._y_sorted
        return out

    def predict_quantiles(self, x: Array, probs: float | Sequence[float] | Array) -> Array:
        """Conditional quantiles ``inf{z : F(z|x) >= p}``, shape [M,len(probs)].

        The infimum runs over training responses with positive weight, so ``p = 0``
        and ``p = 1`` return the smallest and largest of those responses.
        """
        features = self._check_fitted(x)
        levels = _as_probabilities(probs)
        assert self._y_sorted is not None
        out = np.empty((features.shape[0], levels.size))
        for block, weights in self._chunks(features):
            for row in range(weights.shape[0]):
                low, high = weights.indptr[row], weights.indptr[row + 1]
                cdf = np.cumsum(weights.data[low:high])
                # tolerance guards cumulative round-off at the upper tail
                index = np.searchsorted(cdf, levels * cdf[-1] - 1e-12, side="left")
                index = np.minimum(index, high - low - 1)
                out[block.start + row] = self._y_sorted[weights.indices[low:high][index]]
        return out

    def predict_pooled_quantiles(self, x: Array, groups: Array, probs: float | Sequence[float] | Array) -> Array:
        """Quantiles of equally weighted mixtures of conditional distributions.

        Rows with the same ``groups`` label (integers ``0..G-1``) are pooled:
        their weight vectors are averaged, so the result is the quantile of
        ``F(z) = mean_r F(z | x_r)``. With rows = one grid point under many
        input fields, this is the marginal distribution at that point, shape
        ``[G, len(probs)]``.
        """
        features = self._check_fitted(x)
        labels = np.asarray(groups, dtype=np.int64)
        if labels.shape != (features.shape[0],) or labels.min(initial=0) < 0:
            raise ValueError("groups must be non-negative integers, one per row")
        levels = _as_probabilities(probs)
        n_groups = int(labels.max()) + 1
        counts = np.bincount(labels, minlength=n_groups)
        if np.any(counts == 0):
            raise ValueError("every group label 0..G-1 must occur")
        assert self._y_sorted is not None
        pooled = None
        for block, weights in self._chunks(features):
            rows = labels[block]
            indicator = sparse.csr_matrix(
                (1.0 / counts[rows], (rows, np.arange(rows.size))), shape=(n_groups, rows.size)
            )
            part = indicator @ weights
            pooled = part if pooled is None else pooled + part
        pooled = sparse.csr_matrix(pooled)
        pooled.sort_indices()
        out = np.empty((n_groups, levels.size))
        for row in range(n_groups):
            low, high = pooled.indptr[row], pooled.indptr[row + 1]
            cdf = np.cumsum(pooled.data[low:high])
            index = np.searchsorted(cdf, levels * cdf[-1] - 1e-12, side="left")
            index = np.minimum(index, high - low - 1)
            out[row] = self._y_sorted[pooled.indices[low:high][index]]
        return out

    def predict_pooled_exceedance(self, x: Array, groups: Array, threshold: float) -> Array:
        """``P(Z > threshold)`` under the pooled mixture of each group, shape [G]."""
        features = self._check_fitted(x)
        labels = np.asarray(groups, dtype=np.int64)
        if labels.shape != (features.shape[0],):
            raise ValueError("groups must have one label per row")
        assert self._y_sorted is not None
        above = (self._y_sorted > float(threshold)).astype(float)
        n_groups = int(labels.max()) + 1
        total = np.zeros(n_groups)
        for block, weights in self._chunks(features):
            np.add.at(total, labels[block], weights @ above)
        return total / np.bincount(labels, minlength=n_groups)

    def predict_exceedance(self, x: Array, threshold: float | Array) -> Array:
        """``P(Y > threshold_i | x_i)`` for each row; ``threshold`` is a scalar or ``[N]``."""
        features = self._check_fitted(x)
        limits = np.broadcast_to(np.asarray(threshold, dtype=float), (features.shape[0],))
        if not np.all(np.isfinite(limits)):
            raise ValueError("threshold must be finite")
        assert self._y_sorted is not None
        out = np.empty(features.shape[0])
        for block, weights in self._chunks(features):
            coo = weights.tocoo()
            hit = coo.data * (self._y_sorted[coo.col] > limits[block][coo.row])
            out[block] = np.bincount(coo.row, weights=hit, minlength=weights.shape[0])
        return np.clip(out, 0.0, 1.0)  # weights sum to 1 up to rounding

    def predict_interval(self, x: Array, level: float = 0.9) -> tuple[Array, Array]:
        """Symmetric prediction interval from quantiles ``(1-p)/2`` and ``(1+p)/2``."""
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0,1)")
        q = self.predict_quantiles(x, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
        return q[:, 0], q[:, 1]


def g_statistic(levels: Array, observed: Array) -> float:
    """Deutsch (1997) goodness ``G = 1 - int (3 a(p) - 2)(xi(p) - p) dp``.

    ``a(p) = 1{xi(p) >= p}``, so under-coverage is penalized twice as strongly as
    over-coverage. ``G = 1`` for exactly calibrated intervals.
    """
    p = np.asarray(levels, dtype=float)
    xi = np.asarray(observed, dtype=float)
    if p.ndim != 1 or p.shape != xi.shape or p.size < 2 or np.any(np.diff(p) <= 0):
        raise ValueError("levels must be strictly increasing and match observed")
    # NumPy >= 2.0 has trapezoid; trapz was removed in 2.4.
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # type: ignore[attr-defined]
    weight = np.where(xi >= p, 1.0, 0.0) * 3.0 - 2.0
    return float(1.0 - integrate(weight * (xi - p), p))


def score_quantiles(
    forest: QuantileRegressionForest,
    x_control: Array,
    z_control: Array,
    *,
    levels: Array | None = None,
) -> QuantileScores:
    """Quantile forecasts, interval membership and pinball loss for control data.

    A value ``z`` counts as covered when ``lower < z <= upper``. ``levels`` must be
    multiples of 0.01 so that the quantile levels ``(1-p)/2`` and ``(1+p)/2`` share
    one grid of multiples of 0.005.
    """
    grid = np.linspace(0.0, 1.0, 101) if levels is None else _as_probabilities(levels)
    if not np.allclose(grid * 100.0, np.round(grid * 100.0), atol=1e-9) or np.any(np.diff(grid) <= 0):
        raise ValueError("levels must be strictly increasing multiples of 0.01")
    truth = np.asarray(z_control, dtype=float)
    if truth.ndim != 1 or not np.all(np.isfinite(truth)):
        raise ValueError("z_control must be a finite 1-D array")
    taus = np.unique(np.round(np.concatenate([(1.0 - grid) / 2.0, (1.0 + grid) / 2.0]), 12))
    quantiles = forest.predict_quantiles(x_control, taus)
    if quantiles.shape[0] != truth.size:
        raise ValueError("x_control and z_control must have the same length")
    low = np.searchsorted(taus, np.round((1.0 - grid) / 2.0, 12))
    high = np.searchsorted(taus, np.round((1.0 + grid) / 2.0, 12))
    inside = (truth[:, None] > quantiles[:, low]) & (truth[:, None] <= quantiles[:, high])
    interior = (taus > 0.0) & (taus < 1.0)
    residual = truth[:, None] - quantiles[:, interior]
    pinball = np.mean(residual * (taus[interior] - (residual < 0.0)), axis=1)
    return QuantileScores(levels=grid, taus=taus, quantiles=quantiles, inside=inside, pinball=pinball)


def accuracy_plot(
    forest: QuantileRegressionForest,
    x_control: Array,
    z_control: Array,
    *,
    levels: Array | None = None,
) -> AccuracyPlot:
    """Fraction of independent control values inside symmetric ``p`` intervals.

    Observed fractions above ``p`` indicate overestimated uncertainty, below ``p``
    underestimated uncertainty.
    """
    scores = score_quantiles(forest, x_control, z_control, levels=levels)
    observed = scores.inside.mean(axis=0)
    return AccuracyPlot(levels=scores.levels, observed=observed, g_statistic=g_statistic(scores.levels, observed))
