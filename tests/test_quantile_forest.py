import numpy as np
import pytest

pytest.importorskip("sklearn")

from subsurface_uq.statistics.quantile_forest import (
    QuantileRegressionForest,
    accuracy_plot,
    g_statistic,
    score_quantiles,
)


def _heteroscedastic(rng, n):
    x = rng.uniform(size=(n, 2))
    y = 10.0 * x[:, 0] + rng.normal(scale=0.2 + 2.0 * x[:, 1])
    return x, y


def test_quantiles_are_monotone_and_inside_training_range():
    rng = np.random.default_rng(0)
    x, y = _heteroscedastic(rng, 300)
    forest = QuantileRegressionForest(n_estimators=60, random_state=0).fit(x, y)

    q = forest.predict_quantiles(x[:20], [0.05, 0.25, 0.5, 0.75, 0.95])

    assert np.all(np.diff(q, axis=1) >= 0.0)
    assert q.min() >= y.min() and q.max() <= y.max()


def test_interval_widens_where_noise_is_larger():
    rng = np.random.default_rng(1)
    x, y = _heteroscedastic(rng, 1500)
    forest = QuantileRegressionForest(n_estimators=100, random_state=1).fit(x, y)

    quiet = np.column_stack([np.full(50, 0.5), np.full(50, 0.05)])
    noisy = np.column_stack([np.full(50, 0.5), np.full(50, 0.95)])
    width = lambda pts: np.subtract(*forest.predict_interval(pts)[::-1]).mean()

    assert width(noisy) > 3.0 * width(quiet)


def test_accuracy_plot_is_close_to_nominal_on_held_out_data():
    rng = np.random.default_rng(2)
    x, y = _heteroscedastic(rng, 2500)
    forest = QuantileRegressionForest(n_estimators=100, random_state=2).fit(x[:2000], y[:2000])

    result = accuracy_plot(forest, x[2000:], y[2000:], levels=np.linspace(0.0, 1.0, 21))

    assert abs(result.observed[np.searchsorted(result.levels, 0.9)] - 0.9) < 0.07
    assert result.g_statistic > 0.9


def test_g_statistic_is_one_for_exact_calibration_and_penalizes_undercoverage():
    p = np.linspace(0.0, 1.0, 101)
    assert g_statistic(p, p) == pytest.approx(1.0)
    over = g_statistic(p, np.minimum(1.0, p + 0.1))
    under = g_statistic(p, np.maximum(0.0, p - 0.1))
    assert under < over < 1.0


def test_invalid_inputs_are_rejected():
    forest = QuantileRegressionForest(n_estimators=5)
    with pytest.raises(ValueError, match="fit must be called"):
        forest.predict_mean(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        forest.fit(np.array([[np.nan, 0.0]]), np.array([1.0]))
    forest.fit(np.random.default_rng(0).normal(size=(30, 2)), np.arange(30.0))
    with pytest.raises(ValueError, match=r"within \[0,1\]"):
        forest.predict_quantiles(np.zeros((1, 2)), [1.2])
    with pytest.raises(ValueError, match="expected 2 features"):
        forest.predict_mean(np.zeros((1, 3)))


def test_sparse_weights_match_the_textbook_definition():
    rng = np.random.default_rng(4)
    x, y = _heteroscedastic(rng, 200)
    forest = QuantileRegressionForest(n_estimators=25, min_samples_leaf=4, random_state=4).fit(x, y)
    query = x[:15] + 0.01
    # w_i(x) = (1/T) sum_t 1{leaf_t(x_i) = leaf_t(x)} / |leaf_t(x)| with all observations in each leaf
    train, test = forest._forest.apply(x), forest._forest.apply(query)
    weights = np.zeros((query.shape[0], y.size))
    for tree in range(train.shape[1]):
        same = test[:, tree, None] == train[None, :, tree]
        weights += same / same.sum(axis=1, keepdims=True)
    weights /= train.shape[1]
    order = np.argsort(y, kind="stable")
    cdf = np.cumsum(weights[:, order], axis=1)
    levels = np.array([0.05, 0.3, 0.5, 0.9, 1.0])
    expected = np.stack([y[order][np.argmax(row[:, None] >= levels - 1e-12, axis=0)] for row in cdf])

    np.testing.assert_allclose(forest.predict_quantiles(query, levels), expected)
    np.testing.assert_allclose(forest.predict_mean(query), weights @ y)


def test_scores_expose_interval_limits_and_a_proper_loss():
    rng = np.random.default_rng(5)
    x, y = _heteroscedastic(rng, 1200)
    forest = QuantileRegressionForest(n_estimators=60, random_state=5).fit(x[:900], y[:900])
    scores = score_quantiles(forest, x[900:], y[900:])
    lower, upper = scores.limits(0.9)

    np.testing.assert_allclose(scores.inside[:, 90], (y[900:] > lower) & (y[900:] <= upper))
    assert np.all(scores.pinball >= 0.0)
    # a forest that sees the covariates beats one that sees only noise features
    blind = QuantileRegressionForest(n_estimators=60, random_state=5).fit(rng.normal(size=(900, 2)), y[:900])
    assert scores.pinball.mean() < score_quantiles(blind, rng.normal(size=(300, 2)), y[900:]).pinball.mean()
    with pytest.raises(ValueError, match="multiples of 0.01"):
        score_quantiles(forest, x[900:], y[900:], levels=np.array([0.0, 0.123, 1.0]))


def test_row_exceedance_matches_pooled_exceedance_and_takes_row_thresholds():
    rng = np.random.default_rng(3)
    x, y = _heteroscedastic(rng, 400)
    forest = QuantileRegressionForest(n_estimators=40, random_state=3, chunk_size=7).fit(x, y)
    query = x[:25]
    single = forest.predict_pooled_exceedance(query, np.arange(25), 4.0)
    np.testing.assert_allclose(forest.predict_exceedance(query, 4.0), single, atol=1e-12)
    limits = np.linspace(0.0, 9.0, 25)
    expected = [forest.predict_exceedance(query[i : i + 1], limits[i])[0] for i in range(25)]
    np.testing.assert_allclose(forest.predict_exceedance(query, limits), expected, atol=1e-12)
    assert np.all((forest.predict_exceedance(query, limits) >= 0) & (forest.predict_exceedance(query, limits) <= 1))
