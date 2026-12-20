import numpy as np
import pytest

from subsurface_uq.visualization.fan_chart import (
    fan_quantiles,
    plot_budget_fan_chart,
    plot_receptor_fan_chart,
)
from subsurface_uq.visualization.rq1 import plot_rq1_qoi_distributions


def test_fan_quantiles_are_nested_and_match_numpy():
    rng = np.random.default_rng(0)
    samples = rng.normal(size=(400, 3)) * [1.0, 2.0, 0.5]
    q = fan_quantiles(samples, (0.9, 0.5))
    assert np.all(q["low_0.9"] <= q["low_0.5"]) and np.all(q["low_0.5"] <= q["median"])
    assert np.all(q["median"] <= q["high_0.5"]) and np.all(q["high_0.5"] <= q["high_0.9"])
    np.testing.assert_allclose(q["high_0.9"], np.quantile(samples, 0.95, axis=0))
    with pytest.raises(ValueError):
        fan_quantiles(samples, (1.0,))
    with pytest.raises(ValueError):
        fan_quantiles(samples[:1])


def test_fan_charts_are_written(tmp_path):
    rng = np.random.default_rng(1)
    samples = 10.0 + rng.gamma(2.0, size=(200, 3))
    path = plot_receptor_fan_chart(
        samples, ["a", "b", "c"], tmp_path / "fan.png", positions=[300.0, 100.0, 200.0], threshold=12.0
    )
    assert path.stat().st_size > 0
    assert plot_budget_fan_chart(samples[:, 0], [10, 50, 200], tmp_path / "budget.png").stat().st_size > 0
    with pytest.raises(ValueError):
        plot_receptor_fan_chart(samples, ["a", "b"], tmp_path / "bad.png")
    with pytest.raises(ValueError):
        plot_budget_fan_chart(samples[:, 0], [1, 500], tmp_path / "bad.png")


def test_rq1_qoi_figures_include_the_receptor_fan_chart(tmp_path):
    rng = np.random.default_rng(2)
    saved = plot_rq1_qoi_distributions(
        mean_anomaly=None,
        receptor_values=10.0 + rng.normal(size=(30, 2)),
        receptor_indices=[(1, 2), (3, 4)],
        directory=tmp_path,
        title_prefix="A",
    )
    assert saved["receptor_fan_chart"].name == "receptor_fan_chart.png"
    assert saved["receptor_fan_chart"].exists()
