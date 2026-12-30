"""Quantiles of area and deviation against reference fields, and their declaration."""

import numpy as np
import pytest

from subsurface_uq.statistics.reference_evaluation import (
    area_above,
    evaluate_against_references,
    pixel_quantiles,
    quantile_with_interval,
)
from subsurface_uq.thesis.evaluation import declaration, input_origin


def test_interval_covers_the_true_quantile_and_opens_when_n_is_small():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(500):
        _, lo, hi = quantile_with_interval(rng.uniform(size=200), 0.9)
        assert lo is not None and hi is not None
        hits += lo <= 0.9 < hi
    assert hits / 500 >= 0.93
    assert quantile_with_interval(np.arange(367.0), 0.99)[2] is None
    assert quantile_with_interval(np.arange(368.0), 0.99)[2] == 367.0


def test_area_is_strict_and_uses_the_reference():
    t = np.array([[[11.6, 12.0], [10.6, 13.0]]])
    assert area_above(t, 10.6, 1.0, 25.0).tolist() == [50.0]  # 11.6 is exactly the threshold
    assert area_above(t, np.full((2, 2), 11.5), 1.0, 25.0).tolist() == [25.0]


def test_tables_and_maps_against_direct_computation():
    rng = np.random.default_rng(2)
    t = 10.6 + rng.gamma(2.0, 0.8, size=(400, 40, 6))
    mean, median = t.mean(0), np.median(t, axis=0)
    result = evaluate_against_references(
        t,
        {"background": 10.6, "mean": mean, "median": median},
        background=10.6,
        threshold=1.0,
        cell_size_m=5.0,
        window=(0, 40, 0, 6),
        primary="mean",
    )
    rows = {(r["group"], r["quantity"], r["reference"], r["region"]): r for r in result["rows"]}
    area = rows["area", "area with T - reference > 1 °C", "median", "output"]
    direct = ((t - median) > 1.0).sum((1, 2)) * 25.0
    assert area["q95"] == pytest.approx(np.quantile(direct, 0.95)) and area["q95_lo"] <= area["q95"] <= area["q95_hi"]
    pooled = rows["deviation pooled", "|T - reference|", "mean", "window"]
    assert pooled["q99"] == pytest.approx(np.quantile(np.abs(t - mean), 0.99)) and pooled["q99_hi"] is None
    np.testing.assert_allclose(result["maps"]["deviation_quantiles"][2], np.quantile(t, 0.9, axis=0) - mean)
    np.testing.assert_allclose(pixel_quantiles(t, [0.5], mean)[0], np.median(np.abs(t - mean), axis=0))
    assert result["reference_gaps_C"]["median"]["max_abs_window"] == pytest.approx(np.abs(mean - median).max())
    with pytest.raises(ValueError, match="primary"):
        evaluate_against_references(
            t, {"mean": mean}, background=10.6, threshold=1.0, cell_size_m=5.0, window=(0, 4, 0, 4), primary="median"
        )


def test_no_warm_area_leaves_only_window_rows():
    t = np.full((5, 4, 4), 10.6)
    result = evaluate_against_references(
        t, {"mean": t[0]}, background=10.6, threshold=1.0, cell_size_m=5.0, window=(0, 4, 0, 4), primary="mean"
    )
    assert result["warm_area_m2"] == 0 and {r["region"] for r in result["rows"]} == {"output", "window"}


def test_declaration_names_input_origin_and_reference():
    assert input_origin(None)["mode"] == "unconditional"
    wells = dict(source="file", file="wells.csv", cells_rc=[[1, 2]], log10k=[-9.0])
    text = declaration({"boreholes": wells}, "median", has_central=False, background=10.6)
    assert text["inputs"]["mode"] == "conditional" and "wells.csv" in text["inputs"]["description"]
    assert set(text["references"]) == {"background", "mean", "median"}
    assert all(v["justification"] for v in text["references"].values())
    with pytest.raises(ValueError, match="central"):
        declaration({}, "central", has_central=False, background=10.6)
