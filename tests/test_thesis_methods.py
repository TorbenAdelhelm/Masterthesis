"""Tests for the methods added for the thesis outline: Sobol from PCE, plume
length, nested LHS, pooled QRF quantiles and the pixel-wise QRF."""
from __future__ import annotations

import json
import numpy as np
import pytest

from subsurface_uq.pce import PolynomialChaosRegressor, pce_sobol_indices, sobol_from_coefficients
from subsurface_uq.sampling.lhs import is_latin_hypercube, nested_latin_hypercube
from subsurface_uq.statistics.plume import (
    PlumeLength, plume_length_along_streamline, plume_length_connected)

pytest.importorskip("sklearn")
from subsurface_uq.statistics import QuantileRegressionForest  # noqa: E402
from subsurface_uq.statistics.pixel_qrf import (  # noqa: E402
    PixelGrid, PixelQRF, empirical_quantile_maps, reference_map)


# ---------------------------------------------------------------- Sobol
def test_sobol_matches_analytic_shares():
    # Y = 2 psi_1(x1) + 1 psi_1(x2) + 1 psi_1(x1) psi_1(x2); variance 4 + 1 + 1.
    alpha = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    s = sobol_from_coefficients(alpha, np.array([5.0, 2.0, 1.0, 1.0]))
    assert s.variance == pytest.approx(6.0)
    np.testing.assert_allclose(s.first_order, [4 / 6, 1 / 6])
    np.testing.assert_allclose(s.total, [5 / 6, 2 / 6])
    assert s.interaction_share == pytest.approx(1 / 6)
    assert s.ranking().tolist() == [0, 1]


def test_sobol_from_fitted_hermite_pce():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 3))
    y = 3.0 * x[:, 0] + 0.5 * x[:, 1] ** 2  # x3 inactive
    model = PolynomialChaosRegressor(dimension=3, degree=2, basis_family="hermite").fit(x, y)
    s = pce_sobol_indices(model)
    # Var = 9 + 0.25 * Var(x^2) = 9 + 0.5
    assert s.variance == pytest.approx(9.5, rel=1e-6)
    assert s.total[2] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(s.first_order[:2], [9 / 9.5, 0.5 / 9.5], rtol=1e-6)


# ---------------------------------------------------------------- plume length
def _plume_field(length_cells, background=10.0):
    t = np.full((60, 20), background)
    t[10:10 + length_cells, 9:12] = background + np.linspace(3.0, 1.2, length_cells)[:, None]
    return t


def test_connected_plume_length_downstream():
    t = _plume_field(30)
    length = plume_length_connected(t, (10, 10), background=10.0, threshold=1.0,
                                    cell_size_m=5.0, flow_direction=(1.0, 0.0))
    assert length == pytest.approx(29 * 5.0)
    # region not touching the well is ignored
    t[50:55, 0:3] = 20.0
    assert plume_length_connected(t, (10, 10), background=10.0, threshold=1.0, cell_size_m=5.0,
                                  flow_direction=(1.0, 0.0)) == pytest.approx(29 * 5.0)
    assert plume_length_connected(np.full((10, 10), 10.0), (5, 5), background=10.0,
                                  threshold=1.0, cell_size_m=5.0) == 0.0


def test_streamline_plume_length_interpolates_crossing():
    t = np.full((40, 5), 10.0)
    t[:, 2] = 10.0 + np.maximum(0.0, 3.0 - 0.1 * np.arange(40))  # warming 3 - 0.1 r
    path = np.stack([np.arange(40.0), np.full(40, 2.0)], axis=1)
    # warming = 1 at r = 20 cells
    length = plume_length_along_streamline(t, path, background=10.0, threshold=1.0, cell_size_m=5.0)
    assert length == pytest.approx(100.0)
    qoi = PlumeLength(injection=(0, 2), background=10.0, threshold=1.0, cell_size_m=5.0, streamline=path)
    np.testing.assert_allclose(qoi.evaluate_batch(np.stack([t, t])), [100.0, 100.0])


# ---------------------------------------------------------------- nested LHS
def test_nested_lhs_prefixes_are_latin_hypercubes():
    u = nested_latin_hypercube(8, 64, 5, seed=3)
    assert u.shape == (64, 5) and np.all((u >= 0) & (u < 1))
    for n in (8, 16, 32, 64):
        assert is_latin_hypercube(u[:n])
    with pytest.raises(ValueError):
        nested_latin_hypercube(8, 40, 2, seed=0)


# ---------------------------------------------------------------- pooled QRF
def test_pooled_quantiles_recover_mixture():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, (4000, 1))
    y = np.where(x[:, 0] < 0.5, 0.0, 10.0) + rng.normal(0, 0.1, 4000)
    forest = QuantileRegressionForest(n_estimators=50, random_state=0).fit(x, y)
    xq = np.array([[0.2], [0.8], [0.2], [0.8]])
    groups = np.array([0, 0, 1, 1])
    q = forest.predict_pooled_quantiles(xq, groups, [0.25, 0.75])
    assert q.shape == (2, 2)
    assert q[0, 0] == pytest.approx(0.0, abs=0.5) and q[0, 1] == pytest.approx(10.0, abs=0.5)
    p = forest.predict_pooled_exceedance(xq, groups, 5.0)
    np.testing.assert_allclose(p, [0.5, 0.5], atol=0.02)


def _toy_ensemble(n, rng):
    """Input 30x20 log10 k; output = input grid; warming grows with k near the pump."""
    grid = PixelGrid(window=(5, 25, 4, 16), pump=(5, 10), output_origin=(0, 0))
    lk = rng.normal(-3.0, 0.3, (n, 30, 20))
    rows = np.arange(30)[:, None]
    base = 10.0 + 2.0 * np.exp(-np.abs(np.arange(20)[None, :] - 10) / 2.0) * np.exp(-(rows - 5).clip(0) / 15.0)
    t = base[None] + 1.5 * (lk[:, 5:6, 10:11] + 3.0) * (base[None] - 10.0)
    return grid, lk, t


def test_pixel_qrf_marginal_quantiles_close_to_truth():
    rng = np.random.default_rng(2)
    grid, lk, t = _toy_ensemble(600, rng)
    windows = grid.output_window(t)
    train, pool, truth = slice(0, 60), slice(60, 260), slice(60, 600)
    ref = reference_map(windows[train])
    model = PixelQRF(grid, pixels_per_run=120, n_estimators=60, random_state=0).fit(lk[train], windows[train], ref)
    taus = [0.05, 0.5, 0.95]
    q = model.marginal_quantile_maps(lk[pool][:80], taus, pixel_chunk=40)
    assert q.shape == (3, *grid.shape)
    true_q = empirical_quantile_maps(windows[truth], taus)
    scale = true_q[2] - true_q[0]
    assert np.sqrt(np.mean((q - true_q) ** 2)) < 0.25 * scale.max()
    cond = model.conditional_quantile_maps(lk[0], taus)
    assert np.all(cond[0] <= cond[2] + 1e-12)
    p = model.marginal_exceedance_map(lk[pool][:40], 10.5, pixel_chunk=40)
    assert p.shape == grid.shape and np.all((p >= 0) & (p <= 1 + 1e-9))
    assert p[0, 6] > p[-1, 0]


# ---------------------------------------------------------------- thesis layer
def test_thesis_registry_and_cli(capsys, tmp_path):
    from subsurface_uq.pce import PolynomialChaosRegressor
    from subsurface_uq.thesis import EXPERIMENTS
    from subsurface_uq.thesis.cli import main

    assert sorted(EXPERIMENTS) == ["E1", "E2", "E3", "E4", "E5"]
    assert main(["list"]) == 0
    assert "E4" in capsys.readouterr().out
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 2))
    model = PolynomialChaosRegressor(dimension=2, degree=2, basis_family="hermite").fit(x, 2 * x[:, 0] + x[:, 1])
    path = tmp_path / "pce.npz"
    np.savez(path, multi_indices=model.multi_indices_, coefficients=model.coefficients_)
    assert main(["run", "E2", str(path), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "sobol.json").exists()


def _write_toy_ensemble(folder, n, rng):
    grid, lk, t = _toy_ensemble(n, rng)
    (folder / "ensemble").mkdir(parents=True)
    for i in range(n):
        np.savez(folder / "ensemble" / f"{i:04d}.npz", log10k=lk[i].astype(np.float32), T=t[i])
    return grid


def test_e4_pixel_qrf_runs_end_to_end_on_a_toy_ensemble(tmp_path):
    from subsurface_uq.thesis import e4_pixel_qrf

    grid = _write_toy_ensemble(tmp_path / "ens", 60, np.random.default_rng(5))
    out = tmp_path / "e4"
    window = [str(v) for v in grid.window]
    code = e4_pixel_qrf.main([
        "--ensemble", str(tmp_path / "ens"), "--out", str(out), "--budgets", "10", "--repetitions", "1",
        "--n-truth", "30", "--mixture-fields", "8", "--taus", "0.1", "0.5", "0.9", "--threshold", "0.5",
        "--background", "10.0", "--pixels-per-run", "60", "--n-estimators", "10", "--pixel-chunk", "40",
        "--window", *window, "--pump", *map(str, grid.pump), "--output-origin", "0", "0", "--threads", "1"])
    assert code == 0
    result = json.loads((out / "results.json").read_text(encoding="utf-8"))
    methods = {row["method"] for row in result["summary"]}
    assert methods == {"empirical", "qrf"}
    # The toy plume starts at the --pump cell and runs down the rows, so its
    # length must be positive; with the module default pump it would be 0.
    assert result["plume_length_truth_m"]["q50"] > 0.0
    assert (tmp_path / "e4.zip").is_file()
    # Noise floor of the truth and the scalar plume-length QRF (E5).
    noise = result["truth_noise"]["values"]
    assert noise["q0.5|plume"] >= 0.0 and "plume_length_q0.9|abs" in noise
    plume = {(r["method"], r["statistic"]) for r in result["plume_length_summary"]}
    assert ("qrf", "plume_length_q0.5") in plume and ("empirical", "plume_length_q0.9") in plume
    assert (out / "plume_length_vs_runs.png").is_file() and (out / "plume_length_metrics.csv").is_file()
    # Conditional calibration on held-out runs.
    cal = {r["method"]: r for r in result["calibration"]["rows"]}
    assert set(cal) == {"empirical", "qrf"}
    for row in cal.values():
        assert 0.0 <= row["coverage_50"] <= row["coverage_90"] <= 1.0 and row["crps_C"] >= 0.0
    assert cal["empirical"]["crps_skill_vs_empirical"] == 0.0
    assert (out / "pit_histogram.png").is_file() and (out / "calibration_metrics.csv").is_file()


def test_e4_rejects_too_few_mixture_fields(tmp_path):
    from subsurface_uq.thesis import e4_pixel_qrf

    _write_toy_ensemble(tmp_path / "ens", 40, np.random.default_rng(6))
    with pytest.raises(SystemExit, match="mixture-fields"):
        e4_pixel_qrf.main(["--ensemble", str(tmp_path / "ens"), "--out", str(tmp_path / "e4"), "--budgets", "10",
                           "--n-truth", "25", "--mixture-fields", "8", "--window", "5", "25", "4", "16",
                           "--pump", "5", "10", "--output-origin", "0", "0"])


def test_e2_thesis_config_matches_the_e4_input_law():
    from pathlib import Path

    from subsurface_uq.rq1.config import load_rq1_config
    from subsurface_uq.thesis import EXPERIMENTS

    assert "configs/rq1.thesis.yaml" in EXPERIMENTS["E2"].command
    config = load_rq1_config(Path(__file__).resolve().parents[1] / "configs" / "rq1.thesis.yaml")
    assert config.covariance_model == "gaussian"
    assert config.mean_log10_k == pytest.approx(-9.634508325645072)
    assert config.std_log10_k == pytest.approx(0.5197386150718087)
    assert config.prepared_pki_dir is None
    assert config.scenario["shape"] == (576, 544)
    assert config.scenario["operating_conditions"]["pump_cells_rc"] == [[278, 272], [298, 272]]
    # Same boreholes as the default E4 ensemble design.
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "qrf_5080"))
    try:
        import workflow

        design = workflow.InputEnsemble(argparse.Namespace(
            prior=None, kernel=None, scales=None, log10k_mean=None, log10k_sd=None, log10k_bounds=None, no_bounds=False,
            boreholes=4, boreholes_file=None, borehole_seed=1, borehole_region=[188, 388, 172, 372],
            borehole_spacing=150.0, truth_seed=None, borehole_cells=None, threads=1)).design
    finally:
        sys.path.pop(0)
        for name in ("workflow", "domain_study", "run"):
            sys.modules.pop(name, None)
    assert [list(o[:2]) for o in config.observations] == design["cells_rc"]
    np.testing.assert_allclose(np.log10([o[2] for o in config.observations]), design["log10k"], rtol=1e-12)


def test_rq1_builds_a_prescribed_scenario_without_prepared_inputs(monkeypatch):
    from pathlib import Path

    import subsurface_uq.rq1.workflow as rq1_workflow
    from subsurface_uq.rq1.config import load_rq1_config

    config = load_rq1_config(Path(__file__).resolve().parents[1] / "configs" / "rq1.thesis.yaml")
    calls = {}

    def fake_fixed(conditions, shape, spacing, device):
        calls["fixed"] = (conditions["pump_cells_rc"], shape, spacing)
        return "fixed"

    monkeypatch.setattr(rq1_workflow, "prescribed_fixed_fields", fake_fixed)
    monkeypatch.setattr(rq1_workflow, "load_standard_release25_model", lambda folder, repo, role, device: role)
    monkeypatch.setattr(rq1_workflow, "Release25RuntimeAdapter", lambda *a, **k: ("adapter", a, k))
    adapter, fixed, shape = rq1_workflow._build_release25(config)
    assert shape == (576, 544) and fixed == "fixed"
    assert adapter[1][:2] == ("cnn1", "cnn2")
    assert calls["fixed"] == ([[278, 272], [298, 272]], (576, 544), 5.0)
    assert "scenario" in config.to_dict()


def test_e2_pce_runs_from_the_thesis_config_and_feeds_sobol(tmp_path, monkeypatch):
    from pathlib import Path

    import subsurface_uq.experiments.release25_gaussian_pce as pce_cli
    import subsurface_uq.rq1.workflow as rq1_workflow
    from subsurface_uq.thesis import e2_sobol

    class FakeSurrogate:
        def __init__(self, adapter, fixed, device="cpu"):
            pass

        def predict_temperature(self, k):
            return 10.6 + 0.5 * (np.log10(k)[166:-166, 166:-166] + 9.6)

        def predict_temperature_batch(self, batch):
            return np.stack([self.predict_temperature(k) for k in batch])

    monkeypatch.setattr(rq1_workflow, "_build_release25", lambda config: ("adapter", "fixed", (576, 544)))
    monkeypatch.setattr(pce_cli, "Release25Surrogate", FakeSurrogate)
    monkeypatch.setattr(pce_cli, "configure_release25_streamlines", lambda *a, **k: None)
    config = Path(__file__).resolve().parents[1] / "configs" / "rq1.thesis.yaml"
    output = tmp_path / "pce"
    assert pce_cli.main(["--config", str(config), "--n-modes", "6", "--degree", "2", "--n-train", "30",
                         "--n-validation", "4", "--output", str(output)]) == 0
    saved = sorted(tmp_path.glob("pce*.npz"))
    assert saved, list(tmp_path.iterdir())
    with np.load(saved[0]) as data:
        # 6 KL modes minus 4 exact boreholes leave 2 posterior coordinates.
        assert data["multi_indices"].shape == (6, 2)
    assert e2_sobol.main([str(saved[0]), "--out", str(tmp_path / "sobol")]) == 0
    with pytest.raises(SystemExit):  # fewer modes than exact boreholes
        pce_cli.main(["--config", str(config), "--n-modes", "3", "--n-train", "50", "--n-validation", "2",
                      "--output", str(output)])
    with pytest.raises(SystemExit):
        pce_cli.main(["--config", str(config), "--qoi", "receptor:9", "--n-train", "5", "--n-validation", "2",
                      "--output", str(output)])


def test_quantile_forecast_scores_are_calibrated_for_the_true_law_and_score_crps():
    from scipy.stats import norm

    from subsurface_uq.statistics.calibration import quantile_forecast_scores

    rng = np.random.default_rng(11)
    levels = np.round(np.arange(1, 100) / 100.0, 2)
    y = rng.standard_normal(4000)
    true_q = np.tile(norm.ppf(levels), (len(y), 1))
    sc = quantile_forecast_scores(levels, true_q, y)
    assert abs(sc["covered_0.5"].mean() - 0.5) < 0.03 and abs(sc["covered_0.9"].mean() - 0.9) < 0.02
    hist = np.histogram(sc["pit"], bins=10, range=(0, 1))[0] / len(y)
    assert np.all(np.abs(hist - 0.1) < 0.025)
    exact = 1 / np.sqrt(np.pi)  # mean CRPS of N(0,1) forecasts for N(0,1) outcomes
    assert abs(sc["crps"].mean() - exact) < 0.03
    wide = quantile_forecast_scores(levels, 3 * true_q, y)
    assert wide["covered_0.5"].mean() > 0.8 and wide["crps"].mean() > sc["crps"].mean()
    with pytest.raises(ValueError):
        quantile_forecast_scores([0.1, 0.9], true_q[:, :2], y)


def test_e2_variants_summarize_spread_and_rank_a_noisier_ensemble_higher(tmp_path):
    from subsurface_uq.thesis import e2_variants

    rng = np.random.default_rng(8)
    grid = _write_toy_ensemble(tmp_path / "calm", 30, rng)
    calm_files = sorted((tmp_path / "calm" / "ensemble").glob("*.npz"))
    (tmp_path / "wild" / "ensemble").mkdir(parents=True)
    for i, f in enumerate(calm_files):  # same fields, extra output noise
        with np.load(f) as d:
            t = d["T"] + rng.normal(0.0, 0.5, d["T"].shape)
            np.savez(tmp_path / "wild" / "ensemble" / f.name, log10k=d["log10k"], T=t)
    out = tmp_path / "variants"
    args = ["--out", str(out), "--threshold", "0.5", "--background", "10.0", "--window", *map(str, grid.window),
            "--pump", *map(str, grid.pump), "--output-origin", "0", "0", "--borehole-region", "0", "10", "0", "10"]
    code = e2_variants.main(
        ["--ensemble", f"calm={tmp_path / 'calm'}", "--ensemble", f"wild={tmp_path / 'wild'}", *args]
    )
    assert code == 0
    rows = {r["variant"]: r for r in json.loads((out / "variants.json").read_text(encoding="utf-8"))["variants"]}
    assert rows["wild"]["output_sd_mean_C"] > rows["calm"]["output_sd_mean_C"]
    assert rows["calm"]["input_sd_log10k_region"] == pytest.approx(rows["wild"]["input_sd_log10k_region"])
    assert rows["calm"]["plume_length_q50_m"] > 0.0
    assert (out / "variants_summary.png").is_file() and (out / "variants_sd_maps.png").is_file()
    with pytest.raises(SystemExit):
        e2_variants.main(["--ensemble", "nolabel", *args])
