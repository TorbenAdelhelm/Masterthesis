"""End-to-end checks of the held-out quantile-forest workflow on a synthetic case."""
from hashlib import sha256
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from subsurface_uq.experiments.legacy.quantile_forest_uq import main, run, split_ids


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _make_case(root, n=240, seed=3):
    rng = np.random.default_rng(seed)
    study = root / "study"
    case = study / "case-a"
    case.mkdir(parents=True)
    (study / "manifest.json").write_text(json.dumps(
        {"configuration": {"shape": [32, 32], "cell_size_m": 10.0, "reference_id": "synthetic"}}))
    previews = rng.normal(size=(n, 8, 8))
    signal = previews[:, :4, :4].mean(axis=(1, 2))
    # heteroscedastic regional mean: spread grows with the second patch group
    noise = rng.normal(size=n) * (0.02 + 0.05 * (previews[:, 4:, 4:].mean(axis=(1, 2)) > 0))
    fields = (10.6 + 0.4 * signal + noise)[:, None, None] + 0.01 * rng.normal(size=(n, 16, 16))
    np.save(case / "temperature_ensemble.npy", fields)
    np.save(case / "log_permeability_previews.npy", previews)
    records = [dict(sample_index=i, input_preview_sha256=sha256(
        np.ascontiguousarray(previews[i]).view(np.uint8)).hexdigest()) for i in range(n)]
    (case / "prediction_records.json").write_text(json.dumps(records))
    names = ["temperature_ensemble.npy", "log_permeability_previews.npy", "prediction_records.json"]
    (case / "result_files.json").write_text(json.dumps({k: _digest(case / k) for k in names}))
    return study


def test_workflow_writes_verified_outputs_with_disjoint_split(tmp_path):
    study = _make_case(tmp_path)
    before = {p.name: _digest(p) for p in (study / "case-a").iterdir()}
    result = run(study, "case-a", tmp_path / "out", n_estimators=60, seed=5, threads=1)

    assert {p.name: _digest(p) for p in (study / "case-a").iterdir()} == before
    assert set(result["fit_ids"]).isdisjoint(result["control_ids"])
    assert len(result["fit_ids"]) + len(result["control_ids"]) == result["n"]
    metrics = result["metrics"]
    assert 0.8 < metrics["observed_fraction_in_interval"] <= 1.0
    assert metrics["g_statistic"] > 0.8
    assert metrics["rmse"] < metrics["control_target_sd"]
    assert result["model_evaluations"] == 0

    out = tmp_path / "out"
    ledger = json.loads((out / "result_files.json").read_text())
    assert {"results.json", "control_predictions.csv", "accuracy_plot.csv", "figures/accuracy_plot.png"} <= set(ledger)
    assert all(_digest(out / name) == value for name, value in ledger.items())


def test_workflow_is_deterministic_for_a_fixed_seed(tmp_path):
    study = _make_case(tmp_path)
    a = run(study, "case-a", tmp_path / "a", n_estimators=40, seed=9, threads=1)
    b = run(study, "case-a", tmp_path / "b", n_estimators=40, seed=9, threads=1)
    assert a["metrics"] == b["metrics"] and a["control_ids"] == b["control_ids"]


def test_corrupted_source_and_dirty_output_are_rejected(tmp_path):
    study = _make_case(tmp_path)
    (tmp_path / "dirty").mkdir()
    (tmp_path / "dirty" / "x").write_text("x")
    with pytest.raises(FileExistsError):
        run(study, "case-a", tmp_path / "dirty", n_estimators=10, threads=1)
    with pytest.raises(ValueError, match="inside|outside"):
        run(study, "case-a", study / "case-a" / "out", n_estimators=10, threads=1)
    with (study / "case-a" / "prediction_records.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="integrity mismatch"):
        run(study, "case-a", tmp_path / "bad", n_estimators=10, threads=1)


def test_split_requires_enough_realizations_and_is_seeded():
    fit, control = split_ids(100, 0.25, seed=1)
    again = split_ids(100, 0.25, seed=1)
    assert np.array_equal(fit, again[0]) and np.array_equal(control, again[1])
    assert set(fit).isdisjoint(control) and len(fit) == 75
    with pytest.raises(ValueError, match="At least 30"):
        split_ids(40, 0.25, seed=1)
    with pytest.raises(ValueError, match=r"\(0,1\)"):
        split_ids(100, 1.0, seed=1)


def test_command_line_entry_runs(tmp_path, capsys):
    study = _make_case(tmp_path)
    main(["--study-dir", str(study), "--case", "case-a", "--output-dir", str(tmp_path / "cli"),
          "--n-estimators", "30", "--threads", "1"])
    assert "G =" in capsys.readouterr().out
    assert (tmp_path / "cli" / "results.json").is_file()
