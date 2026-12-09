import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from subsurface_uq.surrogates.bounded_streamlines import _velocity_rhs
from subsurface_uq.experiments import compare_checkpoints
from subsurface_uq.experiments.compare_checkpoints import crop_origin, paired_scores


def test_two_stage_floor_crops_share_native_cells_with_odd_footprints():
    native = np.arange(100, dtype=float).reshape(10, 10)
    outputs = {"realK": native[3:7, 3:7], "randomK": native[1:8, 1:8]}
    origins = {k: crop_origin(native.shape, a.shape) for k, a in outputs.items()}
    row = paired_scores(outputs, origins, native.shape, native)
    assert (row["row_start"], row["rows"], row["columns"]) == (3, 4, 4)
    assert row["realK_rmse_C"] == row["randomK_rmse_C"] == row["between_models_rms_C"] == 0


def test_generated_field_without_solver_label_only_reports_model_distance():
    outputs = {"realK": np.zeros((2, 2)), "randomK": np.ones((2, 2))}
    result = paired_scores(outputs, {k: (0, 0) for k in outputs}, (2, 2))
    assert result["between_models_rms_C"] == 1
    assert not any("rmse" in key or "mae" in key for key in result)
    with pytest.raises(ValueError, match="Invalid native-grid crop"):
        crop_origin((2, 2), (3, 3))


def test_three_models_share_one_label_footprint():
    label = np.arange(64, dtype=float).reshape(8, 8)
    predictions = {"realK": label[2:6, 2:6], "randomK": label[1:7, 1:7] + 2,
                   "ddunet5081": label + 3}
    starts = {key: crop_origin(label.shape, a.shape) for key, a in predictions.items()}
    scores = paired_scores(predictions, starts, label.shape, label)
    assert scores["rows"] == scores["columns"] == 4
    assert scores["realK_rmse_C"] == 0
    assert scores["randomK_rmse_C"] == scores["between_models_rms_C"] == 2
    assert scores["ddunet5081_rmse_C"] == scores["realK_vs_ddunet5081_rms_C"] == 3
    assert scores["randomK_vs_ddunet5081_rms_C"] == 1


def test_example_receptors_and_roi_identify_the_same_native_cells():
    configs = Path(__file__).resolve().parents[1] / "configs"
    physical = []
    for name, output in [("frozen_temperature.by_reference.auto.example.yaml", 1028),
                         ("frozen_temperature.random_k.by_reference.yaml", 2227),
                         ("frozen_temperature.ddunet5081.yaml", 2560)]:
        qoi = yaml.safe_load((configs / name).read_text())["qoi"]
        row, col = crop_origin((2560, 2560), (output, output))
        physical.append(([(r+row, c+col) for r, c in qoi["receptors"]],
                         (np.array(qoi["mean_anomaly_roi"]) + [row, row, col, col]).tolist()))
    assert physical[0] == physical[1] == physical[2]


@pytest.mark.parametrize("has_label", [False, True])
def test_5082_5081_pair_scores_only_selected_models(has_label):
    target = np.arange(64, dtype=float).reshape(8, 8)
    predictions = {"realK": target[2:6, 2:6] + 1, "ddunet5081": target + 3}
    origins = {"realK": (2, 2), "ddunet5081": (0, 0)}
    scores = paired_scores(predictions, origins, target.shape, target if has_label else None)
    assert scores["between_models_rms_C"] == 2
    assert scores["rows"] == scores["columns"] == 4
    assert not any("randomK" in key for key in scores)
    if has_label:
        assert scores["realK_rmse_C"] == 1
        assert scores["ddunet5081_rmse_C"] == 3
    else:
        assert not any("rmse" in key or "mae" in key for key in scores)

def test_active_comparison_uses_only_5082_and_5080_on_same_draw(tmp_path, monkeypatch):
    fields = np.full((2, 6, 6), 2e-10)
    fields[1] *= 2
    source = tmp_path / "draws.npy"
    np.save(source, fields)
    calls = []

    def load(config, **kwargs):
        calls.append((config.name, kwargs))
        size = 2 if config.name == "frozen_temperature.by_reference.auto.example.yaml" else 4

        def predict(field):
            np.testing.assert_array_equal(field, fields[1])
            return np.full((size, size), 10 + size)

        return SimpleNamespace(
            metadata={"release25": {"random_k": size == 4}}, normalization_bounds={"cnn1": (1e-11, 5e-9)},
            input_shape=(6, 6), predict_temperature=predict,
            surrogate=SimpleNamespace(adapter=SimpleNamespace(last_velocity_shape=(4, 4))),
        )

    monkeypatch.setattr(compare_checkpoints, "load_frozen_temperature_model", load)
    args = SimpleNamespace(root=tmp_path, scenario="historical", run="RUN_4", fields=source,
                           labels=None, indices=[1], threads=1)
    compare_checkpoints.compare(args, tmp_path)
    assert [name for name, _ in calls] == [
        "frozen_temperature.by_reference.auto.example.yaml", "frozen_temperature.random_k.by_reference.yaml"
    ]
    assert calls[0][1] == calls[1][1]
    assert "scenario_random_k" not in calls[0][1]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["darus_releases"] == {"realK": "5082", "randomK": "5080"}
    assert set(manifest["models"]) == {"realK", "randomK"}
    assert manifest["models"]["realK"]["velocity_order_row_column"] == ["X", "Y"]
    assert manifest["models"]["randomK"]["velocity_order_row_column"] == ["Y", "X"]
    with (tmp_path / "scores.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["primary_pair"] == "5082-5080"
    assert float(row["between_models_rms_C"]) == 2
    assert not any("rmse" in name or "5081" in name for name in row)

def test_native_velocity_components_follow_the_same_row_pressure_gradient():
    configs = Path(__file__).resolve().parents[1] / "configs"
    grid = np.arange(4)
    for name, xy in [("realK", (10., 1.)), ("randomK", (1., 10.))]:
        config = yaml.safe_load((configs / compare_checkpoints.CONFIGS[name]).read_text())
        vx, vy = (np.full((4, 4), speed) for speed in xy)
        rhs = _velocity_rhs(grid, grid, vx, vy, random_k_data=config["release25"]["random_k"])
        np.testing.assert_allclose(rhs(0., np.array([1., 1.])), [10., 1.])
