"""Ensemble stage of examples/qrf_5080/workflow.py with a stand-in for LGCNN 5080."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def workflow(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples" / "qrf_5080"))
    module = importlib.import_module("workflow")
    yield module
    for name in ("workflow", "domain_study", "run"):
        sys.modules.pop(name, None)


class _FakeModel:
    metadata = {"model": "stand-in"}

    def predict_temperature(self, k):
        # Output grid of 5080: the input grid minus 166 cells on every side.
        return 10.6 + np.log10(k)[166:-166, 166:-166] + 9.6


def _args(tmp_path, boreholes):
    return argparse.Namespace(n=2, scales=[250.0, 250.0], seed_offset=1000, boreholes=boreholes, borehole_seed=1,
                              borehole_region=[188, 388, 172, 372], borehole_spacing=150.0, threads=1,
                              device="cpu", release25_repo=str(tmp_path), cnn1_dir=str(tmp_path),
                              cnn2_dir=str(tmp_path))


def _patch_model(monkeypatch, workflow):
    import subsurface_uq.surrogates.frozen_temperature as frozen
    import subsurface_uq.surrogates.release25_runtime as runtime
    monkeypatch.setattr(frozen, "load_frozen_temperature_model", lambda *a, **k: _FakeModel())
    monkeypatch.setattr(runtime, "_checkpoint", lambda folder: folder)
    monkeypatch.setattr(workflow, "sha256", lambda path: "0" * 64)
    monkeypatch.setattr(workflow, "write_model_yaml", lambda args, out: out / "model.yaml")


def test_conditioned_ensemble_honours_boreholes_and_writes_reference(tmp_path, monkeypatch, workflow):
    _patch_model(monkeypatch, workflow)
    workflow.run_ensemble(_args(tmp_path, 4), tmp_path)
    folder = tmp_path / "ensemble"
    design = json.loads((folder / "boreholes.json").read_text(encoding="utf-8"))
    cells = np.asarray(design["cells_rc"])
    assert len(cells) == 4
    for i in range(2):
        with np.load(folder / f"{i:04d}.npz") as d:
            np.testing.assert_allclose(d["log10k"][cells[:, 0], cells[:, 1]], design["log10k"], atol=1e-4)
    assert np.load(folder / "reference_kriging_mean_T.npy").shape == (244, 212)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["boreholes"]["cells_rc"] == design["cells_rc"]
    # Thesis 11.1: the validation stage reads the stored fields only.
    args = _args(tmp_path, 4)
    args.validation_fields = 2
    report = workflow.validate_ensemble(args, tmp_path)
    assert report["boreholes"]["status"] == "pass"
    assert report["n_fields"] == 2 and len(report["variogram"]["rows"]["empirical"]) == 100
    assert (tmp_path / "validation" / "sampling_validation.json").is_file()
    assert (tmp_path / "validation" / "sampling_validation.png").is_file()


def test_unconditioned_ensemble_matches_domain_study_and_rejects_mixing(tmp_path, monkeypatch, workflow):
    _patch_model(monkeypatch, workflow)
    workflow.run_ensemble(_args(tmp_path, 0), tmp_path)
    with np.load(tmp_path / "ensemble" / "0000.npz") as d:
        expected = np.log10(workflow.study.permeability((250.0, 250.0), 1000))
        np.testing.assert_allclose(d["log10k"], expected, atol=1e-5)
    assert not (tmp_path / "ensemble" / "boreholes.json").exists()
    with pytest.raises(ValueError, match="different ensemble"):
        workflow.run_ensemble(_args(tmp_path, 4), tmp_path)


def test_uq_report_builds_the_pdf_from_a_conditioned_ensemble(tmp_path, monkeypatch, workflow):
    from subsurface_uq.thesis import uq_report

    _patch_model(monkeypatch, workflow)
    args = _args(tmp_path, 4)
    args.n = 12
    workflow.run_ensemble(args, tmp_path)
    out = tmp_path / "report"
    assert uq_report.main(["--ensemble", str(tmp_path), "--out", str(out), "--validation-fields", "12"]) == 0
    assert (out / "uq_report.pdf").stat().st_size > 50_000 and (tmp_path / "report.zip").is_file()
    summary = json.loads((out / "qoi_summary.json").read_text(encoding="utf-8"))
    assert summary["n"] == 12 and len(summary["qois"]) == 8
    assert summary["grf_validation"]["boreholes"]["status"] == "pass"
    assert set(summary["exceedance"]) == {"P(dT>0.1)>=0.5_area_m2", "P(dT>1)>=0.5_area_m2"}
