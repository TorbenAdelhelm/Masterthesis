"""Borehole effect over several hidden fields: known Gaussian law, and the study driver."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from subsurface_uq.thesis.conditioning_effect import QOIS, compare

ROOT = Path(__file__).resolve().parents[1]


def _cases(explained, n_fields, rng, bias=0.0):
    """Y = b + e with Var(b) = explained and Var(Y) = 1: conditioning on b removes that share."""
    b = rng.normal(0.0, np.sqrt(explained), n_fields)
    return {
        s: {q: bias + b[s] + rng.normal(0, np.sqrt(1 - explained), 400) for q in QOIS} for s in range(n_fields)
    }


def test_compare_recovers_a_known_variance_split():
    rng = np.random.default_rng(1)
    base = {q: rng.normal(size=4000) for q in QOIS}
    result = compare({"near": _cases(0.75, 40, rng), "moved": _cases(0.36, 40, rng)}, base)
    rows = {(r["layout"], r["qoi"]): r for r in result["layout_summary"]}
    for layout, share in (("near", 0.75), ("moved", 0.36)):
        row = rows[layout, "max_dT_C"]
        assert row["explained_share"] == pytest.approx(share, abs=0.04)
        assert row["sd_ratio_mean"] == pytest.approx(np.sqrt(1 - share), abs=0.03)
        assert abs(row["mean_check_z"]) < 3
    ratio = next(r for r in result["paired"] if r["qoi"] == "max_dT_C" and r["statistic"] == "SD ratio")
    assert ratio["comparison"] == "moved - near" and ratio["lo"] < 0.3 < ratio["hi"]


def test_mean_check_flags_fields_from_another_prior_and_seeds_must_match():
    rng = np.random.default_rng(2)
    base = {q: rng.normal(size=2000) for q in QOIS}
    result = compare({"near": _cases(0.5, 20, rng, bias=1.5)}, base)
    assert all(r["mean_check_z"] > 3 for r in result["layout_summary"])
    a, b = _cases(0.5, 4, rng), _cases(0.5, 5, rng)
    with pytest.raises(ValueError, match="same hidden fields"):
        compare({"near": a, "moved": b}, base)


def test_study_runs_both_layouts_on_the_same_hidden_fields(tmp_path, monkeypatch):
    import subsurface_uq.surrogates.frozen_temperature as frozen
    import subsurface_uq.surrogates.release25_runtime as runtime

    class Model:
        metadata = {"model": "stand-in"}

        def predict_temperature(self, k):
            return 10.6 + np.clip(np.log10(k)[166:-166, 166:-166] + 10.6, 0, None)

    monkeypatch.syspath_prepend(str(ROOT / "examples" / "qrf_5080"))
    study = importlib.import_module("conditioning_study")
    try:
        monkeypatch.setattr(frozen, "load_frozen_temperature_model", lambda *a, **k: Model())
        monkeypatch.setattr(runtime, "_checkpoint", lambda folder: folder)
        for name, value in {
            "sha256": lambda path: "0" * 64,
            "write_model_yaml": lambda args, out: out / "model.yaml",
            "check_assets": lambda args: None,
            "validate_ensemble": lambda args, out: None,
        }.items():
            monkeypatch.setattr(study.workflow, name, value)
        base = tmp_path / "base"
        study.workflow.main(["--stage", "ensemble", "--n", "4", "--unconditional", "--out", str(base)])
        out = tmp_path / "study"
        options = ["--baseline", str(base), "--out", str(out), "--n", "2", "--truth-seeds", "1", "2", "3"]
        study.main(options)
        assert (out / "conditioning_effect.zip").is_file()

        def boreholes(layout, seed):
            return json.loads((out / f"{layout}_truth{seed:02d}/ensemble/boreholes.json").read_text(encoding="utf-8"))

        # Hidden field 1 with 'near' is the default design; moving changes the first borehole only.
        default = study.workflow.InputEnsemble(
            __import__("argparse").Namespace(
                prior=None, kernel=None, scales=None, log10k_mean=None, log10k_sd=None, log10k_bounds=None,
                no_bounds=False, boreholes=4, boreholes_file=None, borehole_seed=1, truth_seed=None,
                borehole_cells=None, borehole_region=[188, 388, 172, 372], borehole_spacing=150.0, threads=1,
            )  # fmt: skip
        ).design
        near, moved = boreholes("near", 1), boreholes("moved", 1)
        assert near["cells_rc"] == default["cells_rc"] and near["log10k"] == default["log10k"]
        assert moved["cells_rc"][1:] == near["cells_rc"][1:] and moved["log10k"][1:] == near["log10k"][1:]
        assert moved["cells_rc"][0] == [282, 324] and boreholes("near", 2)["log10k"] != near["log10k"]
        with pytest.raises(SystemExit, match="not an unconditional"):
            study.main(["--baseline", str(out / "near_truth01"), "--out", str(out), "--stage", "report"])
    finally:
        for name in ("conditioning_study", "workflow", "domain_study", "run"):
            sys.modules.pop(name, None)


def test_study_script_passes_the_prior_on_and_checks_the_baseline(tmp_path, monkeypatch):
    import argparse
    import json
    import sys
    from pathlib import Path

    import pytest

    from subsurface_uq.sampling.prior import PermeabilityPrior

    root = Path(__file__).resolve().parents[1]
    prior_file = root / "configs/priors/training_5080.yaml"
    monkeypatch.syspath_prepend(str(root / "examples" / "qrf_5080"))
    try:
        import conditioning_study as study

        args = argparse.Namespace(
            n=2, prior=prior_file, moved_cell=[282, 324], asset_root=Path("."), device="cpu", threads=1,
            out=tmp_path, release25_repo=None, cnn1_dir=None, cnn2_dir=None)
        argv = study.case_arguments(args, "moved", 3)
        assert argv[argv.index("--prior") + 1] == str(prior_file)
        prior = PermeabilityPrior.from_yaml(prior_file)
        (tmp_path / "ensemble").mkdir()
        (tmp_path / "ensemble" / "meta.json").write_text(json.dumps(dict(
            kernel=prior.kernel, scales_m=prior.scales_m, mu=prior.mean_log10, sd=prior.sd_log10,
            bounds=prior.bounds_m2, step3_grid=study.workflow.STEP3_GRID)))
        study.check_baseline(tmp_path, prior_file)
        with pytest.raises(SystemExit, match="default prior"):
            study.check_baseline(tmp_path)
    finally:
        for name in ("conditioning_study", "workflow", "domain_study", "run", "flow_diagnostics"):
            sys.modules.pop(name, None)
