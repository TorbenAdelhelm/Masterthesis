"""The weight-free end-to-end example runs and writes its results."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_quickstart_runs_end_to_end(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("quickstart_run", ROOT / "examples" / "quickstart" / "run.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "quickstart_run", module)  # dataclasses look the module up
    spec.loader.exec_module(module)
    assert module.main(["--n", "40", "--out", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["realizations"] == 40
    assert summary["plume_length_m"]["q95"] >= summary["plume_length_m"]["q05"] > 0.0
    assert (tmp_path / "maps.png").is_file() and (tmp_path / "plume_length.png").is_file()
