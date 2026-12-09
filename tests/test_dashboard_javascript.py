"""Run dashboard checks against the current scripts and a generated scan result."""
from pathlib import Path
import shutil
import subprocess

import pytest

from test_localized_scan import setup_case
from subsurface_uq.experiments import localized_scan as scan

NODE = shutil.which("node")
SCRIPTS = sorted((Path(__file__).parent / "js").glob("test_*.js"))


@pytest.mark.skipif(NODE is None, reason="dashboard checks require Node.js")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_dashboard_javascript(script, tmp_path):
    cmd = [NODE, str(script)]
    if script.name == "test_localized_scan.js":
        plan, system, readings, sample, predict, *_ = setup_case()
        result, products, coords = scan.run_scan(plan, system, readings, sample, predict, tmp_path)
        result = scan.write_products(tmp_path, result, products, coords)
        # The CLI adds source verification after run_scan. Simulate that step
        # for the analytical fixture without requiring real model weights.
        result["model_source_verification"] = {"status": "matched", "fixture": True}
        fixture = tmp_path / "scan_result.json"
        scan.atomic_json(fixture, result)
        cmd.append(str(fixture))
    subprocess.run(cmd, check=True, timeout=60)
