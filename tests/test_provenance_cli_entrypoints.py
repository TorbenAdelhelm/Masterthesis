from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig


def _run_module_help(module: str) -> str:
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_historical_reconstruction_module_help_is_invokable():
    output = _run_module_help(
        "subsurface_uq.experiments.legacy.historical_realistic_reconstruction"
    )
    assert "--dataset-root" in output
    assert "--parent-hydraulic-conductivity-tif" in output
    assert "--require-exact-parent-checksum" in output
    assert "--output-dir" in output


def test_moved_reference_study_module_help_is_invokable():
    output = _run_module_help("subsurface_uq.experiments.legacy.reference_field_permeability")
    assert "--help" in output or "usage" in output.lower()


def test_parent_measurement_audit_module_help_is_invokable():
    output = _run_module_help("subsurface_uq.experiments.legacy.parent_measurement_audit")
    assert "--parent-hydraulic-conductivity-tif" in output
    assert "--measurements" in output
    assert "--output-dir" in output


def test_legacy_studies_have_no_console_scripts():
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert "experiments.legacy." not in pyproject
    assert 'subsurface-uq-thesis = "subsurface_uq.thesis.cli:main"' in pyproject


def test_installed_provenance_console_scripts_resolve_and_show_help():
    for command in (
        "subsurface-uq-thesis",
        "subsurface-uq-release25-rq1",
        "subsurface-uq-controlled-fields",
        "subsurface-uq-release25-gaussian-pce",
    ):
        # Invoking a venv's Python directly need not activate that venv on PATH.
        # Check its own console scripts so a global installation cannot mask a missing one.
        scripts = sysconfig.get_path("scripts")
        executable = shutil.which(command, path=scripts)
        assert executable is not None, f"missing installed console script in {scripts}: {command}"
        result = subprocess.run(
            [executable, "--help"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout.lower()
