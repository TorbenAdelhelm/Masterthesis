"""Verified, small input-law summaries for the empirical propagation explorer."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .study_dashboard import digest, inside, refresh_dashboard


def input_context(source, cases, verify):
    source = Path(source).resolve()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    cfg = manifest["configuration"]
    rows = {}
    for case in cases:
        path = inside(source, case["directory"]) / "input_summary.json"
        if not path.is_file():
            continue
        verify(path)
        summary = json.loads(path.read_text(encoding="utf8"))
        if (
            summary["scenario"] != case["profile"]
            or summary["trial"] != case["trial"]
            or summary["n_measurements"] != case["observations"]
        ):
            raise ValueError("Input summary and output distribution identify different cases")
        variance = float(summary["analytic_average_variance_log10"])
        law = cfg["scenarios"][case["profile"]]
        sigma = float(law["covariance"]["sigma_R"])
        if summary["covariance"] != law["covariance"] or summary["known_mean_log10"] != law["mean_log10_k"]:
            raise ValueError("Input summary law differs from the configured law")
        cells, values = summary["indices"], summary["observed_log10_k"]
        if (
            len(cells) != case["observations"]
            or len(values) != len(cells)
            or any(not math.isfinite(v) for v in values)
            or any(
                len(cell) != 2
                or any(
                    not isinstance(v, int) or not 0 <= v < bound for v, bound in zip(cell, cfg["shape"], strict=False)
                )
                for cell in cells
            )
        ):
            raise ValueError("Input reading count or geometry is inconsistent")
        if not math.isfinite(variance) or variance < 0 or not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("Invalid analytic input variance")
        if variance > sigma * sigma * (1 + 1e-8):
            raise ValueError("Conditional variance exceeds the declared prior variance")
        rows[case["id"]] = dict(
            average_pointwise_variance_log10=variance,
            rms_pointwise_sd_log10=math.sqrt(variance),
            prior_pointwise_variance_log10=sigma * sigma,
            remaining_prior_variance_fraction=variance / (sigma * sigma),
            observation_cells=summary["indices"],
            observation_log10_values=summary["observed_log10_k"],
        )
    return dict(
        schema_version=1,
        laws=cfg["scenarios"],
        cases=rows,
        paired_driving_modes=bool(cfg.get("profile_pairing_group")),
        field_law="Y=log10(k/m²) is Gaussian; k=10^Y. Exact synthetic readings condition this field.",
        input_spread="Spatial average of conditional pointwise Var(Y(x)|data) over the full input grid. This is not the spatial variance of one realization.",
        output_law="The empirical measure gives weight 1/N to each complete LGCNN temperature realization. A scalar QoI is a declared functional of that field.",
        comparison_scope="Within a kernel, counts reveal nested readings of one hidden truth. Across kernels, both the law and its own truth/readings change. Kernels have no probability weights.",
    )


def attach_input_context(source, viewer):
    """Enrich an existing verified browser without rebuilding temperature reductions."""
    source, viewer = Path(source).resolve(), Path(viewer).resolve()
    proof_path = viewer / "viewer_manifest.json"
    proof = json.loads(proof_path.read_text(encoding="utf8"))
    analysis_path = viewer / "analysis.json"
    if (
        digest(analysis_path) != proof["output_sha256"]["analysis.json"]
        or digest(source / "manifest.json") != proof["source_manifest_sha256"]
    ):
        raise ValueError("Original manifest or browser analysis changed")
    analysis = json.loads(analysis_path.read_text(encoding="utf8"))
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    if manifest["study_id"] != analysis["study_id"]:
        raise ValueError("Input and output study identities differ")
    checked = {}

    def verify(path):
        # Only the small input ledgers are needed; avoid scanning field archives.
        candidates = [path.parent / name for name in ("input_files.json", "files.json")]
        expected = set()
        for record in candidates:
            if record.is_file():
                value = json.loads(record.read_text(encoding="utf8"))
                if path.name in value:
                    expected.add(value[path.name])
        actual = digest(path)
        if expected != {actual}:
            raise ValueError("Input summary lacks a matching recorded checksum")
        checked[path.relative_to(source).as_posix()] = actual

    analysis["input_context"] = input_context(source, analysis["cases"], verify)
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf8"
    )
    proof["output_sha256"]["analysis.json"] = digest(analysis_path)
    proof.setdefault("checked_source_files", {}).update(checked)
    proof["input_context_generator_sha256"] = digest(Path(__file__))
    proof_path.write_text(json.dumps(proof, indent=2), encoding="utf8")
    return refresh_dashboard(viewer)
