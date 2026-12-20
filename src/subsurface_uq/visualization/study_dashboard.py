"""Read-only postprocessing of completed studies into an offline QoI browser.

No model is loaded. Original result files and their integrity ledgers are never
rewritten. The new browser and exports live in a separate sibling directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

import numpy as np
from scipy.stats import beta, binom, binomtest, t

VERSION = 3


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def dashboard_html(payload, *, source_manifest_sha256=None):
    if source_manifest_sha256 is not None:
        payload = {**payload, "session_source_manifest_sha256": source_manifest_sha256}
    template = Path(__file__).with_name("study_dashboard.html").read_text(encoding="utf8")
    template = template.replace(
        "__WIZARD_STYLE__", Path(__file__).with_name("study_wizard.css").read_text(encoding="utf8")
    )
    template = template.replace(
        "__REGION_STYLE__", Path(__file__).with_name("study_region.css").read_text(encoding="utf8")
    )
    template = template.replace(
        "__EXPLORER_STYLE__", Path(__file__).with_name("study_explorer.css").read_text(encoding="utf8")
    )
    template = template.replace(
        "__DESIGN_STYLE__", Path(__file__).with_name("study_design.css").read_text(encoding="utf8")
    )
    for marker, name in [
        ("__JOINT_SCRIPT__", "study_joint.js"),
        ("__REGION_SCRIPT__", "study_region.js"),
        ("__LAB_SCRIPT__", "study_distribution.js"),
        ("__WIZARD_SCRIPT__", "study_wizard.js"),
        ("__EXPLORER_SCRIPT__", "study_explorer.js"),
    ]:
        script = Path(__file__).with_name(name).read_text(encoding="utf8")
        if name == "study_explorer.js":
            for extra in [
                "study_quantiles.js",
                "study_scan.js",
                "study_workspace.js",
                "study_sessions.js",
                "study_design.js",
            ]:
                script += "\n" + Path(__file__).with_name(extra).read_text(encoding="utf8")
        template = template.replace(marker, script)
    return template.replace(
        "__STUDY_DATA__",
        json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c"),
    )


def refresh_dashboard(output):
    """Refresh UI resources while preserving verified numerical reductions."""
    output = Path(output).resolve()
    marker = output / "viewer_manifest.json"
    proof = json.loads(marker.read_text(encoding="utf8"))
    if digest(output / "analysis.json") != proof["output_sha256"]["analysis.json"]:
        raise ValueError("Saved browser analysis failed its checksum check")
    payload = json.loads((output / "analysis.json").read_text(encoding="utf8"))
    (output / "index.html").write_text(
        dashboard_html(payload, source_manifest_sha256=proof["source_manifest_sha256"]), encoding="utf8"
    )
    proof.update(
        template_sha256=digest(Path(__file__).with_name("study_dashboard.html")),
        joint_script_sha256=digest(Path(__file__).with_name("study_joint.js")),
        region_script_sha256=digest(Path(__file__).with_name("study_region.js")),
        region_style_sha256=digest(Path(__file__).with_name("study_region.css")),
        distribution_script_sha256=digest(Path(__file__).with_name("study_distribution.js")),
        wizard_script_sha256=digest(Path(__file__).with_name("study_wizard.js")),
        wizard_style_sha256=digest(Path(__file__).with_name("study_wizard.css")),
        explorer_script_sha256=digest(Path(__file__).with_name("study_explorer.js")),
        quantile_script_sha256=digest(Path(__file__).with_name("study_quantiles.js")),
        scan_script_sha256=digest(Path(__file__).with_name("study_scan.js")),
        workspace_script_sha256=digest(Path(__file__).with_name("study_workspace.js")),
        session_script_sha256=digest(Path(__file__).with_name("study_sessions.js")),
        design_script_sha256=digest(Path(__file__).with_name("study_design.js")),
        design_style_sha256=digest(Path(__file__).with_name("study_design.css")),
        explorer_style_sha256=digest(Path(__file__).with_name("study_explorer.css")),
        ui_renderer_sha256=digest(Path(__file__)),
    )
    proof["output_sha256"]["index.html"] = digest(output / "index.html")
    marker.write_text(json.dumps(proof, indent=2), encoding="utf8")
    return output / "index.html"


def inside(root, relative):
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError(f"Non-relative study artifact: {relative}")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Artifact escapes study directory: {relative}")
    return path


def quantile_interval(values, probability, confidence=0.95):
    """Conservative order-statistic MC interval for a population quantile.

    If H~Binomial(N,p), [X_(l),X_(u)] covers the quantile when l<=H<u.
    l=0/u=N+1 denote open infinite endpoints, represented by None in JSON.
    Coverage is exact for continuous laws and conservative for atoms.
    """
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    alpha = (1 - confidence) / 2
    lo = int(binom.ppf(alpha, n, probability))
    hi = int(binom.ppf(1 - alpha, n, probability)) + 1
    return [float(x[lo - 1]) if lo else None, float(x[hi - 1]) if hi <= n else None]


def moments(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("QoI samples must be a finite vector with at least two draws")
    constant = bool(np.all(x == x[0]))
    mean = float(x[0] if constant else x.mean())
    sd = 0.0 if constant else float(x.std(ddof=1))
    sem = sd / math.sqrt(len(x))
    half = float(t.ppf(0.975, len(x) - 1)) * sem
    q05, median, q95 = np.quantile(x, [0.05, 0.5, 0.95])
    return dict(
        n=len(x),
        mean=mean,
        sd=sd,
        sem=sem,
        mean_ci95=[mean - half, mean + half],
        q05=float(q05),
        median=float(median),
        q95=float(q95),
        width90=float(q95 - q05),
        minimum=float(x.min()),
        maximum=float(x.max()),
    )


def empirical_tail_mean(values, probability=0.95, *, upper=True):
    """Integral of the empirical quantile function over a tail of exact mass.

    Fractional boundary weights avoid changing tail mass when N*(1-p) is not
    an integer; ties require no arbitrary event definition.
    """
    x = np.sort(np.asarray(values, dtype=float))
    if not 0 < probability < 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Tail probability and finite samples are required")
    if upper:
        x = x[::-1]
    mass = len(x) * (1 - probability)
    weights = np.clip(mass - np.arange(len(x)), 0.0, 1.0)
    return float(np.dot(weights, x) / mass)


def probability_intervals(n, comparisons=1):
    """Two-sided exact intervals, Bonferroni adjusted for a fixed case set."""
    k = np.arange(n + 1)
    alpha = 0.05 / comparisons
    low = np.zeros(n + 1)
    high = np.ones(n + 1)
    low[1:] = beta.ppf(alpha / 2, k[1:], n - k[1:] + 1)
    high[:-1] = beta.ppf(1 - alpha / 2, k[:-1] + 1, n - k[:-1])
    return np.column_stack([low, high]).tolist()


def scalar_analysis(values, truth, checkpoints):
    x = np.asarray(values, dtype=float)
    result = moments(x)
    ordered = np.sort(x)
    weights = 2 * np.arange(1, len(x) + 1) - len(x) - 1
    result.update(
        truth=float(truth),
        bias_to_truth=result["mean"] - float(truth),
        crps=float(np.abs(x - truth).mean() - np.dot(weights, ordered - ordered[0]) / len(x) ** 2),
        upper_tail_mean95=empirical_tail_mean(x),
        lower_tail_mean05=empirical_tail_mean(x, upper=False),
        tail_mass_samples=0.05 * len(x),
        quantile_ci95={str(p): quantile_interval(x, p) for p in [0.05, 0.5, 0.95]},
    )
    budgets = sorted({n for n in [10, 25, 50, 100, 150, 200, 250, 350, 400, len(x), *checkpoints] if 2 <= n <= len(x)})
    result["prefixes"] = [dict(budget=n, **moments(x[:n])) for n in budgets]
    halves = [moments(part) for part in np.array_split(x, 2)] if len(x) >= 4 else []
    result["halves"] = halves
    if halves:
        error = math.hypot(halves[0]["sem"], halves[1]["sem"])
        result["half_mean_difference"] = halves[0]["mean"] - halves[1]["mean"]
        result["half_difference_mcse"] = error
    return result


def qoi_metadata(names, background, receptors, roi):
    result = []
    for name in names:
        value = dict(id=name, label=name, unit="°C", scale=1.0, kind="temperature")
        match = re.fullmatch(r"receptor_(\d+)", name)
        if match:
            index = int(match[1]) - 1
            value.update(
                label=f"Receptor {index + 1}",
                kind="receptor",
                location=receptors[index] if index < len(receptors) else None,
                definition="Temperature at a fixed output-grid cell.",
            )
        elif name == "mean_temperature_anomaly":
            value.update(
                label="Regional mean warming",
                kind="warming",
                definition="Mean temperature minus background in the fixed region.",
                roi=roi,
            )
        elif name == "roi_maximum_anomaly_C":
            value.update(
                label="Regional maximum warming",
                kind="warming",
                definition="Maximum temperature minus background in the fixed region.",
                roi=roi,
            )
        elif match := re.fullmatch(r"warming_area_gt_(.+)C_m2", name):
            threshold = float(match[1])
            value.update(
                label=f"Warming area > {threshold:g} °C",
                kind="area",
                threshold=threshold,
                unit="km²" if threshold < 1 else "m²",
                scale=1e-6 if threshold < 1 else 1.0,
                definition="Area of all strictly exceeding cells in the valid output crop.",
            )
        result.append(value)
    return result


def joint_receptor_risk(receptor_values, risk, background):
    """Union/intersection at the declared receptors, preserving native precision."""
    if background is None:
        return []
    x = np.asarray(receptor_values)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        return []
    delta = x - np.asarray(background, dtype=x.dtype)
    result = []
    for entry in risk["thresholds"]:
        threshold = np.asarray(entry["threshold_C"], dtype=x.dtype)
        if risk["comparison"] not in {">", ">="}:
            raise ValueError("Unknown recorded risk threshold convention")
        mask = delta > threshold if risk["comparison"] == ">" else delta >= threshold
        checkpoint = next(c for c in entry["checkpoints"] if c["n_samples"] == len(x))
        for name, record in checkpoint["receptors"].items():
            j = int(name.removeprefix("receptor_")) - 1
            if j < 0 or j >= x.shape[1]:
                raise ValueError("Recorded receptor index is outside the native risk array")
            if int(mask[:, j].sum()) != record["exceedance_count"]:
                raise ValueError("Saved native receptor draws disagree with recorded exceedance counts")
        row = {"threshold_C": entry["threshold_C"]}
        for name, event in [("any_receptor", mask.any(axis=1)), ("all_receptors", mask.all(axis=1))]:
            count = int(event.sum())
            ci = binomtest(count, len(x)).proportion_ci(method="exact")
            row[name] = dict(
                count=len(x),
                exceedance_count=count,
                probability=count / len(x),
                probability_ci95=[float(ci.low), float(ci.high)],
            )
        result.append(row)
    return result


def _relative_url(path, output):
    return quote(Path(os.path.relpath(path, output)).as_posix(), safe="/")


def spatial_risk_summary(directory, case, cell_size_m, verify):
    """Reduce native risk maps, never display-sized previews or independent pixels."""
    result = []
    for entry in case["risk"]["thresholds"]:
        paths = [directory / "risk" / entry[k] for k in ["probability_map", "expected_excess_map"]]
        if not all(p.is_file() for p in paths):
            continue
        for path in paths:
            verify(path)
        probability, excess = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
        if (
            probability.shape != excess.shape
            or probability.ndim != 2
            or not np.isfinite(probability).all()
            or not np.isfinite(excess).all()
        ):
            raise ValueError("Invalid native spatial risk maps")
        if np.any((probability < 0) | (probability > 1)) or np.any(excess < 0):
            raise ValueError("Native risk map outside its physical range")
        cell_area = cell_size_m**2
        result.append(
            dict(
                threshold_C=entry["threshold_C"],
                domain_area_m2=probability.size * cell_area,
                expected_area_m2=float(np.sum(probability, dtype=np.float64) * cell_area),
                mean_positive_excess_C=float(np.mean(excess, dtype=np.float64)),
                integrated_positive_excess_C_m2=float(np.sum(excess, dtype=np.float64) * cell_area),
                probability_footprint_m2={
                    str(p): int(np.count_nonzero(probability >= p)) * cell_area for p in [0.05, 0.5, 0.95]
                },
                uncertain_footprint_m2=int(np.count_nonzero((probability > 0) & (probability < 1))) * cell_area,
            )
        )
    return result


def _map_products(cases, source, output, size, background, verify):
    """Create higher-detail display maps from saved native statistical products."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps

    specs = [
        ("temperature_mean.npy", "mean", "Mean warming", "°C", True),
        ("temperature_std.npy", "sd", "Temperature SD", "°C", False),
        ("temperature_q05.npy", "q05", "5th percentile warming", "°C", True),
        ("temperature_q50.npy", "q50", "Median warming", "°C", True),
        ("temperature_q95.npy", "q95", "95th percentile warming", "°C", True),
        ("temperature_width90.npy", "width", "Central 90% width", "°C", False),
    ]
    first_risk = cases[0]["risk"]["thresholds"]
    for i, entry in enumerate(first_risk):
        threshold = entry["threshold_C"]
        specs += [
            (f"risk/{entry['probability_map']}", f"prob{i}", f"P(warming > {threshold:g} °C)", "probability", False),
            (
                f"risk/{entry['expected_excess_map']}",
                f"excess{i}",
                f"Expected excess above {threshold:g} °C",
                "°C",
                False,
            ),
        ]
    target = output / "maps"
    target.mkdir(exist_ok=True)
    descriptors = []
    for filename, key, label, unit, subtract in specs:
        arrays = []
        limits = [math.inf, -math.inf]
        for case in cases:
            path = inside(source, case["directory"]) / filename
            verify(path)
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            if a.ndim != 2 or not np.isfinite(a).all():
                raise ValueError(f"Invalid native statistical map: {path.name}")
            offset = background if subtract and background is not None else 0.0
            limits = [min(limits[0], float(a.min()) - offset), max(limits[1], float(a.max()) - offset)]
            indices = [np.linspace(0, d - 1, min(size, d)).astype(int) for d in a.shape]
            arrays.append((np.asarray(a[np.ix_(*indices)], dtype=float) - offset, a.shape))
            del a
        if key.startswith("prob"):
            limits = [0.0, 1.0]
        if limits[0] == limits[1]:
            limits[1] = limits[0] + 1e-8
        actual_label = label if not subtract or background is not None else label.replace("warming", "temperature")
        descriptors.append(
            dict(
                id=key,
                label=actual_label,
                unit=unit,
                limits=limits,
                palette=[matplotlib.colors.to_hex(colormaps["viridis"](v)) for v in np.linspace(0, 1, 17)],
            )
        )
        for case, (a, shape) in zip(cases, arrays, strict=False):
            name = f"{case['id']}-{key}.png"
            plt.imsave(target / name, a[::-1], cmap="viridis", vmin=limits[0], vmax=limits[1])
            case.setdefault("maps", {})[key] = {
                "url": "maps/" + name,
                "shape": list(shape),
                "display_shape": list(a.shape),
                "native_url": _relative_url(inside(source, case["directory"]) / filename, output),
            }
    return descriptors


def build_dashboard(
    study_dir,
    output_dir=None,
    *,
    map_size=384,
    verify_full=False,
    decision_criteria=None,
    decision_views=True,
    chunk_samples=8,
):
    source = Path(study_dir).resolve()
    output = Path(output_dir).resolve() if output_dir else source.with_name(source.name + "_browser")
    if output == source or output in source.parents or output.is_relative_to(source):
        raise ValueError("Write the browser to a separate directory outside the frozen study")
    marker = output / "viewer_manifest.json"
    if output.exists() and any(output.iterdir()) and not marker.is_file():
        raise ValueError("Output is not an existing generated study-browser directory")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("The study must have a complete manifest before exporting its browser")
    if marker.is_file() and json.loads(marker.read_text())["study_id"] != manifest["study_id"]:
        raise ValueError("Browser output belongs to another study")
    cfg = manifest["configuration"]
    expected = manifest.get("planned_cases")
    html_path = source / "ensemble_browser.html"
    html = html_path.read_text(encoding="utf-8")
    match = re.search(r"const\s+study\s*=\s*", html)
    if not match:
        raise ValueError("Existing spatial-browser data not found")
    original, _ = json.JSONDecoder().raw_decode(html, match.end())
    if expected is not None and len(original["cases"]) != expected:
        raise ValueError("Incomplete case inventory in original spatial browser")
    output.mkdir(parents=True, exist_ok=True)
    checked = {}
    ledgers = {}
    for record in source.rglob("*files.json"):
        value = json.loads(record.read_text(encoding="utf-8"))
        if isinstance(value, dict) and all(
            isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in value.values()
        ):
            for name, checksum in value.items():
                path = inside(record.parent, name)
                if path in ledgers and ledgers[path] != checksum:
                    raise ValueError("Conflicting recorded checksums")
                ledgers[path] = checksum
    for name, checksum in manifest.get("report_sha256", {}).items():
        ledgers[inside(source, name)] = checksum

    def verify(path):
        path = Path(path).resolve()
        if path in checked:
            return
        if not path.is_file():
            raise ValueError(f"Missing study artifact: {path.relative_to(source)}")
        if path not in ledgers:
            raise ValueError(f"No recorded checksum for {path.relative_to(source)}")
        actual = digest(path)
        if actual != ledgers[path]:
            raise ValueError(f"Checksum mismatch for {path.relative_to(source)}")
        checked[path] = actual

    verify(html_path)
    if verify_full:
        for path in ledgers:
            verify(path)
    model = manifest.get("model", {})
    background = model.get("release25", {}).get("background_temperature")
    if background is None:
        background = model.get("background_temperature")
    geometry = model.get("qoi", {})
    cases = []
    qois = None
    for index, old in enumerate(original["cases"]):
        directory = inside(source, old["native_arrays"])
        for name in ["summary.json", "qoi_samples.npy", "risk.json", "prediction_records.json"]:
            verify(directory / name)
        summary = json.loads((directory / "summary.json").read_text())
        risk = json.loads((directory / "risk.json").read_text())
        records = json.loads((directory / "prediction_records.json").read_text())
        values = np.load(directory / "qoi_samples.npy", allow_pickle=False)
        names = summary["qoi_names"]
        n = cfg["n_samples"]
        if (
            values.shape != (n, len(names))
            or len(records) != n
            or summary["n_samples"] != n
            or not np.isfinite(values).all()
        ):
            raise ValueError("Incomplete or invalid scalar ensemble")
        if qois is None:
            qois = qoi_metadata(names, background, geometry.get("receptors", []), geometry.get("mean_anomaly_roi"))
        if names != [q["id"] for q in qois]:
            raise ValueError("Cases have inconsistent QoI definitions")
        profile = summary["scenario"]
        family = cfg["scenarios"][profile]["covariance"]["family"]
        case = dict(
            id=f"c{index:02d}",
            profile=profile,
            family=family,
            trial=summary["trial"],
            design=summary["design"],
            observations=summary["n_measurements"],
            directory=directory.relative_to(source).as_posix(),
            n=n,
            samples={q: values[:, j].tolist() for j, q in enumerate(names)},
            statistics={
                q: scalar_analysis(values[:, j], summary["qoi_truth"][q], cfg["sample_budgets"])
                for j, q in enumerate(names)
            },
            risk=risk,
            field_statistics=summary["field_statistics"],
            mean_field_truth_rmse_C=summary["mean_field_truth_rmse_C"],
            field_convergence=summary["field_convergence"],
            images={},
            native_views={},
        )
        native_risk = directory / "risk/risk_samples.npz"
        if native_risk.is_file():
            verify(native_risk)
            with np.load(native_risk, allow_pickle=False) as samples:
                receptors = np.asarray(samples["receptor_temperature_C"])
                receptor_names = [q["id"] for q in qois if q["kind"] == "receptor"]
                if receptors.shape != (n, len(receptor_names)):
                    raise ValueError("Incomplete native receptor-risk sample inventory")
                case["joint_risk"] = joint_receptor_risk(receptors, risk, background)
                case["decision_receptors"] = {}
                for j, name in enumerate(receptor_names):
                    if not np.array_equal(receptors[:, j], case["samples"][name]):
                        raise ValueError("Native receptors disagree with scalar draws")
                    case["decision_receptors"][name] = dict(
                        temperature=receptors[:, j].tolist(),
                        warming=(receptors[:, j] - np.asarray(background, dtype=receptors.dtype)).tolist()
                        if background is not None
                        else None,
                        dtype=str(receptors.dtype),
                    )
                if "area_m2" in samples and "thresholds_C" in samples:
                    area = np.asarray(samples["area_m2"])
                    thresholds = np.asarray(samples["thresholds_C"])
                    if area.shape != (n, len(thresholds)) or not np.isfinite(area).all() or np.any(area < 0):
                        raise ValueError("Invalid native area sample inventory")
                    case["crop_risk"] = []
                    for j, threshold in enumerate(thresholds):
                        q = next(
                            (q for q in qois if q.get("threshold") == float(threshold) and q["kind"] == "area"), None
                        )
                        if q and not np.array_equal(area[:, j], case["samples"][q["id"]]):
                            raise ValueError("Native areas disagree with scalar draws")
                        count = int(np.count_nonzero(area[:, j] > 0))
                        interval = binomtest(count, n).proportion_ci(method="exact")
                        case["crop_risk"].append(
                            dict(
                                threshold_C=float(threshold),
                                exceedance_count=count,
                                count=n,
                                probability=count / n,
                                probability_ci95=[float(interval.low), float(interval.high)],
                            )
                        )
        case["spatial_risk"] = spatial_risk_summary(directory, case, cfg["cell_size_m"], verify)
        for spatial in case["spatial_risk"]:
            q = next((q for q in qois if q.get("threshold") == spatial["threshold_C"] and q["kind"] == "area"), None)
            if q and not np.isclose(
                spatial["expected_area_m2"], case["statistics"][q["id"]]["mean"], rtol=1e-6, atol=0.01
            ):
                raise ValueError("Native probability map and mean warming area disagree")
        for role, name in old["images"].items():
            path = inside(source, "browser/" + name)
            verify(path)
            case["images"][role] = _relative_url(path, output)
        for sample, views in old.get("native_views", {}).items():
            case["native_views"][sample] = {}
            for role, name in views.items():
                path = inside(source, "browser/" + name)
                verify(path)
                case["native_views"][sample][role] = _relative_url(path, output)
        cases.append(case)
    identities = {(c["profile"], c["trial"], c["design"], c["observations"]) for c in cases}
    if len(identities) != len(cases):
        raise ValueError("Duplicate information states in the browser case inventory")
    if all(k in cfg for k in ["measurement_counts", "coverage_scenarios", "n_designs"]):
        required = set()
        for profile in cfg["scenarios"]:
            for trial in range(cfg["n_truths"]):
                required.add((profile, trial, "prior", 0))
                required.update(
                    (profile, trial, f"{layout}-{i:03d}", n)
                    for layout in cfg["coverage_scenarios"]
                    for i in range(cfg["n_designs"])
                    for n in cfg["measurement_counts"]
                    if n > 0
                )
        if identities != required:
            raise ValueError("Browser case identities do not match the configured study matrix")
    # Paired means use within-index differences, including their covariance.
    contrasts = []
    for index, a in enumerate(cases):
        for b in cases[index + 1 :]:
            if a["trial"] != b["trial"]:
                continue
            same_design = a["design"] == b["design"]
            counts = (
                a["profile"] == b["profile"]
                and a["observations"] != b["observations"]
                and (same_design or 0 in [a["observations"], b["observations"]])
            )
            kernels = (
                bool(cfg.get("profile_pairing_group"))
                and a["profile"] != b["profile"]
                and a["observations"] == b["observations"]
                and same_design
            )
            if not (counts or kernels):
                continue
            contrasts.append(
                dict(
                    a=a["id"],
                    b=b["id"],
                    kind="counts" if counts else "kernels",
                    qois={q["id"]: moments(np.asarray(b["samples"][q["id"]]) - a["samples"][q["id"]]) for q in qois},
                )
            )
    maps = _map_products(cases, source, output, map_size, background, verify) if map_size else []
    from .decision_views import prepare_decision_views

    decision_products = (
        prepare_decision_views(
            cases,
            qois,
            source,
            output,
            background=background,
            cell_size_m=cfg["cell_size_m"],
            thresholds=cfg["risk_thresholds_C"],
            verify=verify,
            expected_hashes=ledgers,
            digest=digest,
            map_size=map_size,
            supplied=decision_criteria,
            chunk_samples=chunk_samples,
        )
        if decision_views
        else dict(enabled=False, reason="Native decision views were skipped during export.")
    )
    from .distribution_context import input_context

    context = input_context(source, cases, verify)
    payload = dict(
        input_context=context,
        schema_version=VERSION,
        study_id=manifest["study_id"],
        reference=manifest.get("reference_id", cfg.get("reference_id", "Study")),
        code_commit=manifest.get("code_commit"),
        n_samples=cfg["n_samples"],
        n_truths=cfg["n_truths"],
        model_evaluations=manifest.get("model_evaluations", manifest.get("planned_model_evaluations")),
        cell_size_m=cfg["cell_size_m"],
        input_shape=cfg["shape"],
        background=background,
        geometry=geometry,
        qois=qois,
        cases=cases,
        contrasts=contrasts,
        maps=maps,
        thresholds=cfg["risk_thresholds_C"],
        spatial=original,
        decision_views=decision_products,
        probability_intervals={
            str(m): probability_intervals(cfg["n_samples"], m) for m in range(1, 4 * len(cases) + 1)
        },
        mean_ci_critical=float(t.ppf(0.975, cfg["n_samples"] - 1)),
        original_browser_url=_relative_url(html_path, output),
        verification=dict(
            mode="all recorded artifacts" if verify_full else "loaded study artifacts and decision-cache lineage",
            checked_files=len(checked),
        ),
        methods=dict(
            mean_ci="Approximate Student-t 95% Monte Carlo interval for the conditional mean; not a predictive interval.",
            quantile_ci="95% binomial order-statistic Monte Carlo intervals; conservative with ties; null endpoints are unbounded.",
            spread="SD and empirical 5th-95th percentiles describe output variability, not Monte Carlo error.",
            risk="Recorded strict-exceedance receptor risks, including exact Clopper-Pearson intervals and original output precision.",
            pairs="Shared sample indices. Count contrasts reveal additional synthetic data; kernel contrasts change the full law and its synthetic readings.",
            decisions="User limits are exploratory scenarios, not legal standards. Exact probability bounds are Bonferroni adjusted over the displayed cases for a fixed criterion. Adaptive threshold selection has no simultaneous coverage guarantee. Kernels remain separate laws; their envelope has no posterior probability weight.",
            tails="Tail means integrate the empirical quantile function over its upper or lower 5% mass, with fractional boundary weights. At N=500 the upper tail has only 25 effective sample ranks; this is not an extreme-event guarantee.",
            limits="One hidden truth per kernel is not repeated-truth calibration. Pixels and paired kernels are not independent validation replicates. No PFLOTRAN discrepancy or geological calibration is included.",
        ),
    )
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (output / "index.html").write_text(
        dashboard_html(payload, source_manifest_sha256=digest(source / "manifest.json")), encoding="utf-8"
    )
    (output / "analysis.json").write_text(encoded, encoding="utf-8")
    with (output / "qoi_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "profile",
                "trial",
                "design",
                "observations",
                "qoi",
                "native_unit",
                "N",
                "mean",
                "sd",
                "MCSE_mean",
                "mean_MC95_low",
                "mean_MC95_high",
                "q05",
                "median",
                "q95",
                "hidden_truth",
                "mean_minus_truth",
                "CRPS",
                "upper_tail_mean95",
                "lower_tail_mean05",
                "tail_mass_samples",
            ]
        )
        for case in cases:
            for qoi in qois:
                s = case["statistics"][qoi["id"]]
                writer.writerow(
                    [
                        case["profile"],
                        case["trial"],
                        case["design"],
                        case["observations"],
                        qoi["id"],
                        "m2" if qoi["kind"] == "area" else "degC",
                        s["n"],
                        s["mean"],
                        s["sd"],
                        s["sem"],
                        *s["mean_ci95"],
                        s["q05"],
                        s["median"],
                        s["q95"],
                        s["truth"],
                        s["bias_to_truth"],
                        s["crps"],
                        s["upper_tail_mean95"],
                        s["lower_tail_mean05"],
                        s["tail_mass_samples"],
                    ]
                )
    with (output / "qoi_samples.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["profile", "trial", "design", "observations", "sample_index", *[q["id"] for q in qois]])
        for case in cases:
            for i in range(case["n"]):
                writer.writerow(
                    [
                        case["profile"],
                        case["trial"],
                        case["design"],
                        case["observations"],
                        i,
                        *[case["samples"][q["id"]][i] for q in qois],
                    ]
                )
    proof = dict(
        schema_version=VERSION,
        study_id=manifest["study_id"],
        source_manifest_sha256=digest(source / "manifest.json"),
        checked_source_files={p.relative_to(source).as_posix(): h for p, h in checked.items()},
        original_results_modified=False,
        new_model_evaluations=0,
        new_field_draws=0,
        postprocessing_runtime={"python": sys.version, "numpy": np.__version__},
        generator_sha256=digest(Path(__file__)),
        template_sha256=digest(Path(__file__).with_name("study_dashboard.html")),
        joint_script_sha256=digest(Path(__file__).with_name("study_joint.js")),
        region_script_sha256=digest(Path(__file__).with_name("study_region.js")),
        region_style_sha256=digest(Path(__file__).with_name("study_region.css")),
        distribution_script_sha256=digest(Path(__file__).with_name("study_distribution.js")),
        wizard_script_sha256=digest(Path(__file__).with_name("study_wizard.js")),
        wizard_style_sha256=digest(Path(__file__).with_name("study_wizard.css")),
        explorer_script_sha256=digest(Path(__file__).with_name("study_explorer.js")),
        session_script_sha256=digest(Path(__file__).with_name("study_sessions.js")),
        design_script_sha256=digest(Path(__file__).with_name("study_design.js")),
        design_style_sha256=digest(Path(__file__).with_name("study_design.css")),
        explorer_style_sha256=digest(Path(__file__).with_name("study_explorer.css")),
        decision_generator_sha256=digest(Path(__file__).with_name("decision_views.py")),
        output_sha256={
            p.relative_to(output).as_posix(): digest(p)
            for p in sorted(output.rglob("*"))
            if p.is_file() and p.name != "viewer_manifest.json"
        },
    )
    (output / "viewer_manifest.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--map-size", type=int, default=384, help="Statistical-map preview size; 0 skips new maps")
    parser.add_argument(
        "--verify-full", action="store_true", help="Hash every recorded artifact, including the native ensembles"
    )
    parser.add_argument(
        "--decision-criteria",
        type=Path,
        help="JSON list of fixed joint/spatial decision presets; defaults to three receptor/area presets",
    )
    parser.add_argument(
        "--skip-decision-views",
        action="store_true",
        help="Skip the native ensemble pass for joint/spatial decision products",
    )
    parser.add_argument(
        "--chunk-samples", type=int, default=8, help="Native draws processed together, limiting memory use"
    )
    args = parser.parse_args(argv)
    if args.map_size < 0 or args.map_size > 2048:
        parser.error("--map-size must be between 0 and 2048")
    if args.chunk_samples < 1:
        parser.error("--chunk-samples must be positive")
    criteria = json.loads(args.decision_criteria.read_text(encoding="utf8")) if args.decision_criteria else None
    path = build_dashboard(
        args.study_dir,
        args.output_dir,
        map_size=args.map_size,
        verify_full=args.verify_full,
        decision_criteria=criteria,
        decision_views=not args.skip_decision_views,
        chunk_samples=args.chunk_samples,
    )
    print(f"Browser: {path / 'index.html'}")


if __name__ == "__main__":
    main()
