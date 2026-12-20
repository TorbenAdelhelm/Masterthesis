"""Loopback-only study browser with asynchronous native-region calculations."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

import numpy as np
from scipy.stats import binomtest

from ..experiments import localized_scan
from . import field_quantiles as quantiles
from . import input_influence as influence
from . import spatial_explorer as explorer
from .spatial_region import (
    GridGeometry,
    normalize_criteria,
    normalize_region,
    region_analysis,
    request_key,
    write_region_maps,
)
from .study_dashboard import digest, inside


class RegionManager:
    def __init__(self, source, viewer, *, verify_native=False, spatial_cache_mb=512):
        self.source = Path(source).resolve()
        self.viewer = Path(viewer).resolve()
        if self.viewer == self.source or self.viewer.is_relative_to(self.source):
            raise ValueError("The viewer and its caches must be outside the original study")
        proof = json.loads((self.viewer / "viewer_manifest.json").read_text(encoding="utf8"))
        if (
            digest(self.viewer / "analysis.json") != proof["output_sha256"]["analysis.json"]
            or digest(self.source / "manifest.json") != proof["source_manifest_sha256"]
        ):
            raise ValueError("Viewer analysis or original manifest differs from its integrity record")
        self.study = json.loads((self.viewer / "analysis.json").read_text(encoding="utf8"))
        self.cases = {c["id"]: c for c in self.study["cases"]}
        self.grid = GridGeometry(
            tuple(self.study["input_shape"]),
            tuple(self.study["spatial"]["native_temperature_shape"]),
            float(self.study["cell_size_m"]),
        )
        self.background = float(self.study["background"])
        self.cache = self.viewer / "regions_cache"
        self.cache.mkdir(exist_ok=True)
        self.engine_hash = digest(Path(__file__).with_name("spatial_region.py"))
        self.verify_native = verify_native
        self.verified = set()
        self.jobs = {}
        self.lock = threading.Lock()
        self.hashes = {}
        for ledger in self.source.rglob("*files.json"):
            values = json.loads(ledger.read_text(encoding="utf8"))
            if isinstance(values, dict) and all(
                isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in values.values()
            ):
                for name, checksum in values.items():
                    self.hashes[inside(ledger.parent, name)] = checksum
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="region-analysis")
        self.explorer_cache = self.viewer / "explorer_cache"
        self.explorer_cache.mkdir(exist_ok=True)
        self.explorer_engine = sha256(
            (
                digest(Path(explorer.__file__))
                + digest(Path(influence.__file__))
                + digest(Path(quantiles.__file__))
                + digest(Path(__file__))
                + self.engine_hash
            ).encode()
        ).hexdigest()
        if not 64 <= spatial_cache_mb <= 8192:
            raise ValueError("Spatial cache budget must be 64–8192 MB")
        self.spatial_cache_bytes = int(spatial_cache_mb * 1024**2)

    def _trim_spatial_cache(self, protected):
        import shutil

        protected = {protected} if isinstance(protected, str) else set(protected)
        root = self.explorer_cache.resolve()
        entries = []
        for folder in root.iterdir():
            if folder.is_dir() and re.fullmatch("[0-9a-f]{64}", folder.name) and folder.resolve().parent == root:
                files = [p for p in folder.iterdir() if p.is_file()]
                entries.append((folder, sum(p.stat().st_size for p in files), folder.stat().st_mtime))
        total = sum(e[1] for e in entries)
        for folder, size, _ in sorted(entries, key=lambda e: e[2]):
            if total <= self.spatial_cache_bytes:
                break
            if folder.name in protected:
                continue
            # Only this engine's reproducible derived cache, never study arrays.
            if folder.resolve().parent != root:
                raise ValueError("Unsafe cache target")
            shutil.rmtree(folder)
            total -= size

    def _moment_paths(self, case, domain):
        root = inside(self.source, case["directory"])
        names = (
            ["temperature_mean.npy", "temperature_std.npy"]
            if domain == "output"
            else ["posterior_log10_mean.npy", "posterior_log10_std.npy"]
        )
        paths = [root / name for name in names]
        proof = []
        for path in paths:
            expected = self.hashes.get(path)
            if not expected:
                raise ValueError("Moment map lacks a recorded checksum")
            if path not in self.verified:
                if digest(path) != expected:
                    raise ValueError("Native moment map checksum mismatch")
                self.verified.add(path)
            proof.append(expected)
        return paths, proof

    def explorer_context(self, case_id, domain):
        if case_id not in self.cases or domain not in {"input", "output"}:
            raise ValueError("Unknown case or domain")
        case = self.cases[case_id]
        paths, hashes = self._moment_paths(case, domain)
        key = sha256(json.dumps([case_id, domain, hashes, self.explorer_engine]).encode()).hexdigest()
        folder = self.explorer_cache / key
        folder.mkdir(exist_ok=True)
        record = folder / "context.json"
        if not record.is_file():
            shape = self.grid.output_shape if domain == "output" else self.grid.input_shape
            stride = max(1, int(np.ceil(max(shape) / 384)))
            mean = np.asarray(np.load(paths[0], mmap_mode="r")[::stride, ::stride], dtype=float)
            variance = np.asarray(np.load(paths[1], mmap_mode="r")[::stride, ::stride], dtype=float) ** 2
            descriptors = explorer.write_products(
                folder, dict(mean=mean, variance=variance, mask=np.ones_like(mean, bool)), domain, store_native=False
            )
            info = self.study.get("input_context", {}).get("cases", {}).get(case_id, {})
            result = dict(
                domain=domain,
                shape=shape,
                bbox=[0, shape[0], 0, shape[1]],
                maps=descriptors,
                display_stride=stride,
                observed_cells=info.get("observation_cells", []) if domain == "input" else [],
                geometry=self.grid.metadata(),
                background_C=self.background,
                interpretation="Display preview of verified native saved moments. Queries use native selected cells.",
            )
            for _name, m in descriptors.items():
                m["url"] = f"/{quote(self.viewer.name)}/explorer_cache/{key}/{m['file']}"
            record.write_text(json.dumps(result), encoding="utf8")
        return json.loads(record.read_text(encoding="utf8"))

    def _quantile_case(self, case, base, request, token):
        if base["domain"] != "output":
            raise ValueError("Paired quantiles require an analyzed output region")
        root = inside(self.source, case["directory"])
        checks = {}
        for name in ["log_permeability_previews.npy", "prediction_records.json"]:
            p = root / name
            expected = self.hashes.get(p)
            if not expected or digest(p) != expected:
                raise ValueError("Verified complete paired input previews are required")
            checks[name] = expected
        path, fingerprint = self.fingerprint(case)
        opt = quantiles.options(request.get("quantiles", {}), self.grid)
        key = sha256(
            json.dumps(
                [base["cache_key"], "paired-quantiles", opt, checks, fingerprint, self.explorer_engine], sort_keys=True
            ).encode()
        ).hexdigest()
        folder = self.explorer_cache / key
        folder.mkdir(exist_ok=True)
        file = folder / "quantiles.json"
        proof = folder / "proof.json"
        if file.is_file() and proof.is_file():
            for name, expected in json.loads(proof.read_text())["files"].items():
                if digest(inside(folder, name)) != expected:
                    raise ValueError("Quantile cache integrity check failed")
            result = json.loads(file.read_text(encoding="utf8"))
            result["cache_reused"] = True
        else:
            previews = influence.matched_previews(
                root / "log_permeability_previews.npy", root / "prediction_records.json", base["n"]
            )
            result, products = quantiles.analyze(
                previews,
                path,
                base,
                self.grid,
                opt,
                progress=lambda f: self._set(token, progress=f, message=f"Comparing paired fields: {round(100 * f)}%"),
            )
            result = quantiles.write_products(folder, result, products)
            prefix = f"/{quote(self.viewer.name)}/explorer_cache/{key}/"
            for m in quantiles.descriptors(result):
                m["url"] = prefix + m["file"]
            result.update(
                numeric_url=prefix + result["numeric_file"],
                cache_key=key,
                cache_reused=False,
                inputs_sha256=checks,
                source=fingerprint,
            )
            file.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
            proof.write_text(
                json.dumps(
                    dict(files={p.name: digest(p) for p in folder.iterdir() if p.is_file() and p.name != "proof.json"})
                ),
                encoding="utf8",
            )
        return result

    def submit_exploration(self, request):
        if not isinstance(request, dict) or request.get("case_id") not in self.cases:
            raise ValueError("Choose one valid study case")
        operation = request.get("operation", "analyze")
        if operation not in {"analyze", "clusters", "design", "influence", "quantiles", "scan_plan"}:
            raise ValueError("Unknown spatial operation")
        domain = request.get("domain", "output")
        if operation == "analyze":
            canonical, _, _ = explorer.selection_geometry(request.get("selection"), self.grid, domain)
            request = {
                **request,
                "selection": canonical,
                "options": explorer.settings(request.get("options", {}), self.background),
            }
        else:
            if not re.fullmatch("[0-9a-f]{64}", str(request.get("base_key", ""))):
                raise ValueError("Analyze a region first")
            if operation == "influence":
                request = {**request, "influence": influence.options(request.get("influence", {}))}
            if operation == "quantiles":
                request = {**request, "quantiles": quantiles.options(request.get("quantiles", {}), self.grid)}
        with self.lock:
            if sum(j["status"] in {"queued", "running"} for j in self.jobs.values()) >= 4:
                raise ValueError("Analysis queue is full")
            for old in list(self.jobs)[:-48]:
                if self.jobs[old]["status"] in {"complete", "error"}:
                    self.jobs.pop(old)
            token = uuid.uuid4().hex
            self.jobs[token] = dict(id=token, status="queued", progress=0.0, message="Queued", result=None)
        self.executor.submit(self._run_exploration, token, request)
        return token

    def _run_exploration(self, token, request):
        try:
            import time

            started = time.perf_counter()
            case = self.cases[request["case_id"]]
            domain = request.get("domain", "output")
            operation = request.get("operation", "analyze")
            self._set(token, status="running", message="Checking saved data")
            if operation == "analyze":
                if domain == "output":
                    path, fingerprint = self.fingerprint(case)
                else:
                    paths, hashes = self._moment_paths(case, domain)
                    fingerprint = dict(moment_hashes=hashes, engine_sha256=self.explorer_engine)
                key = sha256(
                    json.dumps(
                        [
                            case["id"],
                            domain,
                            request["selection"],
                            request["options"],
                            fingerprint,
                            self.explorer_engine,
                        ],
                        sort_keys=True,
                    ).encode()
                ).hexdigest()
                folder = self.explorer_cache / key
                folder.mkdir(exist_ok=True)
                file = folder / "result.json"
                proof = folder / "proof.json"
                if file.is_file() and proof.is_file():
                    for name, expected in json.loads(proof.read_text())["files"].items():
                        if digest(inside(folder, name)) != expected:
                            raise ValueError("Spatial cache integrity check failed")
                    base = json.loads(file.read_text(encoding="utf8"))
                    base["cache_reused"] = True
                else:

                    def progress(f):
                        self._set(token, progress=float(f), message=f"Reading saved native cells: {round(100 * f)}%")

                    if domain == "output":
                        base, products = explorer.output_query(
                            path,
                            grid=self.grid,
                            selection=request["selection"],
                            options=request["options"],
                            background=self.background,
                            progress=progress,
                        )
                    else:
                        base, products = explorer.input_query(*paths, grid=self.grid, selection=request["selection"])
                    base.update(
                        case_id=case["id"],
                        family=case["family"],
                        profile=case["profile"],
                        trial=case["trial"],
                        design=case["design"],
                        observations=case["observations"],
                        cache_key=key,
                        cache_reused=False,
                        source=fingerprint,
                        engine_sha256=self.explorer_engine,
                    )
                    base["maps"] = explorer.write_products(folder, products, domain)
                    for m in base["maps"].values():
                        m["url"] = f"/{quote(self.viewer.name)}/explorer_cache/{key}/{m['file']}"
                    file.write_text(json.dumps(base, allow_nan=False), encoding="utf8")
                    proof.write_text(
                        json.dumps(
                            dict(
                                files={
                                    p.name: digest(p)
                                    for p in folder.iterdir()
                                    if p.is_file() and p.name != "proof.json"
                                }
                            )
                        ),
                        encoding="utf8",
                    )
            else:
                key = request["base_key"]
                folder = self.explorer_cache / key
                file = folder / "result.json"
                proof = folder / "proof.json"
                if not file.is_file() or not proof.is_file():
                    raise ValueError("Spatial result is no longer available; analyze it again")
                for name, expected in json.loads(proof.read_text())["files"].items():
                    if digest(inside(folder, name)) != expected:
                        raise ValueError("Spatial cache integrity check failed")
                base = json.loads(file.read_text(encoding="utf8"))
                if base["case_id"] != case["id"] or base.get("engine_sha256") != self.explorer_engine:
                    raise ValueError("Spatial result belongs to another case or engine")
                domain = base["domain"]
                if operation == "scan_plan":
                    if domain != "output":
                        raise ValueError("Select an output region before preparing a scan")
                    path = inside(self.source, case["directory"]) / "input_summary.json"
                    expected = self.hashes.get(path)
                    if not expected or digest(path) != expected:
                        raise ValueError("A verified conditional input law is required")
                    law = json.loads(path.read_text(encoding="utf8"))
                    base["localized_scan_plan"] = localized_scan.make_plan(
                        base,
                        self.study,
                        case,
                        law,
                        digest(self.source / "manifest.json"),
                        expected,
                        request.get("scan", {}),
                    )
                elif operation == "quantiles":
                    base["quantile_result"] = self._quantile_case(case, base, request, token)
                elif operation == "influence":
                    if domain != "output":
                        raise ValueError("Input influence requires a selected temperature output region")
                    root = inside(self.source, case["directory"])
                    checks = {}
                    for name in ["log_permeability_previews.npy", "prediction_records.json", "input_summary.json"]:
                        p = root / name
                        expected = self.hashes.get(p)
                        if not expected or digest(p) != expected:
                            raise ValueError(
                                "Verified paired input previews, prediction records and input law are required"
                            )
                        checks[name] = expected
                    path, fingerprint = self.fingerprint(case)
                    derived = sha256(
                        json.dumps([key, checks, request["influence"], fingerprint], sort_keys=True).encode()
                    ).hexdigest()
                    target_folder = self.explorer_cache / derived
                    target_folder.mkdir(exist_ok=True)
                    result_file = target_folder / "influence.json"
                    result_proof = target_folder / "proof.json"
                    if result_file.is_file() and result_proof.is_file():
                        for name, expected in json.loads(result_proof.read_text())["files"].items():
                            if digest(inside(target_folder, name)) != expected:
                                raise ValueError("Influence cache integrity check failed")
                        result = json.loads(result_file.read_text(encoding="utf8"))
                        result["cache_reused"] = True
                    else:
                        previews = influence.matched_previews(
                            root / "log_permeability_previews.npy", root / "prediction_records.json", base["n"]
                        )
                        result = influence.screen(
                            previews,
                            path,
                            base,
                            self.grid,
                            request["influence"],
                            progress=lambda f: self._set(
                                token, progress=f, message=f"Checking whole-draw ranking stability: {round(100 * f)}%"
                            ),
                        )
                        result["map"] = influence.write_map(target_folder, result)
                        result["map"]["url"] = f"/{quote(self.viewer.name)}/explorer_cache/{derived}/influence.png"
                        plan = influence.confirmation_plan(
                            result,
                            base,
                            self.study,
                            case,
                            digest(self.source / "manifest.json"),
                            checks["input_summary.json"],
                        )
                        (target_folder / "confirmation_plan.json").write_text(
                            json.dumps(plan, allow_nan=False, indent=2), encoding="utf8"
                        )
                        result.update(
                            cache_key=derived,
                            cache_reused=False,
                            inputs_sha256=checks,
                            plan_url=f"/{quote(self.viewer.name)}/explorer_cache/{derived}/confirmation_plan.json",
                            plan=plan,
                        )
                        result_file.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
                        result_proof.write_text(
                            json.dumps(
                                dict(
                                    files={
                                        p.name: digest(p)
                                        for p in target_folder.iterdir()
                                        if p.is_file() and p.name != "proof.json"
                                    }
                                )
                            ),
                            encoding="utf8",
                        )
                    base["input_influence"] = result
                elif operation == "design":
                    if domain != "input":
                        raise ValueError("Measurement planning uses the input permeability law")
                    law = self.study["input_context"]["laws"][case["profile"]]
                    obs = self.study["input_context"]["cases"][case["id"]]["observation_cells"]
                    base["measurement_plan"] = explorer.plan_measurements(
                        self.grid, base["selection"], law, obs, request.get("steps", 5)
                    )
                else:
                    with np.load(folder / "native_products.npz") as stored:
                        products = {k: stored[k] for k in stored.files}
                    path = (
                        inside(self.source, case["directory"]) / "temperature_ensemble.npy"
                        if domain == "output"
                        else None
                    )
                    if request.get("cluster", {}).get("joint") and domain == "output":
                        self.fingerprint(case)
                    cluster, labels = explorer.find_clusters(
                        products,
                        base,
                        request.get("cluster", {}),
                        cell_size_m=self.grid.cell_size_m,
                        path=path,
                        progress=lambda f: self._set(
                            token, progress=f, message=f"Evaluating joint all-cell events: {round(100 * f)}%"
                        ),
                    )
                    from matplotlib import colormaps
                    from PIL import Image

                    shade = colormaps["tab20"]((labels % 20) / 20)
                    shade[..., 3] = np.where(labels > 0, 0.72, 0)
                    stride = max(1, int(np.ceil(max(labels.shape) / 512)))
                    image = Image.fromarray(np.round(shade[::-stride, ::stride] * 255).astype(np.uint8))
                    suffix = sha256(json.dumps(request.get("cluster", {}), sort_keys=True).encode()).hexdigest()[:16]
                    image.save(folder / f"clusters-{suffix}.png")
                    for row in cluster["clusters"]:
                        row["color"] = "#" + "".join(
                            f"{round(float(v) * 255):02x}" for v in colormaps["tab20"]((row["id"] % 20) / 20)[:3]
                        )
                    cluster["url"] = f"/{quote(self.viewer.name)}/explorer_cache/{key}/clusters-{suffix}.png"
                    base["cluster_result"] = cluster
            base["elapsed_seconds"] = time.perf_counter() - started
            self._trim_spatial_cache(
                {key, *[base[k]["cache_key"] for k in ["input_influence", "quantile_result"] if k in base]}
            )
            self._set(
                token,
                status="complete",
                progress=1.0,
                message="Complete",
                result=dict(
                    cases=[base],
                    study_id=self.study["study_id"],
                    reference=self.study["reference"],
                    geometry=self.grid.metadata(),
                ),
            )
        except Exception as error:
            self._set(token, status="error", message=str(error))

    def fingerprint(self, case):
        path = inside(self.source, case["directory"]) / "temperature_ensemble.npy"
        expected = self.hashes.get(path)
        if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError("Native ensemble lacks a recorded source checksum")
        st = path.stat()
        lineage = self.viewer / "decision_cache" / (case["id"] + ".json")
        prior = json.loads(lineage.read_text(encoding="utf8")).get("inputs", {}) if lineage.is_file() else {}
        fast = (
            prior.get("native_sha256") == expected
            and prior.get("size") == st.st_size
            and prior.get("mtime_ns") == st.st_mtime_ns
        )
        if path not in self.verified and (self.verify_native or not fast):
            if digest(path) != expected:
                raise ValueError("Native ensemble checksum mismatch")
            self.verified.add(path)
        truth = inside(self.source, f"{case['profile']}/truth-{case['trial']:04d}/truth_temperature.npy")
        return path, dict(
            native_sha256=expected,
            truth_sha256=self.hashes.get(truth),
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            engine_sha256=self.engine_hash,
            geometry=self.grid.metadata(),
            background=self.background,
            verification="native checksum verified this server session"
            if path in self.verified
            else "verified reduction lineage; source hash not re-read for this query",
        )

    def submit(self, request):
        if not isinstance(request, dict):
            raise ValueError("A region request object is required")
        ids = request.get("case_ids")
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= 12
            or len(ids) != len(set(ids))
            or any(i not in self.cases for i in ids)
        ):
            raise ValueError("Choose 1–12 distinct study cases")
        selection, _, _ = normalize_region(request.get("selection"), self.grid)
        criteria = normalize_criteria(request.get("criteria", {}))
        with self.lock:
            if sum(j["status"] in {"queued", "running"} for j in self.jobs.values()) >= 4:
                raise ValueError("The analysis queue is full; wait for the current selection")
            token = uuid.uuid4().hex
            self.jobs[token] = dict(id=token, status="queued", progress=0.0, message="Queued", result=None)
        self.executor.submit(self._run, token, ids, selection, criteria)
        return token

    def _set(self, token, **kwargs):
        with self.lock:
            self.jobs[token].update(kwargs)

    def _run(self, token, ids, selection, criteria):
        results = []
        try:
            for index, case_id in enumerate(ids):
                case = self.cases[case_id]
                self._set(
                    token,
                    status="running",
                    message=f"Checking {case['family']}, {case['observations']} observations",
                    progress=index / len(ids),
                )
                path, fingerprint = self.fingerprint(case)
                key = request_key(case_id, selection, criteria, fingerprint)
                directory = self.cache / key
                result_path = directory / "result.json"
                proof_path = directory / "proof.json"
                if result_path.is_file() and proof_path.is_file():
                    record = json.loads(proof_path.read_text(encoding="utf8"))
                    for name, expected in record["files_sha256"].items():
                        if digest(inside(directory, name)) != expected:
                            raise ValueError("Region cache integrity check failed")
                    result = json.loads(result_path.read_text(encoding="utf8"))
                    result["cache_reused"] = True
                else:
                    directory.mkdir(exist_ok=True)
                    truth = inside(self.source, f"{case['profile']}/truth-{case['trial']:04d}/truth_temperature.npy")
                    if not fingerprint["truth_sha256"]:
                        truth = None
                    elif truth not in self.verified:
                        if digest(truth) != fingerprint["truth_sha256"]:
                            raise ValueError("Hidden-reference checksum mismatch")
                        self.verified.add(truth)

                    def progress(fraction, case=case, index=index):
                        self._set(
                            token,
                            message=f"Reading {case['family']}, {case['observations']} observations: {round(fraction * case['n'])} / {case['n']} draws",
                            progress=(index + fraction) / len(ids),
                        )

                    result, maps, mask, rows, cols = region_analysis(
                        path,
                        grid=self.grid,
                        selection=selection,
                        criteria=criteria,
                        background=self.background,
                        truth_path=truth,
                        progress=progress,
                    )
                    result.update(
                        case_id=case_id,
                        profile=case["profile"],
                        family=case["family"],
                        trial=case["trial"],
                        design=case["design"],
                        observations=case["observations"],
                        source=fingerprint,
                        cache_reused=False,
                    )
                    result["map_descriptors"] = write_region_maps(directory, maps, mask, rows, cols)
                    result["cache_key"] = key
                    result_path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")), encoding="utf8")
                    proof_path.write_text(
                        json.dumps(
                            dict(
                                files_sha256={
                                    p.name: digest(p)
                                    for p in directory.iterdir()
                                    if p.is_file() and p.name != "proof.json"
                                },
                                source=fingerprint,
                            ),
                            indent=2,
                        ),
                        encoding="utf8",
                    )
                result["maps"] = {
                    name: f"/{quote(self.viewer.name)}/regions_cache/{key}/{name}.png"
                    for name in result["map_descriptors"]
                }
                result["numeric_url"] = f"/{quote(self.viewer.name)}/regions_cache/{key}/maps.npz"
                results.append(result)
            comparisons = 4 * len(results)
            for result in results:
                for risk in result["risks"].values():
                    ci = binomtest(risk["count"], risk["n"]).proportion_ci(
                        confidence_level=1 - 0.05 / comparisons, method="exact"
                    )
                    risk["adjusted_ci95"] = [float(ci.low), float(ci.high)]
                    risk["screen"] = (
                        "Within tolerance"
                        if ci.high <= criteria["probability_budget"]
                        else "Above tolerance"
                        if ci.low > criteria["probability_budget"]
                        else "Unresolved"
                    )
            self._set(
                token,
                status="complete",
                progress=1.0,
                message="Complete",
                result=dict(
                    selection=selection,
                    criteria=criteria,
                    cases=results,
                    comparisons=comparisons,
                    study_id=self.study["study_id"],
                    reference=self.study["reference"],
                    geometry=self.grid.metadata(),
                ),
            )
        except Exception as error:
            self._set(token, status="error", message=str(error))

    def get(self, token):
        with self.lock:
            value = self.jobs.get(token)
            return json.loads(json.dumps(value, allow_nan=False)) if value else None

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


def csv_export(result):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    names = list(result["cases"][0]["samples"])
    writer.writerow(["profile", "trial", "design", "observations", "sample_index", *names])
    for case in result["cases"]:
        for i in range(case["n"]):
            writer.writerow(
                [
                    case["profile"],
                    case["trial"],
                    case["design"],
                    case["observations"],
                    i,
                    *[case["samples"][k][i] for k in names],
                ]
            )
    return ("\ufeff" + stream.getvalue()).encode("utf8")


class RegionHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, manager, **kwargs):
        self.manager = manager
        super().__init__(*args, directory=str(manager.viewer.parent), **kwargs)

    def log_message(self, format, *args):
        pass

    def _safe_host(self):
        return self.headers.get("Host") in {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }

    def _json(self, value, status=200):
        raw = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def translate_path(self, path):
        parts = unquote(urlsplit(path).path).strip("/").split("/")
        roots = {self.manager.viewer.name: self.manager.viewer, self.manager.source.name: self.manager.source}
        if not parts or parts[0] not in roots:
            raise ValueError("Path outside study folders")
        return str(inside(roots[parts[0]], "/".join(parts[1:]) or "."))

    def do_GET(self):
        if not self._safe_host():
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        if path == "/api/health":
            self._json(
                dict(
                    service="lgcnn-region-reader",
                    study_id=self.manager.study["study_id"],
                    geometry=self.manager.grid.metadata(),
                )
            )
            return
        if path == "/api/explorer/context":
            args = parse_qs(urlsplit(self.path).query)
            try:
                self._json(self.manager.explorer_context(args.get("case", [""])[0], args.get("domain", ["output"])[0]))
            except (ValueError, KeyError) as error:
                self._json(dict(error=str(error)), 400)
            return
        match = re.fullmatch(r"/api/regions/([a-f0-9]{32})(?:\.(json|csv))?", path)
        if match:
            job = self.manager.get(match[1])
            if not job:
                self._json(dict(error="Unknown analysis"), 404)
                return
            if match[2]:
                if job["status"] != "complete":
                    self._json(dict(error="Analysis is not complete"), 409)
                    return
                raw = (
                    csv_export(job["result"])
                    if match[2] == "csv"
                    else json.dumps(job["result"], allow_nan=False).encode("utf8")
                )
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "text/csv; charset=utf-8" if match[2] == "csv" else "application/json; charset=utf-8",
                )
                self.send_header("Content-Disposition", f'attachment; filename="region-analysis.{match[2]}"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._json(job)
            return
        if path == "/":
            self.send_response(302)
            self.send_header("Location", f"/{quote(self.manager.viewer.name)}/?view=explore")
            self.end_headers()
            return
        try:
            super().do_GET()
        except ValueError:
            self.send_error(403)

    def do_POST(self):
        if not self._safe_host():
            self.send_error(403)
            return
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            self.send_error(403)
            return
        if self.headers.get_content_type() != "application/json":
            self._json(dict(error="JSON request required"), 415)
            return
        if self.path not in {"/api/regions", "/api/explore"}:
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Request is empty or too large")
            request = json.loads(self.rfile.read(length))
            token = (
                self.manager.submit_exploration(request)
                if self.path == "/api/explore"
                else self.manager.submit(request)
            )
            self._json(dict(id=token), 202)
        except (ValueError, TypeError, KeyError) as error:
            self._json(dict(error=str(error)), 400)


def make_server(manager, port=8766):
    return ThreadingHTTPServer(("127.0.0.1", port), partial(RegionHandler, manager=manager))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--browser-dir", type=Path)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--verify-native", action="store_true", help="Rehash each native ensemble once before region analysis"
    )
    parser.add_argument(
        "--spatial-cache-mb", type=int, default=512, help="Budget for reproducible spatial-query caches, 64–8192 MB"
    )
    args = parser.parse_args(argv)
    viewer = args.browser_dir or args.study_dir.with_name(args.study_dir.name + "_browser")
    from .distribution_context import attach_input_context

    attach_input_context(args.study_dir, viewer)
    manager = RegionManager(
        args.study_dir, viewer, verify_native=args.verify_native, spatial_cache_mb=args.spatial_cache_mb
    )
    server = make_server(manager, args.port)
    print(
        f"Spatial study browser: http://127.0.0.1:{server.server_port}/{quote(manager.viewer.name)}/?view=explore",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        manager.close()


if __name__ == "__main__":
    main()
