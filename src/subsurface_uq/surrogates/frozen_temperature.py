"""Frozen release25 context for studies that supply their own permeability law.

Only release25, qoi and streamlines settings are read from the model YAML. The
RQ1 sampling/GRF configuration is deliberately not interpreted as an FFT law.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ..io import sha256_file
from .bounded_streamlines import configure_release25_streamlines
from .inference_device import configure_inference_numerics, describe_inference_device, select_inference_device
from .release25 import Release25Surrogate
from .release25_runtime import (Release25Runtime, Release25RuntimeAdapter, Release25FixedFields,
                                load_standard_release25_model, _checkpoint, _one_file)


def _mapping(value, name, allowed):
    if not isinstance(value, dict) or not set(value) <= set(allowed):
        raise ValueError(f"{name} must be a mapping with known keys: {sorted(allowed)}")
    return value


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass
class FrozenTemperatureModel:
    surrogate: Release25Surrogate
    input_shape: tuple[int, int]
    cell_size_m: float
    background_temperature: float
    receptors: tuple[tuple[int, int], ...]
    mean_anomaly_roi: tuple[int, int, int, int] | None
    metadata: dict
    normalization_bounds: dict

    def predict_temperature(self, field):
        if np.asarray(field).shape != self.input_shape:
            raise ValueError("permeability grid does not match fixed model inputs")
        return self.surrogate.predict_temperature(field)

    def normalization_diagnostics(self, field):
        # CNN3 permeability is cropped to the intermediate velocity grid.
        velocity_shape = self.surrogate.adapter.last_velocity_shape
        result = {}
        for role, values in (("cnn1", field), ("cnn3", _crop(field, velocity_shape))):
            lower, upper = self.normalization_bounds[role]
            result[role] = {"minimum": float(values.min()), "maximum": float(values.max()),
                            "fraction_below": float(np.mean(values < lower)),
                            "fraction_above": float(np.mean(values > upper)),
                            "bounds": [lower, upper]}
        result["interpretation"] = "Fractions refer to the input normalization bounds configured for this run."
        return result


def _crop(field, shape):
    if len(shape) != 2 or any(n > m for n, m in zip(shape, field.shape)):
        raise ValueError("velocity crop does not fit permeability grid")
    r, c = ((m-n)//2 for m, n in zip(field.shape, shape))
    return field[r:r+shape[0], c:c+shape[1]]


class _CaptureVelocityShape:
    def __init__(self, adapter):
        self.adapter = adapter

    def predict(self, permeability, fixed_inputs):
        result = self.adapter.predict(permeability, fixed_inputs)
        self.last_velocity_shape = tuple(int(v) for v in result["velocity"].shape[-2:])
        return result


def prescribed_fixed_fields(conditions, shape, spacing, device):
    """Operating conditions in native coordinates, independent of any prepared permeability or pressure map."""
    import torch

    if set(conditions) != {"source", "pressure_at_00_pa", "gradient_rc_pa_per_m", "pump_cells_rc"}:
        raise ValueError("Supply the source, pressure at cell (0,0), row/column gradient and pump cells")
    if not isinstance(conditions["source"], str) or not conditions["source"].strip():
        raise ValueError("Identify the source or experimental assumption for the operating conditions")
    p0 = float(conditions["pressure_at_00_pa"])
    grad = np.asarray(conditions["gradient_rc_pa_per_m"], dtype=float)
    pumps = np.asarray(conditions["pump_cells_rc"])
    if (grad.shape != (2,) or not np.isfinite(grad).all() or not np.isfinite(p0)
            or pumps.ndim != 2 or pumps.shape[1] != 2 or not len(pumps)
            or pumps.dtype.kind not in "iu" or (pumps < 0).any() or (pumps >= shape).any()):
        raise ValueError("Expected finite pressure, two gradient components and in-grid integer pump cells")
    r, c = np.ogrid[:shape[0], :shape[1]]
    pressure = (p0 + spacing*(r*grad[0] + c*grad[1])).astype(np.float32)
    if not np.all(np.isfinite(pressure)):
        raise ValueError("Prescribed pressure exceeds numerical range")
    material = np.ones(shape, dtype=np.float32)
    material[tuple(pumps.T)] = 2.
    return Release25FixedFields(torch.as_tensor(material, device=device), torch.as_tensor(pressure, device=device))


def load_frozen_temperature_model(path, *, asset_root=None, torch_threads=8, reference_id=None,
                                  operating_conditions=None, scenario_shape=None, prepared_pki_dir=None,
                                  scenario_random_k=None):
    """Load actual checkpoints and fixed inputs; hash the evaluated context.

    Assets resolve relative to ``asset_root`` or the model YAML's directory.
    An explicit asset root permits reuse of older repository-relative RQ1 YAML.
    An explicitly selected RUN uses its matching fixed physical inputs.
    The default axes follow the trained velocity model, including for cross-dataset inputs.
    scenario_random_k is an explicit override for replaying alternative axis conventions.
    """
    import torch

    source = Path(path).expanduser().resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("model configuration must be a mapping")
    release = _mapping(raw.get("release25"), "release25", {
        "repo", "cnn1_dir", "cnn2_dir", "prepared_pki_dir", "fixed_run_id", "device",
        "cell_size_m", "background_temperature", "random_k", "ddunet5081_normalization",
    })
    from ..experiments.reference_selection import apply_model_reference
    if operating_conditions is None:
        release = apply_model_reference(release, reference_id)
        if prepared_pki_dir is not None:
            release["prepared_pki_dir"] = str(prepared_pki_dir)
    else:
        if prepared_pki_dir is not None:
            raise ValueError("choose either prepared or prescribed operating conditions")
        if not reference_id or scenario_shape is None:
            raise ValueError("Prescribed conditions require a named site and explicit native shape")
        release = {k:v for k,v in release.items() if k != "prepared_pki_dir"}
        release["fixed_run_id"] = reference_id
    qoi = _mapping(raw.get("qoi"), "qoi", {"receptors", "mean_anomaly_roi"})
    streams = _mapping(raw.get("streamlines", {}), "streamlines", {
        "mode", "method", "max_nfev", "diagnostics", "slow_seconds",
    })
    root = source.parent if asset_root is None else Path(asset_root).expanduser().resolve()

    def asset(name):
        value = release.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"release25.{name} must be a path")
        target = Path(value).expanduser()
        return (root/target).resolve() if not target.is_absolute() else target.resolve()

    paths = {name: asset(name) for name in ("repo", "cnn1_dir", "cnn2_dir")}
    if operating_conditions is None:
        paths["prepared_pki_dir"] = asset("prepared_pki_dir")
    if scenario_random_k is not None:
        if not isinstance(scenario_random_k, bool):
            raise ValueError("scenario_random_k must explicitly select a release25 dataset convention")
        release["random_k"] = scenario_random_k
    random_k = release.get("random_k")
    if not isinstance(random_k, bool) or release.get("cell_size_m") != 5.:
        raise ValueError("specify the velocity network's random_k component convention and the native 5 m grid")
    background = release.get("background_temperature")
    if isinstance(background, bool) or not isinstance(background, (int, float)) or not np.isfinite(background):
        raise ValueError("background_temperature must be finite")
    run = release.get("fixed_run_id")
    if not isinstance(run, str) or not run or Path(run).name != run or "/" in run or "\\" in run:
        raise ValueError("fixed_run_id must be a single RUN name")
    receptors = qoi.get("receptors", [])
    if not isinstance(receptors, list) or any(not isinstance(v, list) or len(v) != 2 for v in receptors):
        raise ValueError("receptors must be a list of [row,column] output-grid cells")
    receptors = tuple(tuple(_integer(v, "receptor cell") for v in pair) for pair in receptors)
    if len(set(receptors)) != len(receptors):
        raise ValueError("receptors must be distinct")
    roi = qoi.get("mean_anomaly_roi")
    if roi is not None:
        if not isinstance(roi, list) or len(roi) != 4:
            raise ValueError("mean_anomaly_roi must be [r0,r1,c0,c1] or null")
        roi = tuple(_integer(v, "ROI boundary") for v in roi)
        if roi[0] >= roi[1] or roi[2] >= roi[3]:
            raise ValueError("mean_anomaly_roi must have positive extent")
    if not receptors and roi is None:
        raise ValueError("configure at least one receptor or mean-anomaly ROI")
    mode, method = streams.get("mode", "bounded"), streams.get("method", "RK45")
    if mode not in {"bounded", "release25"} or method not in {"RK45", "RK23", "Radau"}:
        raise ValueError("unsupported streamline mode/method")
    max_nfev = _integer(streams.get("max_nfev", 100000), "max_nfev")
    diagnostics = streams.get("diagnostics", False)
    slow = streams.get("slow_seconds", 2.)
    if not isinstance(diagnostics, bool) or isinstance(slow, bool) or not np.isfinite(slow) or slow < 0:
        raise ValueError("invalid streamline diagnostics/slow_seconds")
    if operating_conditions is not None:
        shape = tuple(scenario_shape)
        if len(shape) != 2 or any(_integer(v, "grid dimension", 3) != v for v in shape):
            raise ValueError("Prescribed scenario requires a two-dimensional grid")
        files = [source]
    else:
        info = paths["prepared_pki_dir"]/"info.yaml"
        prepared = yaml.safe_load(info.read_text(encoding="utf-8"))
        if reference_id is not None and prepared.get('reference_pilot_fixed_run',run)!=run:
            raise ValueError('prepared input metadata belongs to a different reference RUN')
        shape = tuple(prepared["CellsNumber"])
        if len(shape) != 2 or any(_integer(v, "grid dimension", 3) != v for v in shape):
            raise ValueError("prepared inputs must describe a 2-D grid")
        if not np.array_equal(prepared["CellsSize"][:2], [5., 5.]):
            raise ValueError("prepared input spacing must be 5 m")
        tensors = [p for p in (paths["prepared_pki_dir"]/"Inputs"/run,
                               paths["prepared_pki_dir"]/"Inputs"/f"{run}.pt") if p.is_file()]
        if len(tensors) != 1:
            raise ValueError("exactly one fixed input tensor required")
        files = [source, info, tensors[0]]
    ddunet = "ddunet5081_normalization" in release
    if ddunet:
        if shape != (2560, 2560):
            raise ValueError("DDU-Net 5081 requires the native 2560-square grid")
        normalization = asset("ddunet5081_normalization")
        files.extend(normalization / name for name in ("step1.yaml", "step3.yaml", "provenance.json"))
        for role in ("cnn1_dir", "cnn2_dir"):
            files.extend(paths[role] / name for name in ("settings.yaml", "unet.pth"))
        files.extend(sorted(Path(__file__).with_name("_ddunet5081").glob("*.py")))
    else:
        for role in ("cnn1_dir", "cnn2_dir"):
            files.extend([_checkpoint(paths[role]), _one_file(paths[role], "info.yaml"),
                          _one_file(paths[role], "HPS_options.yaml")])
    code = paths["repo"]/"code" if (paths["repo"]/"code").is_dir() else paths["repo"]
    files.extend(sorted(code.rglob("*.py")))
    if not list(code.rglob("*.py")):
        raise ValueError("upstream model code is missing")
    inference_modules = ["frozen_temperature.py", "release25.py", "release25_runtime.py",
                         "bounded_streamlines.py", "inference_device.py"]
    if ddunet:
        inference_modules.append("ddunet5081.py")
    metadata = {"kind": "frozen_release25_lgcnn", "fixed_run_id": run,
                "paths": {k: str(v) for k,v in paths.items()}, "asset_root": str(root),
                "inference_code_sha256": {name: sha256_file(Path(__file__).with_name(name))
                                          for name in inference_modules},
                "files_sha256": {str(p): sha256_file(p) for p in files},
                "release25": release, "qoi": qoi, "streamlines": streams,
                "torch_threads": _integer(torch_threads, "torch_threads", 1),
                "uncertainty": "permeability input only; model weights and pressure/material/sources fixed",
                "input_law": "supplied by the conditional FFT study; model YAML grf/sampling blocks ignored"}
    device = select_inference_device(release.get("device", "cpu"))
    metadata["inference_device"] = device
    metadata["inference_numerics"] = configure_inference_numerics(device["selected"])
    print(describe_inference_device(device), flush=True)
    torch.set_num_threads(torch_threads)
    if ddunet:
        import json
        from .ddunet5081 import load_bundle
        from .release25_runtime import PreparedLGCNNScenario
        metadata["kind"] = "darus_5081_ddunet_stages_1_3"
        metadata["normalization"] = json.loads((normalization / "provenance.json").read_text())
        cnn1, cnn2 = (load_bundle(paths[role+"_dir"], normalization, role, device["selected"])
                      for role in ("cnn1", "cnn2"))
        adapter = Release25RuntimeAdapter(cnn1, cnn2, paths["repo"], random_k=random_k, streamline_method=method)
        if operating_conditions is None:
            scenario = PreparedLGCNNScenario.from_prepared_pki(paths["prepared_pki_dir"], run, device=device["selected"])
            if scenario.shape != shape:
                raise ValueError("prepared tensor shape differs from its metadata")
            fixed = scenario.fixed
        else:
            fixed = prescribed_fixed_fields(operating_conditions, shape, 5., device["selected"])
            metadata["operating_conditions"] = operating_conditions
    elif operating_conditions is None:
        runtime = Release25Runtime.from_paths(release25_repo=paths["repo"], cnn1_dir=paths["cnn1_dir"],
            cnn2_dir=paths["cnn2_dir"], prepared_pki_dir=paths["prepared_pki_dir"], run_id=run,
            device=device["selected"], random_k=random_k, streamline_method=method)
        if tuple(runtime.scenario.shape) != shape:
            raise ValueError("prepared tensor shape differs from its metadata")
        adapter, fixed = runtime.adapter, runtime.scenario.fixed
    else:
        fixed = prescribed_fixed_fields(operating_conditions, shape, 5., device["selected"])
        cnn1, cnn2 = (load_standard_release25_model(paths[role+"_dir"], paths["repo"], role=role,
                        device=device["selected"]) for role in ("cnn1", "cnn2"))
        adapter = Release25RuntimeAdapter(cnn1, cnn2, paths["repo"], random_k=random_k, streamline_method=method)
        metadata["operating_conditions"] = operating_conditions
    configure_release25_streamlines(adapter, mode=mode, max_nfev=max_nfev,
                                   diagnostics=diagnostics, slow_streamline_seconds=slow)
    bounds = {}
    for role, bundle in (("cnn1", adapter.cnn1), ("cnn3", adapter.cnn2)):
        channels = [v for k,v in bundle.info["Inputs"].items() if "permeability" in k.lower()]
        if len(channels) != 1:
            raise ValueError("one permeability normalization channel required per checkpoint")
        bounds[role] = (float(channels[0]["min"]), float(channels[0]["max"]))
        if not np.all(np.isfinite(bounds[role])) or bounds[role][0] >= bounds[role][1]:
            raise ValueError("invalid checkpoint permeability normalization range")
    surrogate = Release25Surrogate(_CaptureVelocityShape(adapter), fixed,
                                   device=device["selected"])
    return FrozenTemperatureModel(surrogate, shape, 5., float(background), receptors, roi, metadata, bounds)
