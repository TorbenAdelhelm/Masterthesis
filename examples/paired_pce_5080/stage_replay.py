"""Read the parent Gaussian study without modifying it. Verify every paired replay."""
from __future__ import annotations

import hashlib
import io
import json

import numpy as np
from scipy.special import softmax

from . import conditional_kl as kl, gaussian_metrics as gm, gaussian_study as gs, stage_metrics as metrics
from .coupling_inputs import sha

ATOL_C = 1.e-5


def read_plan(source, requested, count):
    src = source/"study.json"
    if not src.is_file():
        raise ValueError(f"Expected {src} and the case draws/ directories. review.zip alone is insufficient.")
    plan = json.loads(src.read_text(encoding="utf-8"))
    if plan["schema"] != 2 or plan["screen_only"]:
        raise ValueError("Use a schema-2 Gaussian inference study from the domain branch")
    grid = kl.SiteGrid(tuple(plan["shape_rc"]))
    sampling = kl.SiteGrid(tuple(plan["sampling_shape_rc"]))
    grid.window_in(sampling)
    expected = dict(native_output_rc=grid.output, output_origin_rc=(166, 166),
                    input_origin_global_rc=grid.origin, sampling_origin_global_rc=sampling.origin,
                    pumps_output_rc=grid.output_pumps, pumps_parent_rc=grid.pumps,
                    cell_m=gm.CELL, years=kl.domain.YEARS, thresholds_C=gm.LIMITS,
                    bounds_m2=kl.BOUNDS, noise_sd_log10=kl.NOISE_SD, wells=55)
    for key, value in json.loads(json.dumps(expected)).items():
        if plan[key] != value:
            raise ValueError(f"Source study mismatch for {key}")
    draws = plan["draws"] if count is None else count
    if not 2 <= draws <= plan["draws"]:
        raise ValueError("Choose at least two draws, within the source sample size")
    names = set()
    for case in plan["cases"]:
        length = float(case["length_m"])
        direction = case["direction"]
        if (direction not in gs.DIRECTIONS or case["name"] != f"{direction}_{length}m"
                or case["name"] in names or not np.isfinite(length) or length <= 0):
            raise ValueError("Invalid source case")
        names.add(case["name"])
    cases = [c for c in plan["cases"] if not requested or c["name"] in requested]
    if not cases or set(requested or [])-names:
        raise ValueError(f"Choose case names from {sorted(names)}")
    return plan, sha(src), grid, sampling, draws, cases


def prepare(assets, manifest, plan, grid, sampling, device):
    """Match the original assets and pressure crop without changing the source runner."""
    from subsurface_uq.surrogates.frozen_temperature import load_frozen_temperature_model
    from subsurface_uq.surrogates.release25_runtime import Release25FixedFields
    import torch

    original = plan["model"]
    manifest = manifest or assets/gs.MANIFEST
    if sha(manifest) != original["manifest_sha256"]:
        raise ValueError("Well manifest differs from the Gaussian study")
    site = kl.site_data(json.loads(manifest.read_text(encoding="utf-8")), sampling)
    ctx = load_frozen_temperature_model(
        kl.CONFIG, asset_root=assets, reference_id="RUN_4", torch_threads=plan["threads"],
        inference_device=device, prepared_pki_dir=assets/gs.PREPARED)
    if sorted(ctx.metadata["files_sha256"].values()) != original["files_sha256"]:
        raise ValueError("Model, configuration or asset hashes differ from the Gaussian study")
    net = ctx.surrogate
    r, c = grid.origin
    p = net.fixed_inputs.pressure.cpu().numpy()
    pressure = np.ascontiguousarray(p[r:r+grid.shape[0], c:c+grid.shape[1]])
    if kl.domain.digest(pressure) != original["pressure_sha256"]:
        raise ValueError("Regional pressure differs from the source run")
    pumps = torch.ones(grid.shape)
    for cell in grid.pumps:
        pumps[cell] = 2.
    net.fixed_inputs = Release25FixedFields(pumps, torch.from_numpy(pressure))

    def predict(k):
        raw = net._predict_fields(k)
        return (raw["velocity"].detach().cpu().numpy(),
                raw["streamlines"].detach().cpu().numpy(), net._temperature(raw))

    return site, predict, ctx.metadata["inference_device"]


def chunks(source, case, plan, digest, draws):
    """Preflight all requested chunks before inference, including a partial final chunk."""
    weights, paths = [], []
    for lo in range(0, draws, gs.CHUNK):
        path = source/case["name"]/"draws"/f"{lo:07d}.npz"
        if not path.is_file():
            raise ValueError(f"Missing {path}. Wait for that chunk or choose a smaller prefix.")
        with np.load(path, allow_pickle=False) as rec:
            stop = min(lo+gs.CHUNK, plan["draws"])
            if (rec["study"].item() != digest or rec["case"].item() != case["name"]
                    or not np.array_equal(rec["index"], np.arange(lo, stop))
                    or not {"permeability_m2", "temperature_C", "sampling_sha256",
                            "parent_sha256", "log_weight"}.issubset(rec.files)):
                raise ValueError(f"Unmatched source chunk {path}")
            lw = rec["log_weight"]
            if lw.shape != (stop-lo,) or not np.isfinite(lw).all():
                raise ValueError(f"Invalid source weights at {path}")
            weights.extend(lw[:draws-lo])
        paths.append(path)
    return paths, softmax(np.array(weights, dtype=float))


def load_chunk(path, fingerprint):
    # One compressed read per array. Indexing the NpzFile in the draw loop repeatedly
    # would decompress an entire ten-field chunk for every sample.
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != fingerprint:
        raise ValueError(f"Chunk changed after preflight: {path}")
    with np.load(io.BytesIO(content), allow_pickle=False) as rec:
        return {k: rec[k] for k in ("permeability_m2", "temperature_C",
                                     "parent_sha256", "sampling_sha256", "log_weight")}


def replay(case, seed, index, rec, sampler, predict, grid, sampling):
    j = index % gs.CHUNK
    tag = f"{case['name']} draw {index}"
    source, logw = sampler.draw(gs.stream(case, seed, index))
    field = np.ascontiguousarray(source[grid.window_in(sampling)])
    if (kl.domain.digest(source) != rec["sampling_sha256"][j] or
            kl.domain.digest(field) != rec["parent_sha256"][j] or
            not np.array_equal(field[166:-167, 166:-167], rec["permeability_m2"][j])):
        raise ValueError(f"Permeability replay mismatch at {tag}. Check assets, NumPy and BLAS.")
    if not np.isclose(logw, rec["log_weight"][j], rtol=1e-10, atol=1e-10):
        raise ValueError(f"Log weight mismatch at {tag}")
    vel, paths, temperature = predict(field)
    saved = rec["temperature_C"][j]
    if temperature.shape != grid.output or saved.shape != grid.output:
        raise ValueError(f"Temperature shape mismatch at {tag}")
    error = float(np.max(np.abs(temperature.astype(float)-saved)))
    if not np.isfinite(error) or error > ATOL_C:
        raise ValueError(f"Temperature replay mismatch at {tag}: {error:g} C. "
                         "Use the original device, environment and checkpoints.")
    # Keep the original thermal sample so threshold events exactly match the source.
    return metrics.align(grid, field, vel, paths, saved), error
