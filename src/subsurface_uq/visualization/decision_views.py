"""Decision products from retained, aligned native temperature draws.

Areas use every native cell. Conditional maps evaluate selected native cells,
without spatial averaging. All derived files live outside the frozen study.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]
EVENTS = ["receptor", "area", "either", "both"]


def criteria_config(qois, thresholds, supplied=None):
    receptors = [q for q in qois if q["kind"] == "receptor"]
    if supplied is None:
        threshold = 1.0 if 1.0 in thresholds else float(thresholds[0])
        supplied = [
            dict(
                id=q["id"],
                label=q["label"] + " and affected area",
                receptor=q["id"],
                receptor_limit_C=0.1,
                area_threshold_C=threshold,
                area_limit_m2=50000.0,
                probability_budget=0.05,
            )
            for q in receptors
        ]
    if not isinstance(supplied, list) or not 1 <= len(supplied) <= 12:
        raise ValueError("Decision criteria must be a list of 1–12 explicit presets")
    result = []
    for item in supplied:
        c = dict(item)
        if not isinstance(c.get("id"), str) or not c["id"].replace("_", "").replace("-", "").isalnum():
            raise ValueError("Decision preset IDs must contain letters, digits, underscores or hyphens")
        if c.get("receptor") not in [q["id"] for q in receptors]:
            raise ValueError("Decision criterion refers to an unknown receptor")
        for key in ["receptor_limit_C", "area_threshold_C", "area_limit_m2", "probability_budget"]:
            if key not in c or not np.isfinite(c[key]):
                raise ValueError("Decision criteria require finite numerical limits")
            c[key] = float(c[key])
        if c["area_threshold_C"] < 0 or c["area_limit_m2"] < 0 or not 0 < c["probability_budget"] < 1:
            raise ValueError("Area thresholds/budgets must be nonnegative and probability budget in (0,1)")
        c["label"] = str(c.get("label", c["id"]))
        result.append(c)
    if len({c["id"] for c in result}) != len(result):
        raise ValueError("Duplicate decision preset IDs")
    return result


def stream_decision_products(
    path, *, n, background, cell_size_m, thresholds, criteria, receptors, preview_size=384, chunk_samples=8
):
    """One bounded-memory pass; shared draws preserve all event dependence."""
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    if source.ndim != 3 or source.shape[0] != n or not np.issubdtype(source.dtype, np.floating):
        raise ValueError("Native temperature ensemble must be floating [N,H,W]")
    if chunk_samples < 1 or preview_size < 1:
        raise ValueError("Positive preview size and chunk size required")
    shape = source.shape[1:]
    rows = np.linspace(0, shape[0] - 1, min(preview_size, shape[0])).astype(int)
    cols = np.linspace(0, shape[1] - 1, min(preview_size, shape[1])).astype(int)
    pixels = len(rows) * len(cols)
    threshold_values = np.asarray(thresholds, dtype=source.dtype)
    if len(np.unique(threshold_values)) != len(threshold_values):
        raise ValueError("Thresholds collapse at native output precision")
    areas = np.empty((n, len(thresholds)), dtype=np.float64)
    masks = np.zeros((n, len(criteria) * 4), dtype=bool)
    sums = np.zeros((len(criteria) * 4, pixels))
    squares = np.zeros_like(sums)
    total = np.zeros(pixels)
    for c in criteria:
        r, col = receptors[c["receptor"]]
        if not (0 <= r < shape[0] and 0 <= col < shape[1]):
            raise ValueError("Decision receptor outside native output grid")
    # Small, wide products avoid excessive BLAS thread creation for each chunk.
    with threadpool_limits(limits=1):
        for start in range(0, n, chunk_samples):
            stop = min(n, start + chunk_samples)
            block = np.asarray(source[start:stop])
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite native temperature draw")
            delta = block - np.asarray(background, dtype=block.dtype)
            for j, threshold in enumerate(threshold_values):
                areas[start:stop, j] = np.count_nonzero(delta > threshold, axis=(1, 2)) * cell_size_m**2
            for i, c in enumerate(criteria):
                r, col = receptors[c["receptor"]]
                local = delta[:, r, col] > np.asarray(c["receptor_limit_C"], dtype=delta.dtype)
                j = thresholds.index(c["area_threshold_C"])
                extent = areas[start:stop, j] > c["area_limit_m2"]
                masks[start:stop, i * 4 : i * 4 + 4] = np.column_stack([local, extent, local | extent, local & extent])
            flat = np.asarray(delta[:, rows[:, None], cols], dtype=np.float64).reshape(stop - start, -1)
            weights = masks[start:stop].T.astype(float)
            sums += weights @ flat
            squares += weights @ (flat * flat)
            total += flat.sum(axis=0)
    counts = masks.sum(axis=0)
    means = np.full_like(sums, np.nan)
    mcse = np.full_like(sums, np.nan)
    for i, k in enumerate(counts):
        if k:
            means[i] = sums[i] / k
        if k >= 2:
            variance = np.maximum(0, (squares[i] - sums[i] * means[i]) / (k - 1))
            mcse[i] = np.sqrt(variance / k)
    return dict(
        areas=areas,
        masks=masks,
        means=means.reshape(-1, len(rows), len(cols)),
        mcse=mcse.reshape(-1, len(rows), len(cols)),
        baseline=(total / n).reshape(len(rows), len(cols)),
        rows=rows,
        cols=cols,
        native_shape=np.array(shape, dtype=int),
    )


def prepare_decision_views(
    cases,
    qois,
    source,
    output,
    *,
    background,
    cell_size_m,
    thresholds,
    verify,
    expected_hashes,
    digest,
    map_size,
    supplied=None,
    chunk_samples=8,
):
    """Cache numerical reductions; derive common-scale condition maps and lineage."""
    inventory = [source / c["directory"] / "temperature_ensemble.npy" for c in cases]
    if background is None or not all(p.is_file() for p in inventory):
        return dict(enabled=False, reason="Complete native temperature ensembles and background are required.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps, colors

    criteria = criteria_config(qois, thresholds, supplied)
    grid = sorted(set([*THRESHOLDS, *thresholds, *[c["area_threshold_C"] for c in criteria]]))
    receptors = {q["id"]: q["location"] for q in qois if q["kind"] == "receptor"}
    if any(v is None for v in receptors.values()):
        raise ValueError("Decision views require declared receptor coordinates")
    target = output / "decision_maps"
    target.mkdir(exist_ok=True)
    cache = output / "decision_cache"
    cache.mkdir(exist_ok=True)
    generator_hash = digest(Path(__file__))
    records = []
    limits = {"mean": [np.inf, -np.inf], "difference": [0.0, 0.0], "mcse": [0.0, 0.0]}
    for case, path in zip(cases, inventory, strict=False):
        stat = path.stat()
        if path not in expected_hashes:
            raise ValueError("Native temperature ensemble has no recorded checksum")
        signature = dict(
            generator_sha256=generator_hash,
            native_sha256=expected_hashes[path],
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            criteria=criteria,
            thresholds=grid,
            background=background,
            cell_size_m=cell_size_m,
            receptors=receptors,
            n=case["n"],
            map_size=map_size,
        )
        key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        array_path = cache / (case["id"] + ".npz")
        record_path = cache / (case["id"] + ".json")
        record = json.loads(record_path.read_text()) if record_path.is_file() else {}
        reused = record.get("signature") == key and array_path.is_file()
        if reused:
            if digest(array_path) != record.get("derived_sha256"):
                raise ValueError("Decision cache checksum mismatch")
            with np.load(array_path, allow_pickle=False) as z:
                products = {k: z[k] for k in z.files}
        else:
            print(
                f"Decision views: reading native draws for {case['id']} ({case['family']}, n={case['observations']})",
                flush=True,
            )
            verify(path)
            products = stream_decision_products(
                path,
                n=case["n"],
                background=background,
                cell_size_m=cell_size_m,
                thresholds=grid,
                criteria=criteria,
                receptors=receptors,
                preview_size=max(1, map_size),
                chunk_samples=chunk_samples,
            )
            # Validate against both saved area QoIs and native receptor records.
            for q in qois:
                if q["kind"] == "area" and q["threshold"] in grid:
                    if not np.array_equal(products["areas"][:, grid.index(q["threshold"])], case["samples"][q["id"]]):
                        raise ValueError("Native reduction disagrees with saved per-draw warming areas")
            native = np.load(path, mmap_mode="r", allow_pickle=False)
            for name, location in receptors.items():
                if not np.array_equal(native[:, location[0], location[1]], case["samples"][name]):
                    raise ValueError("Native field draw order disagrees with receptor draws")
            np.savez_compressed(array_path, **products)
            record = dict(signature=key, inputs=signature, derived_sha256=digest(array_path))
            record_path.write_text(json.dumps(record, indent=2), encoding="utf8")
        if products["areas"].shape != (case["n"], len(grid)) or products["masks"].shape != (
            case["n"],
            4 * len(criteria),
        ):
            raise ValueError("Decision cache has incompatible draw inventory")
        for role, a in [
            ("mean", products["means"]),
            ("difference", products["means"] - products["baseline"]),
            ("mcse", products["mcse"]),
        ]:
            finite = a[np.isfinite(a)]
            if finite.size:
                limits[role] = [min(limits[role][0], float(finite.min())), max(limits[role][1], float(finite.max()))]
        case["decision_views"] = dict(
            area_samples_m2=products["areas"].T.tolist(),
            events={},
            native_shape=products["native_shape"].tolist(),
            display_shape=list(products["baseline"].shape),
            domain_area_m2=int(np.prod(products["native_shape"])) * cell_size_m**2,
            numeric_url="decision_cache/" + array_path.name,
            cache_reused=reused,
            source_sha256=expected_hashes[path],
        )
        for i, c in enumerate(criteria):
            case["decision_views"]["events"][c["id"]] = {}
            for j, event in enumerate(EVENTS):
                indices = np.flatnonzero(products["masks"][:, i * 4 + j]).tolist()
                case["decision_views"]["events"][c["id"]][event] = dict(
                    count=len(indices), sample_indices=indices, maps={}
                )
        records.append((case, array_path))
    bound = max(abs(v) for v in limits["difference"])
    limits["difference"] = [-bound, bound]
    specs = [
        ("mean", "Event-conditioned mean warming", "°C", "viridis"),
        ("difference", "Event mean minus unconditional mean", "°C", "coolwarm"),
        ("mcse", "MCSE of the event-conditioned mean", "°C", "viridis"),
    ]
    descriptors = []
    for role, label, unit, palette in specs:
        if not np.isfinite(limits[role]).all():
            limits[role] = [0.0, 1.0]
        if limits[role][0] == limits[role][1]:
            limits[role][1] += 1e-8
        descriptors.append(
            dict(
                id=role,
                label=label,
                unit=unit,
                limits=limits[role],
                palette=[colors.to_hex(colormaps[palette](v)) for v in np.linspace(0, 1, 17)],
            )
        )
    if map_size:
        for case, array_path in records:
            with np.load(array_path, allow_pickle=False) as p:
                for i, c in enumerate(criteria):
                    for j, event in enumerate(EVENTS):
                        row = case["decision_views"]["events"][c["id"]][event]
                        if not row["count"]:
                            continue
                        for role, _label, _unit, palette in specs:
                            if role == "mcse" and row["count"] < 2:
                                continue
                            a = (
                                p["means"][i * 4 + j]
                                if role == "mean"
                                else p["mcse"][i * 4 + j]
                                if role == "mcse"
                                else p["means"][i * 4 + j] - p["baseline"]
                            )
                            name = f"{case['id']}-{c['id']}-{event}-{role}.png"
                            plt.imsave(target / name, a[::-1], cmap=palette, vmin=limits[role][0], vmax=limits[role][1])
                            row["maps"][role] = "decision_maps/" + name
    return dict(
        enabled=True,
        criteria=criteria,
        thresholds_C=grid,
        map_descriptors=descriptors,
        event_order=EVENTS,
        native_cells_for_areas=True,
        conditional_maps="Selected native cells, no spatial averaging; map coordinates match the native grid.",
        cache_policy="Each new reduction verifies the native source checksum. Reused derived caches verify their own checksum and match source ledger hash, size and modification time; native sources are not rehashed on cache hits unless full verification is requested.",
    )
