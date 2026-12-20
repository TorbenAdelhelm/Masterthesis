"""Bounded, read-only spatial queries of saved ensembles and conditional laws."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import binomtest

from .spatial_region import GridGeometry, _samples, normalize_region
from .study_dashboard import empirical_tail_mean, moments, quantile_interval

REFERENCE_MODES = {"background", "custom", "region_mean", "draw_mean"}


def settings(value, background):
    mode = value.get("reference_mode", "background")
    if mode not in REFERENCE_MODES:
        raise ValueError("Unknown temperature reference")
    ref = float(value.get("reference_C", background))
    level = float(value.get("level_C", 0.1))
    if not np.isfinite([ref, level]).all():
        raise ValueError("Finite reference and warming threshold required")
    return dict(reference_mode=mode, reference_C=ref, level_C=level)


def selection_geometry(selection, grid, domain):
    if domain not in {"output", "input"}:
        raise ValueError("Choose input or output domain")
    target = grid if domain == "output" else GridGeometry(grid.input_shape, grid.input_shape, grid.cell_size_m)
    # Explorer coordinates belong to the explicitly selected domain.
    return normalize_region({**selection, "frame": "output"}, target)


def _summary(x):
    s = moments(x)
    s["variance"] = s["sd"] ** 2
    s["upper_tail_mean95"] = empirical_tail_mean(x)
    s["quantile_ci95"] = {str(p): quantile_interval(x, p) for p in [0.05, 0.5, 0.95]}
    return s


def spread_summary(variance, mask):
    """Spatial summaries of cellwise uncertainty, not spread of a regional mean."""
    values = np.asarray(variance)[mask]
    return dict(
        mean_cell_variance=float(values.mean()),
        maximum_cell_variance=float(values.max()),
        mean_cell_sd=float(np.sqrt(values).mean()),
        rms_cell_sd=float(np.sqrt(values.mean())),
        maximum_cell_sd=float(np.sqrt(values.max())),
    )


def output_query(path, *, grid, selection, options, background, progress=None, chunk_samples=4):
    """Stream each requested native region. Never retain N complete fields."""
    canonical, bbox, mask = selection_geometry(selection, grid, "output")
    opt = settings(options, background)
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    if source.ndim != 3 or source.shape[1:] != grid.output_shape or len(source) < 2:
        raise ValueError("Invalid native temperature ensemble")
    r0, r1, c0, c1 = bbox
    n = len(source)
    shape = mask.shape
    # Bound temporary blocks independently of the native region size.
    batch = max(1, min(int(chunk_samples), 4, 8_000_000 // max(1, mask.size)))
    reference = np.full(n, background if opt["reference_mode"] == "background" else opt["reference_C"], dtype=float)
    preliminary = opt["reference_mode"] == "region_mean"
    if preliminary:
        for start in range(0, n, batch):
            block = np.asarray(source[start : start + batch, r0:r1, c0:c1])
            reference[start : start + len(block)] = block[:, mask].mean(axis=1, dtype=np.float64)
            if progress:
                progress(0.25 * min(n, start + batch) / n)
        reference[:] = reference.mean()
    mean = np.zeros(shape)
    m2 = np.zeros(shape)
    counts = np.zeros(shape, np.uint32)
    seen = 0
    parts = {}
    for start in range(0, n, batch):
        block = np.asarray(source[start : start + batch, r0:r1, c0:c1])
        size = len(block)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite native temperature values")
        if opt["reference_mode"] == "draw_mean":
            reference[start : start + size] = block[:, mask].mean(axis=1, dtype=np.float64)
        # Preserve the original float32 threshold semantics for fixed constants.
        if opt["reference_mode"] in {"background", "custom"}:
            delta = block - np.asarray(reference[start], dtype=source.dtype)
        else:
            delta = block.astype(float) - reference[start : start + size, None, None]
        values = _samples(delta, mask, grid.cell_size_m**2, opt["level_C"])
        values["spatial_variance_C2"] = delta[:, mask].var(axis=1, dtype=np.float64)
        values["spatial_sd_C"] = np.sqrt(values["spatial_variance_C2"])
        for key, x in values.items():
            parts.setdefault(key, []).append(x)
        block_mean = delta.mean(axis=0, dtype=np.float64)
        block_m2 = delta.var(axis=0, dtype=np.float64) * size
        diff = block_mean - mean
        total = seen + size
        m2 += block_m2 + diff * diff * (seen * size / total)
        mean += diff * (size / total)
        seen = total
        counts += np.sum(delta > np.asarray(opt["level_C"], dtype=delta.dtype), axis=0, dtype=np.uint32)
        if progress:
            progress((0.25 if preliminary else 0) + (0.75 if preliminary else 1) * min(n, start + batch) / n)
    samples = {key: np.concatenate(xs) for key, xs in parts.items()}
    products = dict(mean=mean, variance=m2 / (n - 1), probability=counts / n, mask=mask)
    result = dict(
        domain="output",
        selection=canonical,
        bbox=list(bbox),
        n_cells=int(mask.sum()),
        area_m2=float(mask.sum() * grid.cell_size_m**2),
        n=n,
        native_dtype=str(source.dtype),
        settings=opt,
        reference=dict(
            mode=opt["reference_mode"],
            mean_C=float(reference.mean()),
            minimum_C=float(reference.min()),
            maximum_C=float(reference.max()),
            values_C=reference.tolist(),
        ),
        samples={k: v.tolist() for k, v in samples.items()},
        statistics={k: _summary(v) for k, v in samples.items()},
        cell_spread=spread_summary(products["variance"], mask),
        events={},
        native_shape=list(grid.output_shape),
        batch_size=batch,
        definitions=dict(
            variance="Sample variance across complete realizations (N−1). SD is its square root. Variance of a regional mean differs from the average cell variance.",
            spatial_sd="For each realization, the population SD across cells in the selected region. This is within-field spatial contrast, distinct from SD of a QoI across realizations.",
            all_cells="P(minimum selected-cell anomaly > level), using aligned native fields; not a product of cell probabilities.",
            reference="region_mean is one fixed ensemble/region mean per case; draw_mean subtracts each realization's regional mean and measures within-field contrast.",
            selection="An evaluation region does not add permeability observations. Interactive selection is exploratory, without simultaneous-search coverage.",
        ),
    )
    event_level = (
        float(np.asarray(opt["level_C"], dtype=source.dtype))
        if opt["reference_mode"] in {"background", "custom"}
        else opt["level_C"]
    )
    for label, event in [
        ("all_cells", np.asarray(samples["minimum_warming_C"]) > event_level),
        ("any_cell", np.asarray(samples["maximum_warming_C"]) > event_level),
    ]:
        k = int(event.sum())
        ci = binomtest(k, n).proportion_ci(method="exact")
        result["events"][label] = dict(count=k, n=n, probability=k / n, ci95=[float(ci.low), float(ci.high)])
    return result, products


def input_query(mean_path, std_path, *, grid, selection):
    canonical, bbox, mask = selection_geometry(selection, grid, "input")
    r0, r1, c0, c1 = bbox
    mean = np.asarray(np.load(mean_path, mmap_mode="r")[r0:r1, c0:c1], dtype=float)
    var = np.asarray(np.load(std_path, mmap_mode="r")[r0:r1, c0:c1], dtype=float) ** 2
    if mean.shape != mask.shape or not np.isfinite(mean).all() or not np.isfinite(var).all():
        raise ValueError("Invalid native conditional input moments")
    result = dict(
        domain="input",
        selection=canonical,
        bbox=list(bbox),
        n_cells=int(mask.sum()),
        area_m2=float(mask.sum() * grid.cell_size_m**2),
        n=0,
        samples={},
        statistics={},
        native_shape=list(grid.input_shape),
        cell_spread=spread_summary(var, mask),
        summary=dict(
            mean_log10_k=float(mean[mask].mean()),
            mean_pointwise_variance=float(var[mask].mean()),
            maximum_pointwise_variance=float(var[mask].max()),
        ),
        definitions=dict(
            mean="Conditional mean of log10(k/m²).",
            variance="Analytical pointwise conditional log-permeability variance, not variance of the regional mean.",
            measurements="Known synthetic readings are recorded. Historical field-measurement locations cannot be reconstructed uniquely from these summaries.",
        ),
    )
    return result, dict(mean=mean, variance=var, mask=mask)


def write_products(directory, products, domain, *, display_size=384, store_native=True):
    from matplotlib import colormaps
    from PIL import Image

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if store_native:
        np.savez_compressed(directory / "native_products.npz", **products)
    h, w = products["mask"].shape
    rr = np.linspace(0, h - 1, min(h, display_size)).astype(int)
    cc = np.linspace(0, w - 1, min(w, display_size)).astype(int)
    mask = products["mask"][np.ix_(rr, cc)]
    descriptors = {}
    # Derive SD only at preview cells: no redundant native array or extra field scan.
    entries = list(products.items()) + ([("sd", products["variance"])] if "variance" in products else [])
    for name, field in entries:
        if name == "mask":
            continue
        a = field[np.ix_(rr, cc)]
        if name == "sd":
            a = np.sqrt(a)
        valid = a[mask]
        lo, hi = (
            (0.0, 1.0)
            if name == "probability"
            else (float(valid.min()), float(valid.max()))
            if len(valid)
            else (0.0, 1.0)
        )
        if hi <= lo:
            hi = lo + max(1e-12, abs(lo) * 1e-8)
        cmap = colormaps[
            "coolwarm"
            if name == "mean" and domain == "output"
            else "viridis"
            if domain == "input" and name == "mean"
            else "Blues"
            if name in {"variance", "sd"}
            else "Purples"
        ]
        rgba = cmap(np.clip((a - lo) / (hi - lo), 0, 1))
        rgba[..., 3] = mask
        Image.fromarray(np.round(rgba[::-1] * 255).astype(np.uint8)).save(directory / (name + ".png"))
        descriptors[name] = dict(
            file=name + ".png",
            limits=[lo, hi],
            unit="probability"
            if name == "probability"
            else "°C²"
            if name == "variance" and domain == "output"
            else "(log10 k)²"
            if name == "variance"
            else "°C"
            if domain == "output"
            else "log10(k/m²)",
            palette=[cmap(v).tolist() if hasattr(cmap(v), "tolist") else list(cmap(v)) for v in np.linspace(0, 1, 17)],
        )
    return descriptors


def find_clusters(products, base, options, *, cell_size_m, path=None, progress=None):
    rule = options.get("rule", "probability")
    direction = options.get("direction", "above")
    if rule not in {"mean", "variance", "probability"} or rule not in products or direction not in {"above", "below"}:
        raise ValueError("Invalid cluster rule")
    level = float(options.get("cutoff", 0.95 if rule == "probability" else 0.01))
    min_cells = int(options.get("min_cells", 10))
    maximum = int(options.get("max_clusters", 20))
    connectivity = int(options.get("connectivity", 4))
    if not np.isfinite(level) or min_cells < 1 or not 1 <= maximum <= 30 or connectivity not in {4, 8}:
        raise ValueError("Invalid cluster limits")
    valid = products["mask"] & ((products[rule] > level) if direction == "above" else (products[rule] < level))
    labels, count = ndimage.label(valid, structure=ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2))
    sizes = np.bincount(labels.ravel())
    ids = [i for i in np.argsort(sizes[1:])[::-1] + 1 if sizes[i] >= min_cells][:maximum]
    remap = np.zeros(count + 1, np.int32)
    remap[ids] = np.arange(1, len(ids) + 1)
    labels = remap[labels]
    rows = []
    r0, _, c0, _ = base["bbox"]
    for j, old in enumerate(ids, 1):
        yy, xx = np.where(labels == j)
        m = labels == j
        rows.append(
            dict(
                id=j,
                n_cells=int(sizes[old]),
                area_m2=float(sizes[old] * cell_size_m**2),
                centroid_row=float(yy.mean() + r0 + 0.5),
                centroid_col=float(xx.mean() + c0 + 0.5),
                bbox=[int(yy.min() + r0), int(yy.max() + r0 + 1), int(xx.min() + c0), int(xx.max() + c0 + 1)],
                minimum_mean=float(products["mean"][m].min()),
                mean_pointwise_variance=float(products["variance"][m].mean()),
                maximum_pointwise_variance=float(products["variance"][m].max()),
                joint=None,
            )
        )
    if options.get("joint") and base["domain"] == "output" and rows:
        if path is None:
            raise ValueError("Native fields required for joint cluster events")
        source = np.load(path, mmap_mode="r")
        r0, r1, c0, c1 = base["bbox"]
        flat = labels.ravel()
        pixels = np.flatnonzero(flat)
        order = pixels[np.argsort(flat[pixels], kind="stable")]
        starts = np.r_[0, np.cumsum(np.bincount(flat[pixels])[1:])[:-1]]
        counts = np.zeros(len(rows), int)
        ref = base["reference"]
        threshold = base["settings"]["level_C"]
        for i in range(0, len(source), 4):
            block = np.asarray(source[i : i + 4, r0:r1, c0:c1])
            d = (
                block - np.asarray(ref["mean_C"], dtype=block.dtype)
                if ref["mode"] in {"background", "custom"}
                else block.astype(float) - np.asarray(ref["values_C"][i : i + len(block)])[:, None, None]
            )
            mins = np.minimum.reduceat(d.reshape(len(block), -1)[:, order], starts, axis=1)
            counts += (mins > np.asarray(threshold, dtype=d.dtype)).sum(axis=0)
            if progress:
                progress(min(i + 4, len(source)) / len(source))
        for row, k in zip(rows, counts, strict=False):
            ci = binomtest(int(k), base["n"]).proportion_ci(method="exact")
            row["joint"] = dict(
                count=int(k), n=base["n"], probability=float(k / base["n"]), ci95=[float(ci.low), float(ci.high)]
            )
    return dict(
        rule=rule,
        direction=direction,
        cutoff=level,
        connectivity=connectivity,
        min_cells=min_cells,
        clusters=rows,
        total_eligible_components=int(sum(sizes[1:] >= min_cells)),
        interpretation="Connected components of an empirical cellwise statistic. Joint all-cell probabilities use aligned realizations and are exploratory after selecting clusters.",
    ), labels


def plan_measurements(grid, selection, law, observed, steps=5):
    """Greedy maximum-variance design on <=4096 native probe cells, not inversion."""
    from ..sampling.controlled_fields import KnownMeanConditioner
    from ..sampling.gstools_reference import GSToolsReferenceSpec

    if not 1 <= int(steps) <= 10:
        raise ValueError("Choose one to ten prospective measurements")
    _, bbox, mask = selection_geometry(selection, grid, "input")
    r0, r1, c0, c1 = bbox
    rr = np.unique(np.linspace(r0, r1 - 1, min(64, r1 - r0)).astype(int))
    cc = np.unique(np.linspace(c0, c1 - 1, min(64, c1 - c0)).astype(int))
    yy, xx = np.meshgrid(rr, cc, indexing="ij")
    q = np.column_stack((yy.ravel(), xx.ravel()))
    q = q[mask[q[:, 0] - r0, q[:, 1] - c0]]
    if not len(q):
        # A thin polygon can fall between all coarse probes; retain one valid cell.
        y, x = np.unravel_index(int(np.argmax(mask)), mask.shape)
        q = np.array([[y + r0, x + c0]])
    spec = GSToolsReferenceSpec(**law["covariance"])
    system = KnownMeanConditioner(
        grid.input_shape,
        spec,
        np.asarray(observed, dtype=int).reshape(-1, 2),
        mean_log10=law["mean_log10_k"],
        cell_size_m=grid.cell_size_m,
    )
    features = np.concatenate([system.features(q[i : i + 512]) for i in range(0, len(q), 512)])
    variance = spec.sigma_R**2 * np.maximum(1 - np.sum(features * features, axis=1), 0)
    initial = float(variance.mean())
    vectors = []
    chosen = []
    trajectory = []
    for step in range(int(steps)):
        k = int(np.argmax(variance))
        v = float(variance[k])
        if v < spec.sigma_R**2 * 1e-11:
            break
        offset = (q - q[k]) * grid.cell_size_m
        cov = spec.sigma_R**2 * (spec.correlation(offset[:, 0], offset[:, 1]) - features @ features[k])
        if vectors:
            w = np.column_stack(vectors)
            cov -= w @ w[k]
        vector = cov / np.sqrt(v)
        vectors.append(vector)
        variance = np.maximum(variance - vector * vector, 0)
        variance[k] = 0
        chosen.append(dict(step=step + 1, row=int(q[k, 0]), column=int(q[k, 1]), variance_before=v))
        trajectory.append(float(variance.mean()))
    return dict(
        candidates=chosen,
        probe_cells=len(q),
        initial_mean_variance=initial,
        remaining_mean_variance=trajectory,
        method="Greedy maximum conditional variance on a bounded native probe grid, with exact noiseless Gaussian covariance updates at probes. A heuristic for new measurements, not globally optimal placement or historical-location reconstruction.",
        limitation="Unknown future readings do not update the conditional mean or LGCNN output. Reported reductions concern input log-permeability variance only.",
    )
