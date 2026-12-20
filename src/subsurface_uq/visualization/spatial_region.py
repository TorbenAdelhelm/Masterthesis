"""Native-cell QoIs for user-defined receptors and regions; no model inference."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .study_dashboard import empirical_tail_mean, moments, quantile_interval, scalar_analysis


@dataclass(frozen=True)
class GridGeometry:
    input_shape: tuple
    output_shape: tuple
    cell_size_m: float

    def __post_init__(self):
        if len(self.input_shape) != 2 or len(self.output_shape) != 2:
            raise ValueError("Two-dimensional input/output grids are required")
        if any(not isinstance(n, (int, np.integer)) or n < 1 for n in [*self.input_shape, *self.output_shape]):
            raise ValueError("Grid dimensions must be positive integers")
        if any(i < o or (i - o) % 2 for i, o in zip(self.input_shape, self.output_shape, strict=False)):
            raise ValueError("The recorded study must have a symmetric, cell-aligned output crop")
        if not math.isfinite(self.cell_size_m) or self.cell_size_m <= 0:
            raise ValueError("Positive cell size required")

    @property
    def offset(self):
        return tuple((i - o) // 2 for i, o in zip(self.input_shape, self.output_shape, strict=False))

    def metadata(self):
        return dict(
            input_shape=list(self.input_shape),
            output_shape=list(self.output_shape),
            offset_rows_cols=list(self.offset),
            cell_size_m=self.cell_size_m,
            convention="Vertices [column,row] in cell-edge coordinates; row 0 is displayed at the bottom. Cells selected by their centers.",
        )


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersects(a, b, c, d):
    # Includes touching non-adjacent segments, avoiding ambiguous self-touching ROIs.
    if (
        max(a[0], b[0]) < min(c[0], d[0])
        or max(c[0], d[0]) < min(a[0], b[0])
        or max(a[1], b[1]) < min(c[1], d[1])
        or max(c[1], d[1]) < min(a[1], b[1])
    ):
        return False
    return _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0


def normalize_region(selection, grid):
    """Return output-grid geometry and its exact native-cell mask and bbox."""
    if not isinstance(selection, dict) or selection.get("type") not in {"point", "rectangle", "polygon"}:
        raise ValueError("Choose a point, rectangle or polygon")
    kind = selection["type"]
    frame = selection.get("frame", "output")
    if frame not in {"input", "output"}:
        raise ValueError("Coordinate frame must be input or output")
    points = np.asarray(selection.get("vertices"), dtype=float)
    expected = 1 if kind == "point" else 2 if kind == "rectangle" else None
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or not np.isfinite(points).all()
        or not 1 <= len(points) <= 128
        or (expected and len(points) != expected)
    ):
        raise ValueError("Invalid selection coordinates")
    if frame == "input":
        points = points - np.asarray(grid.offset[::-1])
    h, w = grid.output_shape
    if np.any(points < 0) or np.any(points[:, 0] > w) or np.any(points[:, 1] > h):
        raise ValueError(
            "Temperature data exist only inside the highlighted output window. Move the entire selection inside it."
        )
    points = np.round(points, 6)
    if kind == "point":
        col, row = np.floor(points[0]).astype(int)
        if row >= h or col >= w:
            raise ValueError("Receptor lies outside the output grid")
        return (
            dict(type=kind, frame="output", vertices=[[float(col) + 0.5, float(row) + 0.5]]),
            (int(row), int(row) + 1, int(col), int(col) + 1),
            np.ones((1, 1), bool),
        )
    if kind == "rectangle":
        lo = points.min(axis=0)
        hi = points.max(axis=0)
        if np.any(hi <= lo):
            raise ValueError("Draw a rectangle with positive width and height")
        points = np.array([lo, hi])
    else:
        if len(points) > 3 and np.array_equal(points[0], points[-1]):
            points = points[:-1]
        if len(points) < 3 or len(np.unique(points, axis=0)) != len(points):
            raise ValueError("A polygon needs at least three distinct vertices")
        if (
            abs(np.dot(points[:, 0], np.roll(points[:, 1], -1)) - np.dot(points[:, 1], np.roll(points[:, 0], -1)))
            < 1e-9
        ):
            raise ValueError("Polygon area is zero")
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                if j == i + 1 or (i == 0 and j == len(points) - 1):
                    continue
                if _intersects(points[i], points[(i + 1) % len(points)], points[j], points[(j + 1) % len(points)]):
                    raise ValueError("Polygon edges must not cross or touch themselves")
        lo = points.min(axis=0)
        hi = points.max(axis=0)
    c0 = max(0, int(np.ceil(lo[0] - 0.5)))
    c1 = min(w, int(np.floor(hi[0] - 0.5)) + 1)
    r0 = max(0, int(np.ceil(lo[1] - 0.5)))
    r1 = min(h, int(np.floor(hi[1] - 0.5)) + 1)
    if r1 <= r0 or c1 <= c0:
        raise ValueError("Selection contains no native cell centers; enlarge it or choose a point")
    x, y = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
    if kind == "rectangle":
        mask = (x >= lo[0]) & (x < hi[0]) & (y >= lo[1]) & (y < hi[1])
    else:
        mask = np.zeros(x.shape, bool)
        edge = np.zeros_like(mask)
        for a, b in zip(points, np.roll(points, -1, axis=0), strict=False):
            cross = (x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0])
            edge |= (
                (abs(cross) < 1e-9)
                & (x >= min(a[0], b[0]))
                & (x <= max(a[0], b[0]))
                & (y >= min(a[1], b[1]))
                & (y <= max(a[1], b[1]))
            )
            if a[1] != b[1]:
                mask ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
        mask |= edge
    if not mask.any():
        raise ValueError("Selection contains no native cell centers")
    return dict(type=kind, frame="output", vertices=points.tolist()), (r0, r1, c0, c1), mask


def normalize_criteria(value):
    result = dict(
        temperature_qoi=value.get("temperature_qoi", "maximum_warming_C"),
        direction=value.get("direction", "upper"),
        event=value.get("event", "temperature"),
    )
    if (
        result["temperature_qoi"] not in {"mean_warming_C", "maximum_warming_C", "minimum_warming_C"}
        or result["direction"] not in {"upper", "lower"}
        or result["event"] not in {"temperature", "area", "either", "both"}
    ):
        raise ValueError("Unknown quantity, direction or risk event")
    defaults = dict(temperature_limit_C=0.1, area_threshold_C=1.0, fraction_limit=0.1, probability_budget=0.05)
    for k, d in defaults.items():
        result[k] = float(value.get(k, d))
        if not math.isfinite(result[k]):
            raise ValueError("Decision limits must be finite")
    if not 0 <= result["fraction_limit"] <= 1 or not 0 < result["probability_budget"] < 1:
        raise ValueError("Affected fraction must be in [0,1]; probability budget in (0,1)")
    return result


def _samples(delta, mask, cell_area, threshold):
    values = delta[:, mask]
    excess = np.maximum(values - np.asarray(threshold, dtype=values.dtype), 0)
    area = np.count_nonzero(values > np.asarray(threshold, dtype=values.dtype), axis=1) * cell_area
    return dict(
        mean_warming_C=values.mean(axis=1, dtype=np.float64),
        maximum_warming_C=values.max(axis=1).astype(float),
        minimum_warming_C=values.min(axis=1).astype(float),
        warming_area_m2=area.astype(float),
        warming_fraction=area / (mask.sum() * cell_area),
        integrated_excess_C_m2=excess.sum(axis=1, dtype=np.float64) * cell_area,
    )


def region_analysis(
    path, *, grid, selection, criteria, background, truth_path=None, progress=None, chunk_samples=8, preview_size=192
):
    canonical, bbox, mask = normalize_region(selection, grid)
    criteria = normalize_criteria(criteria)
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        source.ndim != 3
        or tuple(source.shape[1:]) != tuple(grid.output_shape)
        or len(source) < 2
        or not np.issubdtype(source.dtype, np.floating)
    ):
        raise ValueError("Native ensemble has an incompatible output grid")
    r0, r1, c0, c1 = bbox
    n = len(source)
    cell_area = grid.cell_size_m**2
    rr = np.linspace(0, r1 - r0 - 1, min(preview_size, r1 - r0)).astype(int)
    cc = np.linspace(0, c1 - c0 - 1, min(preview_size, c1 - c0)).astype(int)
    preview = np.empty((n, len(rr), len(cc)), dtype=source.dtype)
    sample_parts = {}
    for start in range(0, n, chunk_samples):
        stop = min(n, start + chunk_samples)
        block = np.asarray(source[start:stop, r0:r1, c0:c1])
        if not np.isfinite(block).all():
            raise ValueError("Native temperatures contain nonfinite values")
        delta = block - np.asarray(background, dtype=source.dtype)
        for name, values in _samples(delta, mask, cell_area, criteria["area_threshold_C"]).items():
            sample_parts.setdefault(name, []).append(values)
        preview[start:stop] = delta[:, rr[:, None], cc]
        if progress:
            progress(stop / n)
    samples = {name: np.concatenate(parts) for name, parts in sample_parts.items()}
    truth = {}
    if truth_path is not None and Path(truth_path).is_file():
        field = np.load(truth_path, mmap_mode="r", allow_pickle=False)
        if field.shape != tuple(grid.output_shape):
            raise ValueError("Hidden reference has an incompatible output grid")
        d = np.asarray(field[r0:r1, c0:c1]) - np.asarray(background, dtype=field.dtype)
        truth = {k: float(v[0]) for k, v in _samples(d[None], mask, cell_area, criteria["area_threshold_C"]).items()}
    statistics = {}
    for name, x in samples.items():
        if name in truth:
            statistics[name] = scalar_analysis(x, truth[name], [50, 100, 250, n])
        else:
            statistics[name] = dict(
                **moments(x),
                upper_tail_mean95=empirical_tail_mean(x),
                lower_tail_mean05=empirical_tail_mean(x, upper=False),
                quantile_ci95={str(p): quantile_interval(x, p) for p in [0.05, 0.5, 0.95]},
            )
    limit = criteria["temperature_limit_C"]
    if criteria["temperature_qoi"] != "mean_warming_C":
        limit = float(np.asarray(limit, dtype=source.dtype))
    x = samples[criteria["temperature_qoi"]]
    local = x > limit if criteria["direction"] == "upper" else x < limit
    extent = samples["warming_area_m2"] > criteria["fraction_limit"] * mask.sum() * cell_area
    masks = dict(temperature=local, area=extent, either=local | extent, both=local & extent)
    risks = {}
    for name, event in masks.items():
        k = int(event.sum())
        ci = binomtest(k, n).proportion_ci(method="exact")
        loss = np.maximum(x - limit, 0) if criteria["direction"] == "upper" else np.maximum(limit - x, 0)
        risks[name] = dict(
            count=k,
            n=n,
            probability=k / n,
            ci95=[float(ci.low), float(ci.high)],
            indices=np.flatnonzero(event).tolist(),
        )
        if name == "temperature":
            risks[name].update(
                expected_excess_C=float(loss.mean()),
                excess_mcse_C=float(loss.std(ddof=1) / np.sqrt(n)),
                conditional_excess_C=float(loss[event].mean()) if k else None,
            )
    selected = masks[criteria["event"]]
    k = int(selected.sum())
    preview64 = preview.astype(float)
    maps = dict(
        mean=preview64.mean(axis=0),
        sd=preview64.std(axis=0, ddof=1),
        probability=(preview > np.asarray(criteria["area_threshold_C"], dtype=source.dtype)).mean(axis=0),
    )
    if k:
        maps["conditional"] = preview64[selected].mean(axis=0)
        maps["difference"] = maps["conditional"] - maps["mean"]
    if k >= 2:
        maps["mcse"] = preview64[selected].std(axis=0, ddof=1) / np.sqrt(k)
    result = dict(
        selection=canonical,
        bbox=list(bbox),
        n_cells=int(mask.sum()),
        area_m2=int(mask.sum()) * cell_area,
        geometry=grid.metadata(),
        criteria=criteria,
        n=n,
        statistics=statistics,
        samples={k: v.tolist() for k, v in samples.items()},
        risks=risks,
        preview_shape=[len(rr), len(cc)],
        native_dtype=str(source.dtype),
        definitions=dict(
            mean="Mean signed warming over selected native cells.",
            maximum="Maximum warming among selected cells.",
            extent="Area of all selected cells with native warming strictly above the area threshold; no connectivity claim.",
            conditioning="Risk-conditioned maps select complete realizations by the declared event. Spatial selection does not add permeability observations.",
            precision="MC intervals concern estimation under this fixed field law; adaptively choosing regions has no simultaneous-search guarantee.",
            reference="Optional hidden reference uses the same LGCNN, not independent physics.",
        ),
    )
    return result, maps, mask[np.ix_(rr, cc)], rr + r0, cc + c0


def write_region_maps(directory, maps, mask, rows, cols):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps

    directory = Path(directory)
    descriptors = {}
    labels = dict(
        mean="Mean warming",
        sd="Temperature SD",
        probability="Cell exceedance probability",
        conditional="Event-conditioned mean warming",
        difference="Conditional minus unconditional mean",
        mcse="MCSE of conditional mean",
    )
    if mask.any():
        for name, a in maps.items():
            lo, hi = float(a[mask].min()), float(a[mask].max())
            if name == "probability":
                lo, hi = 0.0, 1.0
            if name == "difference":
                lo, hi = -max(abs(lo), abs(hi)), max(abs(lo), abs(hi))
            if hi <= lo:
                hi = lo + 1e-8
            cmap = "coolwarm" if name == "difference" else "viridis"
            rgba = colormaps[cmap](np.clip((a - lo) / (hi - lo), 0, 1))
            rgba[..., 3] = mask.astype(float)
            plt.imsave(directory / (name + ".png"), rgba[::-1])
            descriptors[name] = dict(
                label=labels[name],
                limits=[lo, hi],
                unit="probability" if name == "probability" else "°C",
                palette=[matplotlib.colors.to_hex(colormaps[cmap](v)) for v in np.linspace(0, 1, 17)],
            )
    np.savez_compressed(directory / "maps.npz", **maps, mask=mask, rows=rows, cols=cols)
    return descriptors


def request_key(case_id, selection, criteria, fingerprint):
    return sha256(
        json.dumps(
            dict(version=1, case=case_id, selection=selection, criteria=criteria, fingerprint=fingerprint),
            sort_keys=True,
        ).encode()
    ).hexdigest()
