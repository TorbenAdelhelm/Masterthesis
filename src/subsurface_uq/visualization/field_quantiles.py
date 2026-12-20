"""Empirical regional input ranks and matched output fields, without inference.

Input statistics use the actual saved log10(K) sites; output QoIs remain native
reductions. Map moments use explicitly listed output display probes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .spatial_explorer import selection_geometry

METRICS = {
    "rms_deviation": ("RMS deviation from the ensemble mean", "log10(k/m²)"),
    "spatial_sd": ("Within-field spatial SD", "log10(k/m²)"),
    "spatial_variance": ("Within-field spatial variance", "(log10 k)²"),
}


def input_geometry(selection, grid):
    """Rectangles need no native-domain mesh just to select preview sites."""
    if isinstance(selection, dict) and selection.get("type") == "rectangle":
        p = np.asarray(selection.get("vertices"), float)
        if p.shape != (2, 2) or not np.isfinite(p).all():
            raise ValueError("Two finite input rectangle vertices required")
        p = np.round(p, 6)
        lo = p.min(axis=0)
        hi = p.max(axis=0)
        h, w = grid.input_shape
        if (lo < 0).any() or (hi > [w, h]).any() or (hi <= lo).any():
            raise ValueError("Rectangle must be inside the input grid with positive area")
        c0, r0 = np.maximum(0, np.ceil(lo - 0.5).astype(int))
        c1, r1 = np.minimum([w, h], np.ceil(hi - 0.5).astype(int))
        if r1 <= r0 or c1 <= c0:
            raise ValueError("Input rectangle contains no native cell centres")
        return (
            dict(type="rectangle", frame="output", vertices=[lo.tolist(), hi.tolist()]),
            (int(r0), int(r1), int(c0), int(c1)),
            None,
            int((r1 - r0) * (c1 - c0)),
        )
    canonical, bbox, mask = selection_geometry(selection, grid, "input")
    return canonical, bbox, mask, int(mask.sum())


def options(value, grid):
    metric = value.get("metric", "rms_deviation")
    if metric not in METRICS:
        raise ValueError("Choose a regional input ranking statistic")
    ps = np.asarray(value.get("quantiles", [0.5, 0.75, 0.99]), float)
    if (
        ps.ndim != 1
        or not 1 <= len(ps) <= 5
        or not np.isfinite(ps).all()
        or (ps < 0).any()
        or (ps > 1).any()
        or len(set(ps)) != len(ps)
    ):
        raise ValueError("Choose 1–5 distinct quantiles between 0 and 1")
    width = float(value.get("band_width", 0.1))
    size = value.get("display_size", 192)
    if not np.isfinite(width) or not 0.02 <= width <= 0.5 or isinstance(size, bool) or size not in {96, 192, 384}:
        raise ValueError("Quantile band width must be .02–.5; map size 96, 192 or 384")
    shape = grid.input_shape
    selection = value.get("input_selection", dict(type="rectangle", vertices=[[0, 0], [shape[1], shape[0]]]))
    canonical, _, _, _ = input_geometry(selection, grid)
    return dict(
        metric=metric,
        quantiles=sorted(ps.tolist()),
        band_width=width,
        display_size=int(size),
        input_selection=canonical,
    )


def input_region(previews, grid, selection):
    _, bbox, mask, native_cells = input_geometry(selection, grid)
    r0, r1, c0, c1 = bbox
    rr = np.linspace(0, grid.input_shape[0] - 1, previews.shape[1]).astype(int)
    cc = np.linspace(0, grid.input_shape[1] - 1, previews.shape[2]).astype(int)
    rows, cols = np.meshgrid(rr, cc, indexing="ij")
    valid = (rows >= r0) & (rows < r1) & (cols >= c0) & (cols < c1)
    if mask is not None:
        points = np.where(valid)
        valid[points] = mask[rows[points] - r0, cols[points] - c0]
    if not valid.any():
        raise ValueError(
            "Input region contains no saved preview sites. Enlarge the region; unsaved detail cannot be reconstructed from a preview."
        )
    return np.asarray(previews[:, valid], float), dict(
        n_sites=int(valid.sum()),
        native_cells=native_cells,
        area_m2=float(native_cells * grid.cell_size_m**2),
        bbox=list(bbox),
        sites=np.column_stack((rows[valid], cols[valid])).tolist(),
    )


def ranks(values, ps, width):
    """Value-based bands include all boundary ties; closest real draw is stable."""
    values = np.asarray(values, float)
    groups = []
    for p in ps:
        q = float(np.quantile(values, p))
        lo = max(0.0, p - width / 2)
        hi = min(1.0, p + width / 2)
        limits = np.quantile(values, [lo, hi])
        ids = np.flatnonzero((values >= limits[0]) & (values <= limits[1]))
        sample = int(np.argmin(abs(values - q)))
        # Tiny ensembles/narrow bands can contain no actual order statistic.
        # Fall back explicitly to the nearest observed draw, never invent fields.
        fallback = not len(ids)
        if fallback:
            ids = np.array([sample])
        groups.append(
            dict(
                quantile=float(p),
                value=q,
                representative_index=sample,
                representative_value=float(values[sample]),
                representative_ecdf=float(np.mean(values <= values[sample])),
                band_probability=[lo, hi],
                band_value_limits=limits.tolist(),
                indices=ids.tolist(),
                n=len(ids),
                tail_count=int(np.count_nonzero(values >= q)),
                nearest_draw_fallback=fallback,
                small_group=len(ids) < 30,
            )
        )
    return groups


class Moments:
    def __init__(self, shape):
        self.n = 0
        self.mean = np.zeros(shape)
        self.m2 = np.zeros(shape)
        self.exceed = np.zeros(shape, np.uint32)

    def add(self, a, level):
        a = np.asarray(a, float)
        self.n += 1
        d = a - self.mean
        self.mean += d / self.n
        self.m2 += d * (a - self.mean)
        self.exceed += a > level

    def fields(self):
        return dict(
            mean=self.mean,
            sd=np.sqrt(np.maximum(self.m2 / (self.n - 1), 0.0)) if self.n > 1 else None,
            probability=self.exceed / self.n,
        )


def analyze(previews, temperature_path, base, grid, value, *, progress=None):
    opt = options(value, grid)
    x, region = input_region(previews, grid, opt["input_selection"])
    if len(previews) != base["n"] or len(previews) < 2:
        raise ValueError("Complete paired ensembles required")
    if opt["metric"].startswith("spatial_"):
        if x.shape[1] < 2:
            raise ValueError(
                "Spatial SD/variance needs at least two saved input sites; enlarge the region or choose RMS deviation"
            )
        scores = x.std(axis=1) if opt["metric"] == "spatial_sd" else x.var(axis=1)
    else:
        scores = np.sqrt(np.mean((x - x.mean(axis=0)) ** 2, axis=1))
    groups = ranks(scores, opt["quantiles"], opt["band_width"])
    size = opt["display_size"]
    shape = grid.output_shape
    rr = np.linspace(0, shape[0] - 1, min(shape[0], size)).astype(int)
    cc = np.linspace(0, shape[1] - 1, min(shape[1], size)).astype(int)
    source = np.load(temperature_path, mmap_mode="r", allow_pickle=False)
    if source.shape != (base["n"], *shape):
        raise ValueError("Native output ensemble differs from the paired analysis")
    states = [Moments((len(rr), len(cc))) for _ in range(len(groups) + 1)]
    representatives = {}
    native = {}
    level = base["settings"]["level_C"]
    fixed = base["reference"]["mode"] in {"background", "custom"}
    refs = base["reference"]["values_C"]
    native_level = float(np.asarray(level, dtype=source.dtype)) if fixed else level
    membership = [set(g["indices"]) for g in groups]
    wanted = {g["representative_index"] for g in groups}
    for i, field in enumerate(source):
        raw = np.asarray(field[np.ix_(rr, cc)])
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite sampled output field")
        delta = raw - np.asarray(refs[i], dtype=raw.dtype) if fixed else raw.astype(float) - refs[i]
        states[0].add(delta, native_level)
        for j, ids in enumerate(membership, 1):
            if i in ids:
                states[j].add(delta, native_level)
        if i in wanted:
            representatives[i] = dict(
                input=np.asarray(previews[i], float), temperature=raw.astype(float), excess=delta.astype(float)
            )
            native[i] = np.asarray(field).copy()  # <=5 native outputs, not an ensemble
        if progress:
            progress((i + 1) / len(source))
    baseline = states[0].fields()
    baseline["input"] = np.asarray(previews, dtype=float).mean(axis=0)
    products = {"baseline": baseline, "representatives": representatives, "groups": [], "native": native}
    for g, state in zip(groups, states[1:], strict=False):
        fields = state.fields()
        fields["input"] = np.asarray(previews[g["indices"]], float).mean(axis=0)
        fields["difference"] = fields["mean"] - baseline["mean"]
        products["groups"].append(fields)
    for fields in representatives.values():
        fields["difference"] = fields["excess"] - baseline["mean"]
    result = dict(
        schema="paired-field-quantiles-v1",
        n=len(previews),
        options=opt,
        input_region=region,
        scores=scores.tolist(),
        metric=dict(id=opt["metric"], label=METRICS[opt["metric"]][0], unit=METRICS[opt["metric"]][1]),
        groups=groups,
        constant_statistic=bool(np.ptp(scores) <= 1e-12),
        output_shape=list(shape),
        display_rows=rr.tolist(),
        display_columns=cc.tolist(),
        definitions=dict(
            quantile="Linear interpolation of the empirical scalar input-statistic distribution. Maps show the nearest existing paired draw, not a cellwise quantile field.",
            metric="Spatial SD/variance describes contrast within one log-permeability field (population divisor). RMS deviation describes its departure from the pointwise ensemble mean. Neither is that field’s own pointwise uncertainty.",
            bands="Value bands use the stated quantile bounds, clipped at 0 and 1, with all ties included. Overlapping bands share draws. Small groups give unstable SD and risk estimates.",
            maps="Input maps/statistics use saved numerical preview sites. Output statistical maps use the listed native display probes; regional QoIs reuse all native selected cells. Individual native output PNGs are also available.",
            interpretation="Observational comparison of complete paired realizations. Other input regions vary too; this does not isolate a causal effect or change the input law. Groups are selected adaptively.",
        ),
    )
    return result, products


def raster(path, a, limits, palette):
    from matplotlib import colormaps
    from PIL import Image

    lo, hi = limits
    v = np.asarray(a, float)
    rgba = colormaps[palette](np.clip((v - lo) / (hi - lo), 0, 1))
    Image.fromarray(np.round(rgba[::-1] * 255).astype(np.uint8)).save(path)


def write_products(folder, result, products):
    """One shared scale per physical quantity; signed differences centred on 0."""
    from matplotlib import colormaps

    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    rows = [products["baseline"], *products["groups"], *products["representatives"].values()]
    categories = dict(
        input=("viridis", "log10(k/m²)"),
        temperature=("coolwarm", "°C"),
        mean=("coolwarm", "°C excess"),
        excess=("coolwarm", "°C excess"),
        sd=("Blues", "°C"),
        difference=("coolwarm", "°C"),
        probability=("Purples", "probability"),
    )
    scales = {}
    for key, (palette, unit) in categories.items():
        arrays = [r[key] for r in rows if r.get(key) is not None]
        if key == "temperature":
            arrays += list(products["native"].values())
        lo = min((float(a.min()) for a in arrays), default=0.0)
        hi = max((float(a.max()) for a in arrays), default=1.0)
        if key == "difference":
            hi = max(abs(lo), abs(hi), 1e-12)
            lo = -hi
        elif key == "probability":
            lo, hi = 0.0, 1.0
        elif key == "sd":
            lo = 0.0
        if hi <= lo:
            hi = lo + max(1e-12, abs(lo) * 1e-8)
        scales[key] = dict(
            limits=[lo, hi],
            unit=unit,
            palette=[list(colormaps[palette](v)) for v in np.linspace(0, 1, 17)],
            cmap=palette,
        )
    arrays = {}

    def save(name, fields):
        desc = {}
        for key, a in fields.items():
            if a is None:
                continue
            spec = scales[key]
            filename = f"{name}-{key}.png"
            raster(folder / filename, a, spec["limits"], spec["cmap"])
            desc[key] = dict(file=filename, **{k: spec[k] for k in ["limits", "unit", "palette"]})
            arrays[f"{name}_{key}"] = a.astype(np.float32)
        return desc

    result["baseline_maps"] = save("baseline", products["baseline"])
    for i, (g, fields) in enumerate(zip(result["groups"], products["groups"], strict=False)):
        g["maps"] = save(f"band{i}", fields)
        idx = g["representative_index"]
        g["representative_maps"] = save(f"draw{idx}", products["representatives"][idx])
        filename = f"draw{idx}-native-temperature.png"
        spec = scales["temperature"]
        raster(folder / filename, products["native"][idx], spec["limits"], spec["cmap"])
        g["native_temperature"] = dict(file=filename, limits=spec["limits"], unit="°C", shape=result["output_shape"])
    # Retain only display-grid arrays; no duplication of native numerical fields.
    np.savez_compressed(
        folder / "quantile_maps.npz",
        **arrays,
        input_sites=np.asarray(result["input_region"]["sites"]),
        output_rows=np.asarray(result["display_rows"]),
        output_columns=np.asarray(result["display_columns"]),
    )
    result["numeric_file"] = "quantile_maps.npz"
    return result


def descriptors(result):
    yield from result["baseline_maps"].values()
    for g in result["groups"]:
        yield from g["maps"].values()
        yield from g["representative_maps"].values()
        yield g["native_temperature"]
