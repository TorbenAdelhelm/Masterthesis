"""Compare verified PFLOTRAN fields on the same physical pump region."""
from __future__ import annotations

import re

import h5py
import numpy as np


def velocity_names(group):
    """Preserve native velocity units. Never substitute a Darcy-law estimate."""
    components = {}
    for key in group:
        match = re.fullmatch(r"Liquid ([XY])[- ]Velocity \[([^\]]+)\]", key, re.I)
        if match:
            axis, unit = match.groups()
            if axis.upper() in components:
                raise ValueError(f"Ambiguous velocity component in {list(group)}")
            components[axis.upper()] = (key, unit)
    if not components:
        return None
    if len(components) != 2 or components["X"][1] != components["Y"][1]:
        raise ValueError(f"Missing component or inconsistent velocity units in {list(group)}")
    return components["X"][0], components["Y"][0], components["X"][1]


def read_roi(path, snapshot, temperature, cell_m, regions):
    """Compute derivatives on each native mesh before extracting the aligned ROI."""
    def roi(a):
        return regions(a)["roi"].copy()

    with h5py.File(path / "pflotran.h5", "r") as f:
        group = f[snapshot["snapshot"]]

        def field(name):
            a = np.asarray(group[name], dtype=float)
            if a.size != temperature.size or not np.isfinite(a).all():
                raise ValueError(f"{path}: invalid {name}")
            return a.reshape(temperature.shape)

        pressure = field("Liquid Pressure [Pa]")
        gy, gx = np.gradient(pressure, cell_m)
        fields = dict(temperature_C=roi(temperature), pressure_Pa=roi(pressure),
                      permeability_m2=roi(field(snapshot["permeability_datasets"][0])),
                      dp_dx_Pa_m=roi(gx), dp_dy_Pa_m=roi(gy))
        names = velocity_names(group)
        if names is None:
            return fields, None
        x, y, unit = names
        fields["vx"], fields["vy"] = roi(field(x)), roi(field(y))
        fields["speed"] = np.hypot(fields["vx"], fields["vy"])
        return fields, unit


def rmse(a):
    return float(np.sqrt(np.mean(np.square(a))))


def relative_rmse_pct(error, reference):
    scale = rmse(reference)
    return 100 * rmse(error) / scale if scale else None


def plume_metrics(t, reference, cell_m, background):
    """Area and spatial agreement use the same set of cells in both runs."""
    result = {}
    for anomaly, tag in ((0.5, "05"), (1., "10")):
        a = t > background + anomaly
        b = reference > background + anomaly
        count, target = int(a.sum()), int(b.sum())
        union = int((a | b).sum())
        result[f"area_{tag}_m2"] = count * cell_m**2
        result[f"ref_area_{tag}_m2"] = target * cell_m**2
        result[f"area_change_{tag}_pct"] = 100 * (count - target) / target if target else None
        result[f"disagreement_{tag}_m2"] = int((a ^ b).sum()) * cell_m**2
        result[f"iou_{tag}"] = int((a & b).sum()) / union if union else None
    return result


def compare(a, b):
    """Candidate minus reference. Angles are undefined at stagnation points."""
    delta = {key: a[key] - b[key] for key in a.keys() & b.keys()}
    delta["gradient_error_Pa_m"] = np.hypot(delta["dp_dx_Pa_m"], delta["dp_dy_Pa_m"])
    metrics = dict(
        permeability_max_abs_m2=float(np.abs(delta["permeability_m2"]).max()),
        pressure_rmse_Pa=rmse(delta["pressure_Pa"]),
        dp_dx_rmse_Pa_m=rmse(delta["dp_dx_Pa_m"]),
        dp_dy_rmse_Pa_m=rmse(delta["dp_dy_Pa_m"]),
        gradient_vector_rmse_Pa_m=rmse(delta["gradient_error_Pa_m"]),
        relative_gradient_rmse_pct=relative_rmse_pct(
            delta["gradient_error_Pa_m"], np.hypot(b["dp_dx_Pa_m"], b["dp_dy_Pa_m"])),
        roi_rmse_C=rmse(delta["temperature_C"]),
        roi_max_C=float(np.abs(delta["temperature_C"]).max()),
        velocity_vector_rmse=None, relative_velocity_rmse_pct=None, speed_rmse=None, direction_cells=0,
        direction_mae_deg=None, direction_p95_deg=None)
    if "speed" in delta:
        delta["velocity_error"] = np.hypot(delta["vx"], delta["vy"])
        valid = (a["speed"] > 0) & (b["speed"] > 0)
        cross = a["vx"]*b["vy"] - a["vy"]*b["vx"]
        dot = a["vx"]*b["vx"] + a["vy"]*b["vy"]
        angles = np.degrees(np.arctan2(np.abs(cross), dot))
        angles[~valid] = np.nan
        delta["angle_deg"] = angles
        metrics.update(velocity_vector_rmse=rmse(delta["velocity_error"]),
                       relative_velocity_rmse_pct=relative_rmse_pct(delta["velocity_error"], b["speed"]),
                       speed_rmse=rmse(delta["speed"]), direction_cells=int(valid.sum()))
        if valid.any():
            metrics.update(direction_mae_deg=float(angles[valid].mean()),
                           direction_p95_deg=float(np.percentile(angles[valid], 95)))
    return metrics, delta


def plot(path, title, delta, unit, cell_m, spacing_m):
    from matplotlib.figure import Figure

    layers = [("permeability_m2", "Δ permeability (m²)"),
              ("gradient_error_Pa_m", "‖Δ grad p‖ (Pa/m)"),
              ("speed", f"Δ speed ({unit})"),
              ("angle_deg", "Direction error (°)"),
              ("temperature_C", "Δ temperature (°C)")]
    fig = Figure(figsize=(14, 5), layout="constrained")
    axes = fig.subplots(1, len(layers), sharex=True, sharey=True)
    extent = np.array([-32.5, 31.5, -8.5, 71.5])*cell_m
    for ax, (key, name) in zip(axes, layers):
        if key not in delta or not np.isfinite(delta[key]).any():
            ax.set_title("Speed" if key == "speed" else "Direction")
            ax.text(.5, .5, "Unavailable", ha="center", transform=ax.transAxes)
            continue
        a = delta[key]
        signed = key not in ("gradient_error_Pa_m", "angle_deg")
        limit = float(np.nanmax(np.abs(a)))
        if limit == 0:
            ax.set_title(name + "\nIdentical")
            limit = 1.
        else:
            ax.set_title(name)
        image = ax.imshow(a, extent=extent, origin="lower", interpolation="none",
                          cmap="RdBu_r" if signed else "viridis",
                          vmin=-limit if signed else 0, vmax=limit)
        if np.nanmax(np.abs(a)) > 0:
            fig.colorbar(image, ax=ax, orientation="horizontal", pad=.06)
        ax.scatter([0, 0], [0, spacing_m], color="white", edgecolor="black", s=18)
        ax.set_xlabel("Cross-flow (m)")
    axes[0].set_ylabel("Downstream from first pump (m)")
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
