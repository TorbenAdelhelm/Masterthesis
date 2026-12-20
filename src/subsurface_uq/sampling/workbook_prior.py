"""Study grids and covariance fits derived from workbook observations."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.distance import pdist, squareform

from .gstools_reference import GSToolsReferenceSpec
from .munich_measurements import hydraulic_conductivity_to_intrinsic_permeability


def measurement_tiles(xy, size, spacing, count):
    """Rank disjoint, median-centred tiles by occupied measurement cells, then tile index."""
    if not np.isfinite([size, spacing]).all() or min(size, spacing) <= 0 or count < 1:
        raise ValueError("Positive site size, cell spacing and site count required")
    n = round(size / spacing)
    if n < 4 or not np.isclose(n * spacing, size, rtol=0, atol=1e-8):
        raise ValueError("Tile size must be an integer number of at least four cells")
    xy = np.unique(xy, axis=0)
    # Anchor a north-up lattice to the measured coordinates; ties have deterministic ownership.
    anchor = np.floor((np.median(xy, axis=0) + [-size / 2, size / 2]) / spacing) * spacing
    cells = np.floor((xy - anchor)[:, ::-1] * [-1.0, 1.0] / spacing).astype(np.int64)
    tiles, counts = np.unique(np.unique(cells, axis=0) // n, axis=0, return_counts=True)
    order = sorted(range(len(tiles)), key=lambda i: (-int(counts[i]), *tiles[i]))
    grids = {}
    for i in order:
        if counts[i] < 6 or len(grids) == count:
            break
        r, c = tiles[i]
        grids[f"SITE_{len(grids) + 1}"] = dict(
            shape=[n, n],
            corner_xy_m=(anchor + [c * size, -r * size]).tolist(),
            row_step_xy_m=[0.0, -spacing],
            col_step_xy_m=[spacing, 0.0],
            source="Disjoint workbook-coordinate tiles ranked by number of occupied measurement cells",
        )
    if not grids:
        raise ValueError("No tile has six distinct measured cells. Supply a larger or independently defined grid.")
    return grids


def site_observations(data, grid):
    """Place measured XY into half-open native cells; combine colocated readings in log space."""
    if not isinstance(grid.get("source"), str) or not grid["source"].strip():
        raise ValueError("Identify the independent source of the grid geometry")
    shape = grid["shape"]
    if len(shape) != 2 or any(type(v) is not int or v < 3 for v in shape):
        raise ValueError("Grid shape must contain two integer dimensions >=3")
    axes = np.array([grid["row_step_xy_m"], grid["col_step_xy_m"]], dtype=float)
    origin = np.asarray(grid["corner_xy_m"], dtype=float)
    if axes.shape != (2, 2) or origin.shape != (2,) or not np.isfinite(axes).all() or not np.isfinite(origin).all():
        raise ValueError("Expected finite projected grid axes and corner in metres")
    spacing = float(np.linalg.norm(axes[0]))
    if spacing <= 0 or not np.allclose(axes @ axes.T, np.eye(2) * spacing**2, rtol=1e-8, atol=1e-9 * spacing**2):
        raise ValueError("Square, perpendicular grid cells required")
    positions = (data.coordinates_xy_m - origin) @ axes.T / spacing**2
    # Snap roundoff in rotated coordinates at an exact cell edge.
    edges = np.rint(positions)
    positions = np.where(np.abs(edges - positions) < 1.0e-10, edges, positions)
    rc = np.floor(positions).astype(np.int64)
    keep = np.all((rc >= 0) & (rc < shape), axis=1)
    indices, group = np.unique(rc[keep], axis=0, return_inverse=True)
    if len(indices) < 6:
        raise ValueError("At least six distinct measured cells required for spatial validation")
    selected = data.subset(keep)
    logs = np.log10(
        hydraulic_conductivity_to_intrinsic_permeability(
            selected.hydraulic_conductivity_m_s, permeability_convention="historical-training"
        )
    )
    counts = np.bincount(group)
    values = np.bincount(group, weights=logs) / counts
    local_rc = np.column_stack([np.bincount(group, weights=v) / counts for v in (positions[keep] * spacing).T])
    rows = [selected.excel_row[group == i].astype(int).tolist() for i in range(len(indices))]
    return indices, values, local_rc, rows, spacing


def read_grid_manifest(payload):
    if (
        payload.get("geometry_source") != "independent_projected_geometry"
        or not payload.get("sites")
        or any(not re.fullmatch(r"(?:SITE|RUN)_\d+", name) for name in payload["sites"])
    ):
        raise ValueError("Expected independently sourced projected SITE_N or RUN_N grids in workbook XY coordinates")
    return payload["sites"]


@dataclass
class WellFit:
    mean: float
    sd: float
    covariance: GSToolsReferenceSpec | None
    diagnostics: dict


def fit_wells(local_rc, logs, *, kernel="exponential", require_spatial=False):
    """Fit isotropic and rotated covariance models to a fixed empirical log marginal."""
    if kernel not in ("exponential", "gaussian"):
        raise ValueError("Choose exponential or gaussian covariance")
    family = "exponential_radial" if kernel == "exponential" else "gaussian"
    isotropic = f"isotropic_{kernel}"
    anisotropic = f"anisotropic_{kernel}"
    y = np.asarray(logs, dtype=float)
    if len(y) < 3 or not np.isfinite(y).all() or np.std(y) <= 0:
        raise ValueError("Need at least three finite training cells with variation in log permeability")
    mu, sd = float(y.mean()), float(y.std())
    z = (y - mu) / sd
    distances = pdist(local_rc)
    if not np.all(np.isfinite(distances)) or distances.min() <= 0:
        raise ValueError("Distinct finite measurement locations required")
    low, high = np.log([distances.min() / 4.0, distances.max()])
    dy, dx = (local_rc[:, None, :] - local_rc[None, :, :]).transpose(2, 0, 1)

    def score(lr, lc, angle):
        spec = GSToolsReferenceSpec(family, np.exp(lr), np.exp(lc), angle_deg=np.rad2deg(angle))
        try:
            chol = cholesky(spec.correlation(dy, dx), lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            # Singular smooth-kernel trials are outside the feasible likelihood domain.
            return 1.0e100
        white = solve_triangular(chol, z, lower=True, check_finite=False)
        return float(2 * np.log(chol.diagonal()).sum() + white @ white)

    # For a Gaussian, the likelihood can have several minima and long flat tails.
    # Refine each sampled local minimum and always retain both endpoints.
    if kernel == "gaussian":
        grid = np.linspace(low, high, 41)
        scores = [score(v, v, 0.0) for v in grid]
        trials = list(zip(scores, grid, strict=False))
        intervals = [
            (grid[i - 1], grid[i + 1])
            for i in range(1, len(grid) - 1)
            if scores[i] <= min(scores[i - 1], scores[i + 1]) and scores[i] < max(scores[i - 1], scores[i + 1])
        ]
    else:
        trials = [(score(v, v, 0.0), v) for v in (low, high)]
        intervals = [(low, high)]
    for bounds in intervals:
        iso = minimize_scalar(lambda x: score(x, x, 0.0), bounds=bounds, method="bounded")
        if iso.success:
            trials.append((iso.fun, iso.x))
    criterion, length = min(trials)
    candidates = {"independent_cells": float(z @ z), isotropic: criterion + np.log(len(y))}
    specs = {
        "independent_cells": None,
        isotropic: GSToolsReferenceSpec(family, np.exp(length), np.exp(length), sigma_R=sd),
    }
    unresolved = {}
    if np.linalg.matrix_rank(local_rc - local_rc.mean(axis=0)) == 2 and len(y) >= 6:
        best = None
        starts = [(length - 0.35, length + 0.35, a) for a in (0.0, np.pi / 4, -np.pi / 4)]
        if kernel == "gaussian":
            # A very short isotropic start gives zero directional gradients. Also
            # start at distances covered by the measured pairs, in four orientations.
            pair_distances = squareform(distances)
            np.fill_diagonal(pair_distances, np.inf)
            spacing = np.log(np.median(pair_distances.min(axis=1)))
            starts.extend(
                (s - 0.7, s + 0.7, a) for s in (spacing, length + 1.0) for a in (0.0, np.pi / 4, np.pi / 2, -np.pi / 4)
            )
        for lr0, lc0, angle in starts:
            initial = [np.clip(lr0, low, high), np.clip(lc0, low, high), angle]
            opt = minimize(
                lambda v: score(*v), initial, bounds=[(low, high), (low, high), (-np.pi, np.pi)], method="L-BFGS-B"
            )
            if opt.success and np.isfinite(opt.fun) and (best is None or opt.fun < best.fun):
                best = opt
        if best is not None:
            lr, lc, angle = best.x
            if lr > lc:
                lr, lc, angle = lc, lr, angle + np.pi / 2
            specs[anisotropic] = GSToolsReferenceSpec(
                family, np.exp(lr), np.exp(lc), sigma_R=sd, angle_deg=float(np.rad2deg(angle) % 180)
            )
            candidates[anisotropic] = float(best.fun + 3 * np.log(len(y)))
            # A boundary optimum cannot identify both directional scales inside the available well separations.
            if min(abs(lr - low), abs(lr - high), abs(lc - low), abs(lc - high)) < 1.0e-5:
                unresolved[anisotropic] = dict(
                    reason="directional length at data-derived search bound",
                    candidate_lengths_m=[float(np.exp(lr)), float(np.exp(lc))],
                    angle_deg=specs[anisotropic].angle_deg,
                )
    eligible = [name for name in candidates if name not in unresolved]
    preferred = min(eligible, key=candidates.get)
    if require_spatial:
        eligible.remove("independent_cells")
    selected = min(eligible, key=candidates.get)
    return WellFit(
        mu,
        sd,
        specs[selected],
        dict(
            selected=selected,
            preferred_by_bic=preferred,
            kernel=kernel,
            bic_up_to_common_constant=candidates,
            unresolved_candidates=unresolved,
            length_search_bounds_m=np.exp([low, high]).tolist(),
        ),
    )
