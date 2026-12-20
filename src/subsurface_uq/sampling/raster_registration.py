"""Register native RUN cell centres to parent raster cell centres by their values."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates, rotate
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

from .historical_realistic import HISTORICAL_HYDRAULIC_TO_PERMEABILITY_DIVISOR


def coarse_match(parent, reference, scale):
    """Search translations, both handednesses and rotations on a shared coarse grid."""
    step = max(1, round(min(reference.shape) * scale / 40))
    native_step = round(step / scale)
    size = min(40, min(reference.shape) // native_step)
    if size < 12 or not np.isclose(native_step * scale, step):
        raise ValueError("Need compatible native/parent resolutions and a 12-cell search template")
    start = (np.array(reference.shape) - (size - 1) * native_step) // 2
    coords = start[:, None] + np.arange(size) * native_step
    template = np.log10(reference[np.ix_(*coords)].astype(float))
    axis = np.arange(size) - (size - 1) / 2
    disk = axis[:, None] ** 2 + axis**2 < (0.46 * size) ** 2
    small = parent[step // 2 :: step, step // 2 :: step]
    if min(small.shape) < size:
        raise ValueError("Parent raster is smaller than the search template")
    valid = np.isfinite(small) & (small > 0)
    if not valid.any() or np.std(template[disk]) < 1e-8:
        raise ValueError("Registration needs valid parent data and reference texture")
    image = np.zeros(small.shape)
    image[valid] = np.log10(small[valid].astype(float))
    image[valid] -= np.mean(image[valid])

    def convolve(values, kernel):
        return fftconvolve(values, kernel[::-1, ::-1], mode="valid")

    count = convolve(valid.astype(float), disk)
    variance = convolve(image**2, disk) - convolve(image, disk) ** 2 / np.maximum(count, 1)
    usable = (count >= disk.sum() - 0.1) & (variance > 1e-9)
    if not usable.any():
        raise ValueError("No valid textured footprint on the parent raster")
    norm = np.sqrt(np.maximum(variance, 1e-12))
    peaks = []
    for flipped in (False, True):
        base = template[:, ::-1] if flipped else template
        for deg in np.arange(0, 360, 2.5):
            rotated = rotate(base, deg, reshape=False, order=1, prefilter=False)
            kernel = (rotated - np.mean(rotated[disk])) * disk
            scores = np.where(usable, convolve(image, kernel) / (norm * np.linalg.norm(kernel)), -2.0)
            # Keep an alternative at a geographically distinct centre even for the same angle.
            for _ in range(2):
                r, c = np.unravel_index(np.argmax(scores), scores.shape)
                peaks.append((float(scores[r, c]), int(r), int(c), float(deg), flipped))
                scores[max(0, r - 3) : r + 4, max(0, c - 3) : c + 4] = -2
    best = max(peaks)
    score, r, c, angle, flipped = best
    other = max(
        v[0]
        for v in peaks
        if max(abs(v[1] - r), abs(v[2] - c)) > 3 or v[4] != flipped or abs((v[3] - angle + 180) % 360 - 180) > 15
    )
    radians = np.deg2rad(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    if flipped:
        rotation[:, 1] *= -1
    centre_native = np.mean(coords, axis=1)
    centre_parent = (np.array([r, c]) + (size - 1) / 2) * step + step // 2
    return (
        rotation * scale,
        centre_native,
        centre_parent,
        dict(
            best_correlation=score,
            distinct_alternative_correlation=other,
            rotation_deg=angle,
            reflected=flipped,
            parent_stride_cells=step,
        ),
    )


def register_reference(parent, reference, cell_m, parent_m):
    """Accept an approximate affine only after independent spatial tile checks."""
    scale = cell_m / parent_m
    a0, centre, origin, search = coarse_match(parent, reference, scale)
    if search["best_correlation"] < 0.75 or (
        search["best_correlation"] - search["distinct_alternative_correlation"] < 0.035
    ):
        return dict(accepted=False, reason="weak or ambiguous raster match", search=search)

    shape = np.array(reference.shape)
    # Four-by-four tiles, checkerboard split. Use intensities only, never well locations.
    axes = [(np.arange(128) + 0.5) * n / 128 for n in shape]
    rows, cols = np.meshgrid(*[v.astype(int) for v in axes], indexing="ij")
    sites = np.vstack((rows.ravel(), cols.ravel()))
    tiles = (sites * 4 // shape[:, None]).astype(int)
    train = tiles.sum(axis=0) % 2 == 0
    y = np.log10(reference[tuple(sites)].astype(float) * HISTORICAL_HYDRAULIC_TO_PERMEABILITY_DIVISOR)
    radius = max(shape) / 2
    u = (sites - centre[:, None]) / radius

    def sample(coords):
        kh = map_coordinates(parent, coords, order=1, mode="constant", cval=np.nan, prefilter=False, output=np.float64)
        return np.log10(np.where(kh > 0, kh, np.nan))

    def errors(params, positions, obs):
        predicted = sample(params[:4].reshape(2, 2) @ positions + params[4:, None])
        return np.nan_to_num(predicted - obs, nan=1.0)

    initial = np.r_[(a0 * radius).ravel(), origin]
    fit = least_squares(
        errors, initial, args=(u[:, train], y[train]), loss="soft_l1", f_scale=0.004, diff_step=1e-7, max_nfev=100
    )
    a = fit.x[:4].reshape(2, 2) / radius
    b = fit.x[4:] - a @ centre
    coords = a @ sites + b[:, None]
    predicted = sample(coords)
    test = ~train & np.isfinite(predicted)
    checks = []
    for tr in range(4):
        for tc in range(4):
            if (tr + tc) % 2 == 0:
                continue
            keep = test & (tiles[0] == tr) & (tiles[1] == tc)
            if keep.sum() < 16 or np.std(y[keep]) < 1e-6:
                continue
            rc, obs = coords[:, keep], y[keep]

            def tile_errors(offset, rc=rc, obs=obs):
                return np.nan_to_num(sample(rc + offset[:, None]) - obs, nan=1.0)

            shift = least_squares(tile_errors, np.zeros(2), bounds=(-4.0, 4.0), loss="soft_l1", f_scale=0.004)
            checks.append(
                dict(
                    tile=[tr, tc],
                    n=int(keep.sum()),
                    rmse_log10=float(np.sqrt(np.mean((predicted[keep] - obs) ** 2))),
                    local_shift_m=float(parent_m * np.linalg.norm(shift.x)),
                )
            )
    if test.sum() < 2 or np.std(predicted[test]) == 0:
        return dict(accepted=False, reason="insufficient independent raster support", search=search)
    rmse = float(np.sqrt(np.mean((predicted[test] - y[test]) ** 2)))
    corr = float(np.corrcoef(predicted[test], y[test])[0, 1])
    coverage = float(test.sum() / np.sum(~train))
    scales = np.linalg.svd(a, compute_uv=False) / scale
    accepted = bool(
        fit.success
        and coverage >= 0.99
        and corr >= 0.995
        and rmse <= 0.02
        and len(checks) == 8
        and all(t["local_shift_m"] <= parent_m and t["rmse_log10"] <= 0.03 for t in checks)
        and np.all(abs(scales - 1) < 0.03)
    )
    return dict(
        accepted=accepted,
        search=search,
        validation_points=int(test.sum()),
        validation_coverage=coverage,
        correlation=corr,
        rmse_log10=rmse,
        tiles=checks,
        native_rc_to_parent_rc=a.tolist(),
        parent_rc_offset=b.tolist(),
        convention="Both coordinate pairs are zero-based row,column pixel centres.",
    )
