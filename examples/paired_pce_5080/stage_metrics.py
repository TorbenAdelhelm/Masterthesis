"""Weighted statistics on the common physical support of the frozen 5080 stages."""
from __future__ import annotations

import numpy as np

from . import gaussian_metrics as gm, temperature_stats as stats


# Names also specify the field order in the running moments.
FIELDS = ("log10_k_m2", "vx_m_y", "vy_m_y", "speed_m_y", "center", "outer", "temperature_C")
PAIRS = ((0, 3), (0, 6), (3, 4), (3, 6), (4, 6), (5, 6))
PATHS = ("center", "outer")


def align(grid, field, velocity, paths, temperature):
    """Two successive centre crops. Channel 0 is X (column), 1 is Y (row)."""
    if (field.shape != grid.shape or temperature.shape != grid.output or
            velocity.shape != (2, *(n-188 for n in grid.shape)) or paths.shape != velocity.shape):
        raise ValueError("Unexpected 5080 stage geometry")
    if (not all(np.isfinite(a).all() for a in (velocity, paths, temperature, field))
            or field.min() <= 0 or paths.min() < 0):
        raise ValueError("Invalid 5080 stage values")
    inner = (np.array(velocity.shape[1:])-temperature.shape)//2
    if tuple((np.array(grid.shape)-velocity.shape[1:])//2 + inner) != (166, 166):
        raise ValueError("Unexpected 5080 output origin")
    window = tuple(slice(int(x), int(x+n)) for x, n in zip(inner, temperature.shape))
    vx, vy = velocity[(slice(None), *window)].astype(float)
    center, outer = paths[(slice(None), *window)]
    logk = np.log10(field[166:-167, 166:-167].astype(float))
    return np.stack((logk, vx, vy, np.hypot(vx, vy), center, outer, temperature))


def divide(a, b):
    return np.divide(a, b, where=b > 0, out=np.full_like(a, np.nan, dtype=float))


def measure(fields, grid):
    """Unweighted per-realization scalars and lateral centroids of the two raster supports."""
    k, vx, vy, speed, center, outer, t = fields
    p1, p2 = grid.output_pumps
    roi = grid.roi
    result = dict(roi_mean_log10_k=k[roi].mean(), roi_sd_log10_k=k[roi].std(),
                  roi_mean_speed_m_y=speed[roi].mean(), roi_mean_vy_m_y=vy[roi].mean())
    for i, p in enumerate((p1, p2), 1):
        for name, a in zip(("log10_k", "vx_m_y", "vy_m_y", "speed_m_y"), (k, vx, vy, speed)):
            result[f"pump{i}_{name}"] = a[p]
    offset = (np.arange(t.shape[1])-p1[1])*gm.CELL
    sections = []
    for name, values in zip(PATHS, (center, outer)):
        active = values > 0
        row, col = np.nonzero(active)
        # Empty channels have zero support and zero observed reach. Never impute a centroid.
        result[name+"_cells"] = len(row)
        result[name+"_reach_m"] = max(0, int(row.max(initial=p1[0]))-p1[0])*gm.CELL
        result[name+"_max_abs_offset_m"] = np.max(np.abs(offset[col]), initial=0)
        result[name+"_edge"] = float(active[-1].any() or active[0].any()
                                    or active[:, 0].any() or active[:, -1].any())
        count = np.bincount(row, minlength=len(t))
        total = np.bincount(row, weights=offset[col], minlength=len(t))
        sections.append(divide(total, count))
    result["peak_C"] = t.max()
    result["peak_gt14"] = float(t.max() > 14.)
    for limit in gm.LIMITS:
        result[f"area_gt{limit}_m2"] = (t > limit).sum()*gm.CELL**2
        result[f"pump_edge_gt{limit}"] = float(gm.boundary(t, limit, grid.output_pumps))
    return result, np.stack(sections)


class Moments:
    """Weighted Welford updates. Memory depends on map size, not the number of draws."""

    def __init__(self, shape):
        self.mass = 0.
        self.mean = np.zeros((len(FIELDS), *shape))
        self.m2 = np.zeros_like(self.mean)
        self.cross = np.zeros((len(PAIRS), *shape))
        # Unit velocity components, valid direction mass, path and exceedance indicators.
        self.counts = np.zeros((5+len(gm.LIMITS), *shape))

    def add(self, fields, w):
        if not np.isfinite(w) or w < 0:
            raise ValueError("Invalid draw weight")
        if w == 0:
            return
        before = self.mass
        self.mass += w
        delta = fields-self.mean
        self.mean += (w/self.mass)*delta
        factor = w*before/self.mass
        self.m2 += factor*delta**2
        for acc, (i, j) in zip(self.cross, PAIRS):
            acc += factor*delta[i]*delta[j]
        _, vx, vy, speed, center, outer, t = fields
        valid = speed > 0
        for acc, v in zip(self.counts[:2], (vx, vy)):
            acc += w*np.divide(v, speed, out=np.zeros_like(speed), where=valid)
        self.counts[2] += w*valid
        self.counts[3] += w*(center > 0)
        self.counts[4] += w*(outer > 0)
        for acc, limit in zip(self.counts[5:], gm.LIMITS):
            acc += w*(t > limit)

    def maps(self):
        if self.mass <= 0:
            raise ValueError("No positive posterior mass")
        result = {}
        for name, mean, m2 in zip(FIELDS, self.mean, self.m2):
            result[name+"_mean"] = mean
            result[name+"_sd"] = np.sqrt(m2/self.mass)
        for acc, (i, j) in zip(self.cross, PAIRS):
            den = np.sqrt(self.m2[i]*self.m2[j])
            result[f"r_{FIELDS[i]}__{FIELDS[j]}"] = np.clip(divide(acc, den), -1, 1)
        x, y, valid, center, outer, *hot = self.counts/self.mass
        length = np.hypot(x, y)
        result["direction_valid_probability"] = valid
        result["direction_circular_variance"] = np.clip(1.-divide(length, valid), 0, 1)
        result["direction_deg"] = np.where(length > 1e-12*valid, np.degrees(np.arctan2(x, y)), np.nan)
        result["center_probability"] = center
        result["outer_probability"] = outer
        for prob, limit in zip(hot, gm.LIMITS):
            result[f"probability_gt{limit}"] = prob
        return {key: a.astype(np.float32) for key, a in result.items()}


def profiles(sections, weights, pump):
    """One equally counted centroid per occupied draw per section, then posterior weighting."""
    rows = []
    for k, name in enumerate(PATHS):
        for j, offsets in enumerate(sections[:, k].T):
            good = np.isfinite(offsets) & (weights > 0)
            w = weights[good]
            row = dict(channel=name, downstream_m=(j-pump[0])*gm.CELL, hit_probability=w.sum(),
                       conditional_ess=0., mean_offset_m=None, sd_offset_m=None,
                       q05_m=None, q50_m=None, q95_m=None)
            if w.size:
                w = w/w.sum()
                a = stats.describe(offsets[good], w)
                row.update(conditional_ess=1/(w@w), mean_offset_m=a["mean"], sd_offset_m=a["sd"],
                           q05_m=a["q05"], q50_m=a["q50"], q95_m=a["q95"])
            rows.append(row)
    return rows


def scalar_tables(samples, weights):
    names = list(samples[0])
    data = np.array([[s[key] for key in names] for s in samples], float)
    draws = len(weights)
    convergence = []
    for n in sorted({draws, *(2**i for i in range(1, draws.bit_length()))}):
        w = weights[:n]
        if w.sum() == 0:
            continue
        w = w/w.sum()
        columns = data[:n]
        table = stats.describe(columns, w)
        for j, key in enumerate(names):
            convergence.append(dict(draws=n, ess=1/(w@w), quantity=key,
                                    mean_mcse=stats.mean_mcse(columns[:, j], w),
                                    **{k: v[j] for k, v in table.items()}))
    _, delta = stats.centered(data, weights)
    cov = (weights[:, None]*delta).T @ delta
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(divide(cov, np.outer(sd, sd)), -1, 1)
    pairs = [dict(first=a, second=b, correlation=float(corr[i, j]) if np.isfinite(corr[i, j]) else None)
             for i, a in enumerate(names) for j, b in enumerate(names) if i < j]
    return convergence, pairs
