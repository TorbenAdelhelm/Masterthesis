"""Plume-length QoI for a single injection well.

Two definitions are provided, both in metres:

* :func:`plume_length_connected` takes the connected region of cells whose
  warming ``T - background`` exceeds the threshold and that contains the
  injection well, and returns the largest distance from the well to a cell in
  that region, optionally projected onto the mean flow direction. This is the
  definition used in the thesis (Section 8.6, experiments E4/E5): it needs no
  streamline, so it works on every stored LGCNN output.
* :func:`plume_length_along_streamline` follows the central streamline that
  starts at the injection well and returns the arc length up to the first
  point where the warming drops to or below the threshold. It reads closer to
  how authorities describe a plume but needs the streamline of each run; it
  is kept as a cross-check.

Both use the strict comparison ``T - background > threshold``, the same as
every exceedance probability in the package.

Both work on one field ``[H,W]``; :func:`plume_lengths` maps a batch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

Array = np.ndarray


def _bilinear(field: Array, points: Array) -> Array:
    return ndimage.map_coordinates(field, points.T, order=1, mode="nearest")


def plume_length_along_streamline(
    temperature: Array,
    streamline: Array,
    *,
    background: float,
    threshold: float,
    cell_size_m: float,
) -> float:
    """Arc length (m) along ``streamline`` while warming exceeds ``threshold``.

    ``streamline`` is an ``[n,2]`` array of (row, column) positions in cell
    units, ordered downstream and starting at the injection well. Warming is
    interpolated bilinearly between cells and the crossing point is located
    by linear interpolation on the last segment.
    """
    field = np.asarray(temperature, dtype=np.float64)
    path = np.asarray(streamline, dtype=np.float64)
    if field.ndim != 2 or path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        raise ValueError("temperature must be [H,W] and streamline [n>=2, 2]")
    excess = _bilinear(field, path) - float(background) - float(threshold)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if excess[0] <= 0.0:
        return 0.0
    below = np.flatnonzero(excess <= 0.0)
    if below.size == 0:
        return float(np.sum(steps) * cell_size_m)
    j = int(below[0])
    fraction = excess[j - 1] / (excess[j - 1] - excess[j])
    return float((np.sum(steps[: j - 1]) + fraction * steps[j - 1]) * cell_size_m)


def plume_length_connected(
    temperature: Array,
    injection: tuple[float, float],
    *,
    background: float,
    threshold: float,
    cell_size_m: float,
    flow_direction: tuple[float, float] | None = None,
    search_radius_cells: int = 2,
) -> float:
    """Extent (m) of the source-connected exceedance region.

    Cells with warming above ``threshold`` form 8-connected regions. The region
    that touches the injection well (within ``search_radius_cells``) is the
    plume. Without ``flow_direction`` the length is the largest Euclidean
    distance from the well; with it, the largest positive projection onto that
    (row, column) direction, so warming upstream of the well does not count.
    """
    field = np.asarray(temperature, dtype=np.float64)
    if field.ndim != 2:
        raise ValueError("temperature must be [H,W]")
    exceeded = field - float(background) > float(threshold)
    labels, _ = ndimage.label(exceeded, structure=np.ones((3, 3), dtype=bool))
    r0, c0 = float(injection[0]), float(injection[1])
    ri, ci = int(round(r0)), int(round(c0))
    rad = int(search_radius_cells)
    window = labels[max(ri - rad, 0) : ri + rad + 1, max(ci - rad, 0) : ci + rad + 1]
    touching = np.unique(window[window > 0])
    if touching.size == 0:
        return 0.0
    rows, cols = np.nonzero(np.isin(labels, touching))
    offsets = np.stack([rows - r0, cols - c0], axis=1)
    if flow_direction is None:
        distance = np.linalg.norm(offsets, axis=1)
    else:
        direction = np.asarray(flow_direction, dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if norm == 0.0:
            raise ValueError("flow_direction must be non-zero")
        distance = offsets @ (direction / norm)
    return float(max(0.0, float(np.max(distance))) * cell_size_m)


@dataclass(frozen=True)
class PlumeLength:
    """Batch QoI ``[B,H,W] -> [B]`` compatible with ``TemperatureFunctional``.

    Uses the streamline definition when ``streamline`` is given, otherwise the
    connected-region definition around ``injection``.
    """

    injection: tuple[float, float]
    background: float
    threshold: float
    cell_size_m: float
    flow_direction: tuple[float, float] | None = None
    streamline: Array | None = None

    @property
    def name(self) -> str:
        return f"plume_length_{self.threshold:g}C"

    def evaluate(self, temperature: Array) -> float:
        if self.streamline is not None:
            return plume_length_along_streamline(
                temperature,
                self.streamline,
                background=self.background,
                threshold=self.threshold,
                cell_size_m=self.cell_size_m,
            )
        return plume_length_connected(
            temperature,
            self.injection,
            background=self.background,
            threshold=self.threshold,
            cell_size_m=self.cell_size_m,
            flow_direction=self.flow_direction,
        )

    def evaluate_batch(self, temperatures: Array) -> Array:
        batch = np.asarray(temperatures, dtype=np.float64)
        if batch.ndim != 3:
            raise ValueError("temperatures must be [B,H,W]")
        return np.array([self.evaluate(t) for t in batch], dtype=np.float64)


def plume_lengths(temperatures: Array, **kwargs) -> Array:
    """Convenience wrapper: plume length for each field of ``[B,H,W]``."""
    return PlumeLength(**kwargs).evaluate_batch(temperatures)
