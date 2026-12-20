from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

Array = np.ndarray


@runtime_checkable
class TemperatureFunctional(Protocol):
    """Map a batch of physical temperature fields ``[B,H,W]`` to scalar QoIs."""

    @property
    def name(self) -> str: ...

    def evaluate_batch(self, temperatures: Array) -> Array: ...


@dataclass(frozen=True)
class MeanTemperatureAnomaly:
    """Spatial mean of ``T - T_background`` for each sample.

    This is intentionally continuous and is therefore a suitable first scalar
    target for global polynomial chaos. Thresholded plume areas and exceedance
    indicators are deferred because their discontinuities can degrade PCE
    convergence.
    """

    background_temperature: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.background_temperature):
            raise ValueError("background_temperature must be finite")

    @property
    def name(self) -> str:
        return "mean_temperature_anomaly"

    def evaluate_batch(self, temperatures: Array) -> Array:
        temperatures = np.asarray(temperatures, dtype=np.float64)
        if temperatures.ndim != 3:
            raise ValueError(
                "temperatures must have shape [B,H,W], "
                f"got {temperatures.shape}"
            )
        if not np.all(np.isfinite(temperatures)):
            raise ValueError("temperatures must be finite")
        anomaly = temperatures - float(self.background_temperature)
        return np.mean(anomaly, axis=(1, 2), dtype=np.float64)


def _check_batch(temperatures: Array) -> Array:
    values = np.asarray(temperatures, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"temperatures must have shape [B,H,W], got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("temperatures must be finite")
    return values


@dataclass(frozen=True)
class RegionMeanTemperatureAnomaly:
    """Mean of ``T - T_background`` over a half-open output-grid window ``(r0, r1, c0, c1)``."""

    roi: tuple[int, int, int, int]
    background_temperature: float

    def __post_init__(self) -> None:
        r0, r1, c0, c1 = (int(v) for v in self.roi)
        if r0 < 0 or c0 < 0 or r1 <= r0 or c1 <= c0:
            raise ValueError("roi must be a non-empty half-open window (r0, r1, c0, c1)")
        if not np.isfinite(self.background_temperature):
            raise ValueError("background_temperature must be finite")

    @property
    def name(self) -> str:
        return "region_mean_temperature_anomaly"

    def evaluate_batch(self, temperatures: Array) -> Array:
        values = _check_batch(temperatures)
        r0, r1, c0, c1 = (int(v) for v in self.roi)
        if r1 > values.shape[1] or c1 > values.shape[2]:
            raise ValueError(f"roi {self.roi} exceeds the temperature grid {values.shape[1:]}")
        return np.mean(values[:, r0:r1, c0:c1] - float(self.background_temperature), axis=(1, 2))


@dataclass(frozen=True)
class ReceptorTemperatureAnomaly:
    """``T - T_background`` at one output-grid cell (a monitoring point)."""

    cell: tuple[int, int]
    background_temperature: float

    @property
    def name(self) -> str:
        return f"receptor_{int(self.cell[0])}_{int(self.cell[1])}_temperature_anomaly"

    def evaluate_batch(self, temperatures: Array) -> Array:
        values = _check_batch(temperatures)
        r, c = int(self.cell[0]), int(self.cell[1])
        if not (0 <= r < values.shape[1] and 0 <= c < values.shape[2]):
            raise ValueError(f"receptor {self.cell} lies outside the temperature grid {values.shape[1:]}")
        return values[:, r, c] - float(self.background_temperature)
