"""Nested Latin hypercube sampling for the MC / LHS / RQMC comparison.

The RQ1 comparison reads error checkpoints from prefixes of one run
(N = 32, 64, ..., N_max). A plain LHS of size N_max is not stratified on its
prefixes, so it would be compared unfairly. This module builds the design by
repeated doubling (Sallaberry, Helton & Hora 2008, "Extension of Latin
hypercube samples with correlated variables"):

1. start with an ordinary LHS of ``n_initial`` points;
2. to double from n to 2n points, split every one of the n strata per axis into
   two halves. Each old point occupies exactly one fine stratum per axis, which
   leaves n empty fine strata per axis. Fill them with n new points, pairing the
   empty strata of different axes at random.

Every prefix of size ``n_initial * 2**j`` is then itself a Latin hypercube.
Uniform points are mapped to standard-normal coordinates through the inverse CDF,
exactly as for the scrambled Sobol sampler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy.stats import norm

from .coordinates import StochasticPermeabilityMap

Array = np.ndarray


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _latin_hypercube(n: int, dimension: int, rng: np.random.Generator) -> Array:
    strata = np.stack([rng.permutation(n) for _ in range(dimension)], axis=1)
    return (strata + rng.random((n, dimension))) / n


def _double(points: Array, rng: np.random.Generator) -> Array:
    n, dimension = points.shape
    fine = 2 * n
    new = np.empty_like(points)
    for axis in range(dimension):
        occupied = np.zeros(fine, dtype=bool)
        cells = np.minimum((points[:, axis] * fine).astype(np.int64), fine - 1)
        occupied[cells] = True
        empty = np.flatnonzero(~occupied)
        if empty.size != n:
            raise RuntimeError("design is not a Latin hypercube; cannot double it")
        new[:, axis] = (rng.permutation(empty) + rng.random(n)) / fine
    return np.vstack([points, new])


def nested_latin_hypercube(n_initial: int, n_total: int, dimension: int, *, seed: int) -> Array:
    """Uniform ``[n_total, dimension]`` design whose doubling prefixes are LHS."""
    n_initial, n_total, dimension = int(n_initial), int(n_total), int(dimension)
    if n_initial <= 0 or dimension <= 0:
        raise ValueError("n_initial and dimension must be positive")
    ratio = n_total // n_initial
    if n_total % n_initial or not _is_power_of_two(ratio):
        raise ValueError("n_total must be n_initial times a power of two")
    rng = np.random.default_rng(seed)
    points = _latin_hypercube(n_initial, dimension, rng)
    while len(points) < n_total:
        points = _double(points, rng)
    return points


def is_latin_hypercube(points: Array) -> bool:
    """True if every axis has exactly one point in each of the n strata."""
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    cells = np.minimum((points * n).astype(np.int64), n - 1)
    return all(np.unique(cells[:, j]).size == n for j in range(points.shape[1]))


@dataclass
class NestedLatinHypercubeGaussianPermeabilitySampler:
    """LHS counterpart of :class:`ScrambledSobolGaussianPermeabilitySampler`.

    ``n_initial`` is the smallest comparison budget; every larger power-of-two
    budget is then a valid LHS prefix.
    """

    field_map: StochasticPermeabilityMap
    n_samples: int
    n_initial: int
    batch_size: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        self.n_samples = int(self.n_samples)
        self.n_initial = int(self.n_initial)
        self.batch_size = int(self.batch_size)
        self.seed = int(self.seed)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.field_map.dimension <= 0:
            raise ValueError("field_map.dimension must be positive")
        nested_latin_hypercube(self.n_initial, self.n_samples, 1, seed=0)  # validates sizes

    def __len__(self) -> int:
        return self.n_samples

    @property
    def metadata(self) -> dict[str, object]:
        map_metadata = getattr(self.field_map, "metadata", None)
        return {
            "sampler": "NestedLatinHypercubeGaussianPermeabilitySampler",
            "seed": self.seed,
            "sample_count": self.n_samples,
            "initial_lhs_size": self.n_initial,
            "batch_size": self.batch_size,
            "coordinate_distribution": "iid_standard_normal_via_inverse_cdf",
            "uniform_design": "nested LHS by stratum doubling (Sallaberry et al. 2008)",
            "coordinate_dimension": int(self.field_map.dimension),
            "field_map": map_metadata,
        }

    def coordinates(self) -> Array:
        uniform = nested_latin_hypercube(
            self.n_initial, self.n_samples, int(self.field_map.dimension), seed=self.seed)
        uniform = np.clip(uniform, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        return np.asarray(norm.ppf(uniform), dtype=np.float64)

    def __iter__(self) -> Iterator[Array]:
        coordinates = self.coordinates()
        for start in range(0, self.n_samples, self.batch_size):
            stop = min(start + self.batch_size, self.n_samples)
            fields = np.asarray(self.field_map.map_coordinates(coordinates[start:stop]))
            expected = (stop - start, *self.field_map.field_shape)
            if fields.shape != expected:
                raise ValueError(
                    "stochastic permeability map returned an unexpected shape; "
                    f"expected {expected}, got {fields.shape}")
            if not np.all(np.isfinite(fields)) or np.any(fields <= 0.0):
                raise ValueError("permeability realizations must be finite and positive")
            yield fields
