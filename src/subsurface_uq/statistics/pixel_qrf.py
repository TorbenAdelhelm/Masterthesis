"""Pixel-wise quantile regression forest for the LGCNN output distribution.

Thesis Chapter 9. One forest per borehole layout (i.e. per input law) models the
temperature change ``dT = T(sample) - T_ref`` at every grid point of an output
window, pooled over grid points and LGCNN runs:

* one training row = (grid point, LGCNN run); target = ``dT`` at that point;
* features = position relative to the pump, local log-permeability statistics
  (cell value, moving averages, mean along the straight path from the pump),
  and the reference temperature at that point;
* reference ``T_ref`` = pixel-wise mean (or median) of the LGCNN outputs of the
  training ensemble; a single LGCNN run on the kriging-mean field can be passed
  instead when no ensemble exists yet for a new layout.

Because neighbouring points with similar features share leaves, the forest
borrows strength across the grid, which is what should stabilise tail
quantiles with fewer LGCNN runs than per-pixel empirical quantiles.

The *marginal* distribution at a point (what UQ asks for: the spread caused by
the uncertain k field) is the mixture of the forest's conditional distributions
over many input fields. Input fields are cheap (no LGCNN run), so the mixture
can use more fields than the forest was trained on:
``F_p(z) = mean_m F(z | features_p(k_m))``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter

from .quantile_forest import QuantileRegressionForest

Array = np.ndarray


@dataclass(frozen=True)
class PixelGrid:
    """Output window and pump position, all in input-grid cells.

    ``window`` is (row0, row1, col0, col1) on the input grid; the temperature
    field is on the output grid whose cell (0, 0) is input cell
    ``output_origin``. ``flow_direction`` is the (row, col) direction of the
    regional flow; ``downstream_m`` is the projection onto it.
    """

    window: tuple[int, int, int, int]
    pump: tuple[int, int]
    output_origin: tuple[int, int] = (0, 0)
    cell_size_m: float = 5.0
    flow_direction: tuple[float, float] = (1.0, 0.0)
    radii: tuple[int, ...] = (2, 7, 22)
    path_samples: int = 32

    def __post_init__(self) -> None:
        r0, r1, c0, c1 = self.window
        if not (r0 < r1 and c0 < c1):
            raise ValueError("window must be (row0, row1, col0, col1) with row0<row1, col0<col1")

    @property
    def shape(self) -> tuple[int, int]:
        r0, r1, c0, c1 = self.window
        return r1 - r0, c1 - c0

    @property
    def n_pixels(self) -> int:
        h, w = self.shape
        return h * w

    def output_window(self, temperature: Array) -> Array:
        """Cut the window from output-grid temperature fields ``[...,H,W]``."""
        r0, r1, c0, c1 = self.window
        orow, ocol = self.output_origin
        return np.asarray(temperature)[..., r0 - orow : r1 - orow, c0 - ocol : c1 - ocol]

    @property
    def feature_names(self) -> list[str]:
        size = lambda r: (2 * r + 1) * self.cell_size_m  # noqa: E731
        return (
            ["downstream_m", "cross_flow_m", "distance_m", "log10_k", "log10_k_pump"]
            + [f"mean_log10_k_{size(r):g}m" for r in self.radii]
            + ["path_mean_log10_k", "reference_T"]
        )

    def _geometry(self) -> tuple[Array, Array, Array, Array, Array]:
        r0, r1, c0, c1 = self.window
        ii, jj = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        d = np.asarray(self.flow_direction, dtype=float)
        d = d / np.linalg.norm(d)
        dr, dc = (ii - self.pump[0]) * self.cell_size_m, (jj - self.pump[1]) * self.cell_size_m
        down = dr * d[0] + dc * d[1]
        cross = -dr * d[1] + dc * d[0]
        return ii, jj, down, cross, np.hypot(dr, dc)

    def features(self, log10_k: Array, reference: Array) -> Array:
        """Feature matrix ``[n_pixels, F]`` for one input field ``[H_in, W_in]``."""
        lk = np.asarray(log10_k, dtype=np.float64)
        ref = np.asarray(reference, dtype=np.float64)
        if lk.ndim != 2 or ref.shape != self.shape:
            raise ValueError(f"log10_k must be 2-D and reference {self.shape}")
        ii, jj, down, cross, dist = self._geometry()
        pr, pc = self.pump
        s = np.linspace(0.0, 1.0, self.path_samples)[:, None, None]
        path = lk[np.rint(pr + s * (ii - pr)).astype(int), np.rint(pc + s * (jj - pc)).astype(int)].mean(0)
        cols = [down, cross, dist, lk[ii, jj], np.full(ii.shape, lk[pr, pc])]
        cols += [uniform_filter(lk, 2 * r + 1, mode="nearest")[ii, jj] for r in self.radii]
        cols += [path, ref]
        return np.stack([c.ravel() for c in cols], axis=1)


def reference_map(windows: Array, kind: str = "mean") -> Array:
    """Pixel-wise mean or median over an ensemble ``[N,h,w]``."""
    windows = np.asarray(windows, dtype=np.float64)
    if windows.ndim != 3 or len(windows) < 1:
        raise ValueError("windows must be [N,h,w] with N >= 1")
    if kind == "mean":
        return windows.mean(axis=0)
    if kind == "median":
        return np.median(windows, axis=0)
    raise ValueError("kind must be mean or median")


def empirical_quantile_maps(windows: Array, taus) -> Array:
    """Per-pixel empirical quantiles ``[len(taus),h,w]``, the plain MC baseline."""
    return np.quantile(np.asarray(windows, dtype=np.float64), np.asarray(taus, dtype=float), axis=0, method="linear")


@dataclass
class PixelQRF:
    """Pixel-wise QRF on ``dT = T - T_ref`` for one borehole layout."""

    grid: PixelGrid
    pixels_per_run: int = 400
    n_estimators: int = 300
    min_samples_leaf: int = 5
    random_state: int = 0
    n_jobs: int | None = None
    forest: QuantileRegressionForest | None = field(default=None, init=False, repr=False)
    reference: Array | None = field(default=None, init=False, repr=False)

    def fit(self, log10_k: Array, temperature_windows: Array, reference: Array) -> PixelQRF:
        """Fit on ``n`` runs: ``log10_k [n,H_in,W_in]``, ``temperature_windows [n,h,w]``."""
        lk = np.asarray(log10_k)
        tw = np.asarray(temperature_windows, dtype=np.float64)
        if lk.ndim != 3 or tw.shape != (len(lk), *self.grid.shape):
            raise ValueError("need log10_k [n,H,W] and temperature_windows [n,h,w] of equal n")
        self.reference = np.asarray(reference, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        per_run = min(int(self.pixels_per_run), self.grid.n_pixels)
        xs, ys = [], []
        for k, t in zip(lk, tw, strict=True):
            rows = rng.choice(self.grid.n_pixels, size=per_run, replace=False)
            xs.append(self.grid.features(k, self.reference)[rows])
            ys.append((t - self.reference).ravel()[rows])
        self.forest = QuantileRegressionForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        ).fit(np.concatenate(xs), np.concatenate(ys))
        return self

    def _fitted(self) -> tuple[QuantileRegressionForest, Array]:
        if self.forest is None or self.reference is None:
            raise RuntimeError("PixelQRF must be fitted first")
        return self.forest, self.reference

    def conditional_quantile_maps(self, log10_k: Array, taus) -> Array:
        """Absolute-temperature quantiles given one input field, ``[len(taus),h,w]``."""
        forest, reference = self._fitted()
        q = forest.predict_quantiles(self.grid.features(log10_k, reference), taus)
        return q.T.reshape(-1, *self.grid.shape) + reference[None]

    def _feature_stack(self, log10_k_fields: Array) -> Array:
        _, reference = self._fitted()
        return np.stack([self.grid.features(k, reference) for k in np.asarray(log10_k_fields)])

    def marginal_quantile_maps(self, log10_k_fields: Array, taus, *, pixel_chunk: int = 16) -> Array:
        """Marginal absolute-temperature quantiles ``[len(taus),h,w]``.

        Mixture of the conditional distributions over ``log10_k_fields
        [M,H_in,W_in]``, which need no LGCNN run.
        """
        forest, reference = self._fitted()
        taus = np.asarray(taus, dtype=float)
        feats = self._feature_stack(log10_k_fields)
        m, p, f = feats.shape
        parts = []
        for start in range(0, p, pixel_chunk):
            stop = min(start + pixel_chunk, p)
            x = feats[:, start:stop].transpose(1, 0, 2).reshape(-1, f)
            parts.append(forest.predict_pooled_quantiles(x, np.repeat(np.arange(stop - start), m), taus))
        q = np.concatenate(parts, axis=0)
        return q.T.reshape(len(taus), *self.grid.shape) + reference[None]

    def marginal_exceedance_map(self, log10_k_fields: Array, threshold_T: float, *, pixel_chunk: int = 16) -> Array:
        """``P(T > threshold_T)`` per pixel under the mixture, ``[h,w]``.

        On the ``dT`` scale the threshold differs per pixel:
        ``dT > threshold_T - T_ref(p)``.
        """
        forest, reference = self._fitted()
        limits = threshold_T - reference.ravel()
        y_sorted = forest._y_sorted
        assert y_sorted is not None
        feats = self._feature_stack(log10_k_fields)
        m, p, f = feats.shape
        out = np.zeros(p)
        for start in range(0, p, pixel_chunk):
            stop = min(start + pixel_chunk, p)
            x = feats[:, start:stop].transpose(1, 0, 2).reshape(-1, f)
            pixel = np.repeat(np.arange(start, stop), m)
            for block, weights in forest._chunks(x):
                coo = weights.tocoo()
                rows = pixel[block][coo.row]
                np.add.at(out, rows, coo.data * (y_sorted[coo.col] > limits[rows]))
        return (out / m).reshape(self.grid.shape)
