"""One parameter set for the permeability prior: kernel, correlation lengths and marginal.

``log10 k(x) = F^{-1}(Phi(z(x)))``, where ``z`` is a stationary, unit-variance Gaussian
field with the chosen kernel and ``F`` is the marginal of log10 k: a normal law (k is
lognormal) or, with ``bounds_m2``, a normal law truncated to these bounds.

Kernels (``h`` = distance scaled by the correlation length per axis):

* ``gaussian``: ``exp(-h^2 / 2)``, squared-exponential, very smooth. The default.
* ``matern32``: ``(1 + sqrt(3) h) exp(-sqrt(3) h)``, once differentiable.
* ``exponential``: ``exp(-h)``, continuous but rough.
* ``perlin5080``: ``J0(h) exp(-(0.3 h)^2 / 2)``, a hole effect: correlation falls below zero
  near 480 m (for 180 m) and returns to zero. It matches the Perlin fields that LGCNN 5080
  was trained on, which have no variation on scales much longer than their 711 m lattice.
  The product of two valid covariances in the plane is valid.

For the first three kernels the same length therefore means a different correlation at a
given distance: at one length the correlation is 0.61, 0.48 and 0.37.

The field is drawn without a truncated expansion: by convolution of white noise for the
Gaussian kernel (the draws of ``examples/pflotran_5080/domain_study.py``) and by circulant
embedding for the others (``gstools_reference``, needs GSTools; ``perlin5080`` does not).

Conditioning on boreholes is not part of the prior; see ``conditional_gaussian``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from scipy import fft
from scipy.special import j0, ndtr, ndtri

from .gstools_reference import GSToolsReferenceFFTSampler, GSToolsReferenceSpec

Array = np.ndarray

# Input law of the 5080 data: truncated normal fitted to the log10 k of the 82 RUN_1
# patches, bounds of the generated data set (examples/pflotran_5080/domain_study.py).
MU_5080 = -9.634508325645072
SD_5080 = 0.5197386150718087
BOUNDS_5080 = (1.0193679918450561e-11, 5.09683995922528e-9)

_FAMILIES = {"gaussian": "gaussian", "matern32": "matern32_radial", "exponential": "exponential_radial"}
KERNELS = (*_FAMILIES, "perlin5080")
PERLIN_DAMPING = 0.3  # Gaussian damping of the Bessel kernel, per correlation length


def convolved_gaussian(
    shape: tuple[int, int], cell_size_m: float, scales_m: tuple[float, float], rng: np.random.Generator
) -> Array:
    """Unit-variance field with the separable squared-exponential kernel (white noise * Gaussian)."""
    kernels = []
    for ell in scales_m:
        # Convolving two Gaussian kernels doubles their variance in distance.
        sigma = ell / (cell_size_m * np.sqrt(2))
        radius = int(np.ceil(6 * sigma))
        weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        kernels.append(weights / np.linalg.norm(weights))
    z = rng.standard_normal(tuple(n + len(w) - 1 for n, w in zip(shape, kernels, strict=True)))
    for axis, weights in enumerate(kernels):
        n = z.shape[axis]
        spectrum = np.fft.rfft(weights, n=n)
        if axis == 0:
            spectrum = spectrum[:, None]
        z = np.fft.irfft(np.fft.rfft(z, axis=axis) * spectrum, n=n, axis=axis)
        # Drop every circularly wrapped output.
        z = z[len(weights) - 1 :, :] if axis == 0 else z[:, len(weights) - 1 :]
    return z


def damped_bessel_correlation(d_row_m: Array | float, d_col_m: Array | float, scales_m: tuple[float, float]) -> Array:
    """``J0(h) exp(-(0.3 h)^2 / 2)`` with ``h`` the offset scaled by the length per axis."""
    h = np.hypot(np.asarray(d_row_m) / scales_m[0], np.asarray(d_col_m) / scales_m[1])
    return j0(h) * np.exp(-0.5 * (PERLIN_DAMPING * h) ** 2)


def damped_bessel_sampler(shape: tuple[int, int], cell_size_m: float, scales_m: tuple[float, float], workers: int = 4):
    """Function ``seed -> [H,W]``: circulant embedding of :func:`damped_bessel_correlation`.

    The torus is large enough that no lag inside ``shape`` wraps and that the correlation is
    negligible (below 1e-7) at half its period, so the spectrum is non-negative up to roundoff.
    """
    reach = [math.ceil(math.sqrt(2 * math.log(1e7)) / PERLIN_DAMPING * ell / cell_size_m) for ell in scales_m]
    torus = tuple(fft.next_fast_len(2 * max(n, r), real=True) for n, r in zip(shape, reach, strict=True))
    lags = [np.minimum(np.arange(n), n - np.arange(n)) * cell_size_m for n in torus]
    spectrum = fft.rfft2(damped_bessel_correlation(lags[0][:, None], lags[1][None], scales_m), workers=workers).real
    if spectrum.min() < -1e-6 * spectrum.max():
        raise ValueError("cell size too coarse for the correlation length: the covariance is not positive")
    root = np.sqrt(np.clip(spectrum, 0.0, None))

    def draw(seed: int) -> Array:
        noise = np.random.default_rng(seed).standard_normal(torus)
        field = fft.irfft2(root * fft.rfft2(noise, workers=workers), s=torus, workers=workers)
        return field[: shape[0], : shape[1]]

    return draw


@dataclass(frozen=True)
class PermeabilityPrior:
    """Parameters of the permeability prior; the defaults are the thesis input law."""

    kernel: str = "gaussian"
    scales_m: tuple[float, float] = (250.0, 250.0)  # (row, column)
    mean_log10: float = MU_5080
    sd_log10: float = SD_5080
    bounds_m2: tuple[float, float] | None = BOUNDS_5080

    def __post_init__(self) -> None:
        if self.kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {', '.join(KERNELS)}, got {self.kernel!r}")
        scales = tuple(float(v) for v in self.scales_m)
        if len(scales) != 2 or not all(math.isfinite(v) and v > 0 for v in scales):
            raise ValueError("scales_m must be two positive lengths (row, column) in metres")
        object.__setattr__(self, "scales_m", scales)
        object.__setattr__(self, "mean_log10", float(self.mean_log10))
        object.__setattr__(self, "sd_log10", float(self.sd_log10))
        if not math.isfinite(self.mean_log10) or not math.isfinite(self.sd_log10) or self.sd_log10 <= 0:
            raise ValueError("mean_log10 must be finite and sd_log10 positive")
        if self.bounds_m2 is not None:
            bounds = tuple(float(v) for v in self.bounds_m2)
            if len(bounds) != 2 or not 0 < bounds[0] < bounds[1] < math.inf:
                raise ValueError("bounds_m2 must be 0 < lower < upper in m^2, or null")
            object.__setattr__(self, "bounds_m2", bounds)
            if self._bound_probabilities[1] - self._bound_probabilities[0] < 1e-6:
                raise ValueError("bounds_m2 leave almost no probability of the normal law")

    @cached_property
    def _bound_probabilities(self) -> tuple[float, float]:
        if self.bounds_m2 is None:
            return 0.0, 1.0
        lo, hi = ndtr((np.log10(self.bounds_m2) - self.mean_log10) / self.sd_log10)
        return float(lo), float(hi)

    # ---------- parameter sets ----------
    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> PermeabilityPrior:
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown prior parameters {sorted(unknown)}; known: {sorted(known)}")
        return cls(**dict(values))

    @classmethod
    def from_yaml(cls, path: str | Path) -> PermeabilityPrior:
        import yaml

        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, Mapping):
            raise ValueError(f"{path} must hold a mapping of prior parameters")
        return cls.from_mapping(values)

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any]) -> PermeabilityPrior:
        """Prior of a stored ensemble; ``meta.json`` files without a kernel used the Gaussian one."""
        default = cls()
        return cls(
            kernel=meta.get("kernel", default.kernel),
            scales_m=meta.get("scales_m", default.scales_m),
            mean_log10=meta.get("mu", default.mean_log10),
            sd_log10=meta.get("sd", default.sd_log10),
            bounds_m2=meta.get("bounds", default.bounds_m2),
        )

    def with_updates(self, **changes: Any) -> PermeabilityPrior:
        return replace(self, **changes)

    def describe(self) -> str:
        law = (
            "lognormal k"
            if self.bounds_m2 is None
            else "lognormal k truncated to {:.3g}-{:.3g} m²".format(*self.bounds_m2)
        )
        return (
            f"{law}, log10 k mean {self.mean_log10:.4g} and SD {self.sd_log10:.4g}"
            f"{'' if self.bounds_m2 is None else ' (before truncation)'}; {self.kernel} kernel, "
            f"correlation lengths {self.scales_m[0]:g} x {self.scales_m[1]:g} m (row x column)"
        )

    # ---------- marginal ----------
    def to_permeability(self, latent: Array) -> Array:
        """Permeability in m² from a standard normal latent field."""
        z = np.asarray(latent, dtype=np.float64)
        if self.bounds_m2 is None:
            return 10 ** (self.mean_log10 + self.sd_log10 * z)
        lo, hi = self._bound_probabilities
        scores = ndtri(lo + (hi - lo) * ndtr(z))
        return np.clip(10 ** (self.mean_log10 + self.sd_log10 * scores), *self.bounds_m2)

    def to_latent(self, permeability: Array) -> Array:
        """Inverse of :meth:`to_permeability`."""
        scores = (np.log10(permeability) - self.mean_log10) / self.sd_log10
        if self.bounds_m2 is None:
            return scores
        lo, hi = self._bound_probabilities
        return ndtri(np.clip((ndtr(scores) - lo) / (hi - lo), 1e-12, 1 - 1e-12))

    def marginal_pdf(self, log10_k: Array) -> Array:
        from scipy import stats

        a, b = -np.inf, np.inf
        if self.bounds_m2 is not None:
            a, b = (np.log10(self.bounds_m2) - self.mean_log10) / self.sd_log10
        return stats.truncnorm.pdf(log10_k, a, b, loc=self.mean_log10, scale=self.sd_log10)

    def plot_range(self) -> tuple[float, float]:
        """log10 k range for plots: the bounds, or mean ± 4 SD without bounds."""
        if self.bounds_m2 is None:
            return self.mean_log10 - 4 * self.sd_log10, self.mean_log10 + 4 * self.sd_log10
        lo, hi = np.log10(self.bounds_m2)
        return float(lo), float(hi)

    # ---------- spatial law ----------
    @cached_property
    def _spec(self) -> GSToolsReferenceSpec:
        return GSToolsReferenceSpec(_FAMILIES[self.kernel], *self.scales_m, sigma_R=1.0)

    def correlation(self, d_row_m: Array | float, d_col_m: Array | float) -> Array:
        """Correlation of the latent field for offsets in metres."""
        if self.kernel == "perlin5080":
            return damped_bessel_correlation(d_row_m, d_col_m, self.scales_m)
        return self._spec.correlation(d_row_m, d_col_m)

    def latent_sampler(self, shape: tuple[int, int], cell_size_m: float, *, workers: int = 4):
        """Function ``seed -> [H,W]`` drawing unconditional latent fields."""
        if self.kernel == "gaussian":
            return lambda seed: convolved_gaussian(shape, cell_size_m, self.scales_m, np.random.default_rng(seed))
        if self.kernel == "perlin5080":
            return damped_bessel_sampler(shape, cell_size_m, self.scales_m, workers)
        return GSToolsReferenceFFTSampler(self._spec, shape, cell_size_m=cell_size_m, workers=workers).sample_residual
