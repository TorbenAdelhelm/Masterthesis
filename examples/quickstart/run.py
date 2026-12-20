"""End-to-end UQ pipeline in under a minute, without LGCNN weights or PFLOTRAN.

The script runs every stage of the thesis pipeline on a small grid:

1. Input model: a log-normal permeability field (squared-exponential covariance).
2. Synthetic boreholes: four cells of one hidden "true" field.
3. Sampling: realizations conditioned on the boreholes by kriging the residual.
4. Propagation: ``MonteCarloRunner`` through a stand-in surrogate.
5. QoIs: field mean and SD, exceedance probability for 0.1 °C and 1 °C warming,
   plume length and the temperature at a monitoring point (two plug-in QoIs).
6. Output: ``summary.json`` and figures.

The stand-in surrogate is an analytic plume, not physics: its length grows with
the permeability along the downstream centre line, so uncertain k gives an
uncertain plume. Replace it by ``subsurface_uq.surrogates.frozen_temperature``
(LGCNN 5080) for real studies; every other stage stays the same.

    python examples/quickstart/run.py --n 200 --out run_output/quickstart
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from subsurface_uq.propagation.monte_carlo import MonteCarloRunner
from subsurface_uq.sampling.boreholes import sample_borehole_observations
from subsurface_uq.sampling.conditional_gaussian import KrigingConditioner
from subsurface_uq.sampling.separable_gaussian import gaussian_factor
from subsurface_uq.statistics import PlumeLength, ScalarQoIAccumulator
from subsurface_uq.surrogates.base import BaseTemperatureSurrogate

Array = np.ndarray

SHAPE = (96, 64)  # cells, 480 m x 320 m
CELL_M = 5.0
SCALE_M = 60.0  # correlation length of log10 k
MU, SD = -9.63, 0.5  # log10 k marginal (as in the 5080 data)
PUMP = (16, 32)  # injection cell; regional flow along increasing rows
BACKGROUND_C = 10.6


class LatentField:
    """Unit-variance Gaussian field with separable squared-exponential covariance."""

    def __init__(self) -> None:
        self.rows, _ = gaussian_factor(SHAPE[0], CELL_M, SCALE_M, 1e-10)
        self.cols, _ = gaussian_factor(SHAPE[1], CELL_M, SCALE_M, 1e-10)

    def draw(self, rng: np.random.Generator) -> Array:
        noise = rng.standard_normal((self.rows.shape[1], self.cols.shape[1]))
        return self.rows @ noise @ self.cols.T


@dataclass
class ConditionedSampler:
    """``PermeabilitySampler``: batches ``[B,H,W]`` of borehole-conditioned K fields."""

    latent: LatentField
    conditioner: KrigingConditioner
    n: int
    seed: int
    batch_size: int = 25

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for start in range(0, self.n, self.batch_size):
            size = min(self.batch_size, self.n - start)
            z = np.stack([self.conditioner.condition(self.latent.draw(rng)) for _ in range(size)])
            yield 10.0 ** (MU + SD * z)


class AnalyticPlumeSurrogate(BaseTemperatureSurrogate):
    """Stand-in for LGCNN: a Gaussian plume whose length follows the downstream K."""

    def __init__(self, warming_c: float = 5.0, length_m: float = 90.0) -> None:
        self.warming_c, self.length_m = warming_c, length_m
        rows, cols = np.meshgrid(np.arange(SHAPE[0]), np.arange(SHAPE[1]), indexing="ij")
        self.down = (rows - PUMP[0]) * CELL_M
        self.cross = (cols - PUMP[1]) * CELL_M

    def predict_temperature(self, permeability: Array) -> Array:
        log_k = np.log10(np.asarray(permeability, dtype=np.float64))
        strip = log_k[PUMP[0] : PUMP[0] + 30, PUMP[1] - 3 : PUMP[1] + 4]
        length = self.length_m * 10.0 ** (0.8 * (strip.mean() - MU))
        width = 12.0 + 0.15 * np.clip(self.down, 0.0, None)
        along = np.where(self.down >= 0.0, np.exp(-np.clip(self.down, 0.0, None) / length), np.exp(self.down / 10.0))
        local = 10.0 ** (0.1 * (log_k - MU))
        return BACKGROUND_C + self.warming_c * along * np.exp(-0.5 * (self.cross / width) ** 2) * local


@dataclass(frozen=True)
class MonitoringPointTemperature:
    """Plug-in QoI: temperature at one monitoring cell, ``[B,H,W] -> [B]``."""

    cell: tuple[int, int]

    @property
    def name(self) -> str:
        return f"temperature_at_{self.cell[0]}_{self.cell[1]}"

    def evaluate_batch(self, temperatures: Array) -> Array:
        return np.asarray(temperatures, dtype=np.float64)[:, self.cell[0], self.cell[1]]


def quantiles(values: Array) -> dict[str, float]:
    q = np.quantile(values, [0.05, 0.5, 0.95])
    return {"mean": float(np.mean(values)), "q05": float(q[0]), "q50": float(q[1]), "q95": float(q[2])}


def run(n: int, seed: int, boreholes: int) -> dict:
    latent = LatentField()
    truth = 10.0 ** (MU + SD * latent.draw(np.random.default_rng(seed)))
    obs = sample_borehole_observations(truth, n_boreholes=boreholes, seed=seed, margin_cells=4, min_spacing_cells=10)
    conditioner = KrigingConditioner(SHAPE, CELL_M, (SCALE_M, SCALE_M), obs.indices, (obs.log10_permeability - MU) / SD)
    sampler = ConditionedSampler(latent, conditioner, n=n, seed=seed + 1)
    plume = PlumeLength(
        injection=PUMP, background=BACKGROUND_C, threshold=1.0, cell_size_m=CELL_M, flow_direction=(1.0, 0.0)
    )
    monitor = MonitoringPointTemperature((PUMP[0] + 30, PUMP[1]))
    result = MonteCarloRunner(sampler, AnalyticPlumeSurrogate()).run(
        background_temperature=BACKGROUND_C,
        exceedance_thresholds=(0.1, 1.0),
        accumulators=[ScalarQoIAccumulator(plume), ScalarQoIAccumulator(monitor)],
    )
    first = next(iter(ConditionedSampler(latent, conditioner, n=2, seed=seed + 1, batch_size=2)))
    return dict(
        result=result, truth=truth, boreholes=obs, conditioner=conditioner, plume=plume, monitor=monitor, examples=first
    )


def figures(res: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result, obs = res["result"], res["boreholes"]
    cells = obs.indices
    panels = [
        (np.log10(res["truth"]), "hidden true log10 k", "viridis"),
        (MU + SD * res["conditioner"].kriging_mean(), "kriging mean log10 k", "viridis"),
        (SD * res["conditioner"].kriging_std(), "kriging SD log10 k", "magma"),
        (np.log10(res["examples"][0]), "realization 1", "viridis"),
        (result.mean, "mean T [°C]", "inferno"),
        (result.std, "SD of T [K]", "magma"),
        (result.exceedance_probabilities[0], "P(ΔT > 0.1 °C)", "Blues"),
        (result.exceedance_probabilities[1], "P(ΔT > 1 °C)", "Blues"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.5))
    for ax, (image, title, cmap) in zip(axes.ravel(), panels, strict=True):
        im = ax.imshow(image, cmap=cmap)
        ax.scatter(cells[:, 1], cells[:, 0], s=18, c="white", edgecolors="black", label="borehole")
        ax.plot(PUMP[1], PUMP[0], "r^", ms=7)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle("Quickstart: conditioned input ensemble (top) and output uncertainty (bottom); red = pump")
    fig.tight_layout()
    fig.savefig(out / "maps.png", dpi=150)
    plt.close(fig)

    lengths = result.accumulator_results[res["plume"].name]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.hist(lengths, bins=25, color="#4c78a8")
    ax.set(xlabel="plume length for 1 °C warming [m]", ylabel="realizations")
    fig.tight_layout()
    fig.savefig(out / "plume_length.png", dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=200, help="Monte Carlo realizations")
    p.add_argument("--boreholes", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("run_output/quickstart"))
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)
    if args.n < 2 or args.boreholes < 1:
        raise SystemExit("--n must be at least 2 and --boreholes at least 1")
    args.out.mkdir(parents=True, exist_ok=True)
    res = run(args.n, args.seed, args.boreholes)
    result = res["result"]
    summary = dict(
        realizations=result.count,
        boreholes=res["boreholes"].to_dict(),
        plume_length_m=quantiles(result.accumulator_results[res["plume"].name]),
        monitoring_point_c=quantiles(result.accumulator_results[res["monitor"].name]),
        max_mean_warming_c=float(result.mean.max() - BACKGROUND_C),
        area_m2_p_exceed_1c_above_half=float(np.sum(result.exceedance_probabilities[1] > 0.5) * CELL_M**2),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if not args.no_figures:
        figures(res, args.out)
    print(json.dumps({k: summary[k] for k in ("plume_length_m", "monitoring_point_c")}, indent=1))
    print("Results in", args.out.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
