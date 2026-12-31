"""Permeability prior: parameters, marginal and spatial law."""

import sys
from pathlib import Path

import numpy as np
import pytest

from subsurface_uq.sampling.conditional_gaussian import KrigingConditioner
from subsurface_uq.sampling.prior import KERNELS, PermeabilityPrior

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_match_domain_study_law_and_draws(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples" / "pflotran_5080"))
    import domain_study as study

    try:
        prior = PermeabilityPrior()
        assert (prior.mean_log10, prior.sd_log10, prior.bounds_m2) == (study.MU, study.SD, study.BOUNDS)
        z = prior.latent_sampler((40, 30), 5.0)(7)
        np.testing.assert_array_equal(z, study.gaussian((40, 30), (250.0, 250.0), np.random.default_rng(7)))
    finally:
        for name in ("domain_study", "run", "flow_diagnostics"):
            sys.modules.pop(name, None)


@pytest.mark.parametrize("kernel", KERNELS)
def test_latent_draws_follow_the_kernel_per_axis(kernel):
    prior = PermeabilityPrior(kernel=kernel, scales_m=(40.0, 20.0))
    draw = prior.latent_sampler((24, 24), 5.0, workers=1)
    z = np.stack([draw(seed) for seed in range(4000)])
    a = z[:, 4, 4]
    for (r, c), offset in {(4, 4): (0, 0), (12, 4): (40, 0), (4, 8): (0, 20), (12, 8): (40, 20)}.items():
        # Standard error of a product moment of N(0, 1) pairs is at most sqrt(2 / 4000) = 0.022.
        assert abs(np.mean(a * z[:, r, c]) - prior.correlation(*offset)) < 0.08


def test_marginal_is_lognormal_or_truncated_and_invertible():
    z = np.random.default_rng(0).standard_normal(20000)
    free = PermeabilityPrior(mean_log10=-9.0, sd_log10=0.3, bounds_m2=None)
    log10k = np.log10(free.to_permeability(z))
    np.testing.assert_allclose([log10k.mean(), log10k.std()], [-9.0, 0.3], atol=0.01)
    cut = PermeabilityPrior(mean_log10=-9.0, sd_log10=0.3, bounds_m2=(10**-9.3, 10**-8.9))
    k = cut.to_permeability(z)
    assert k.min() >= 10**-9.3 and k.max() <= 10**-8.9
    for prior in (free, cut):
        np.testing.assert_allclose(prior.to_latent(prior.to_permeability(z)), z, atol=1e-6)
        grid = np.linspace(*prior.plot_range(), 2001)
        assert np.sum(prior.marginal_pdf(grid)) * (grid[1] - grid[0]) == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("kernel", ["matern32", "exponential", "perlin5080"])
def test_conditioning_with_other_kernels_has_kriging_moments(kernel):
    prior = PermeabilityPrior(kernel=kernel, scales_m=(40.0, 40.0))
    cells, scores = np.array([[5, 5], [15, 12]]), np.array([1.5, -1.0])
    cond = KrigingConditioner((24, 24), 5.0, prior.scales_m, cells, scores, correlation=prior.correlation)
    draw = prior.latent_sampler((24, 24), 5.0, workers=1)
    z = np.stack([cond.condition(draw(seed)) for seed in range(3000)])
    np.testing.assert_allclose(z[:, cells[:, 0], cells[:, 1]], np.tile(scores, (3000, 1)), atol=1e-4)
    np.testing.assert_allclose(z.mean(0), cond.kriging_mean(), atol=0.09)
    np.testing.assert_allclose(z.std(0), cond.kriging_std(), atol=0.07)


def test_training_prior_has_the_correlation_of_the_5080_fields():
    prior = PermeabilityPrior.from_yaml(ROOT / "configs/priors/training_5080.yaml")
    # Mean autocorrelation of log10 k along rows and columns of RUN_1, RUN_2 and RUN_4.
    for lag, expected in {100: 0.92, 200: 0.71, 300: 0.43, 400: 0.16, 500: -0.05, 600: -0.16, 700: -0.20}.items():
        assert abs(prior.correlation(lag, 0.0) - expected) < 0.09
        assert prior.correlation(lag, 0.0) == prior.correlation(0.0, lag)


def test_parameter_files_and_bad_parameters():
    assert PermeabilityPrior.from_yaml(ROOT / "configs/priors/thesis_5080.yaml") == PermeabilityPrior()
    assert PermeabilityPrior.from_yaml(ROOT / "configs/priors/matern32_lognormal.yaml").bounds_m2 is None
    assert PermeabilityPrior.from_meta({"scales_m": [150, 25]}).scales_m == (150.0, 25.0)
    for bad in (
        {"kernel": "cubic"},
        {"scales_m": [0, 1]},
        {"sd_log10": 0},
        {"bounds_m2": [1e-9, 1e-10]},
        {"bounds_m2": [1e-3, 1e-2]},
        {"length": 3},
    ):
        with pytest.raises(ValueError):
            PermeabilityPrior.from_mapping(bad)
