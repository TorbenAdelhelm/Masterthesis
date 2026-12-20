from dataclasses import replace

import numpy as np
import pytest

from subsurface_uq.experiments.legacy.borehole_comparison import generate
from subsurface_uq.sampling.borehole_residual import BoreholeLaw
from subsurface_uq.sampling.gstools_reference import GSToolsReferenceSpec


@pytest.fixture
def law():
    return BoreholeLaw(-9., .6, GSToolsReferenceSpec("gaussian", 4., 7., sigma_R=1.), .4)


def test_noisy_prediction_at_well_includes_future_observation_variance(law):
    wells = np.array([[5,10]])
    readings = np.array([-8.5])
    mu, variance = law.predict_readings(wells, wells, readings)
    weight = 1 - law.residual_fraction
    np.testing.assert_allclose(mu, law.mean + weight * (readings-law.mean))
    np.testing.assert_allclose(variance, law.total_sd**2 * (1-weight**2))


@pytest.mark.parametrize("fraction", [0., .4, 1.])
def test_conditional_draws_have_latent_variance_at_wells(tmp_path, law, fraction):
    pytest.importorskip("gstools")
    law = replace(law, residual_fraction=fraction)
    cells = np.array([[2,2]])
    readings = np.array([-8.5])
    n = 500
    generate(tmp_path, (6,6), 5., law, cells, readings, list(range(n)), 1)
    draws = np.log10(np.load(tmp_path/"conditional_draws_m2.npy")[:,2,2].astype(float))
    median = np.log10(np.load(tmp_path/"conditional_median_permeability_m2.npy")[2,2].astype(float))
    mean_at_well = law.mean + (1-fraction)*(readings[0]-law.mean)
    latent_variance = law.total_sd**2 * (1-fraction) * fraction
    np.testing.assert_allclose(median, mean_at_well, atol=1e-6)
    np.testing.assert_allclose(draws.mean(), mean_at_well, atol=.05)
    np.testing.assert_allclose(draws.var(), latent_variance, rtol=.20, atol=1e-10)
