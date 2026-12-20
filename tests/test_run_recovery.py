import numpy as np
import pytest

from subsurface_uq.experiments.legacy.recovery_solver_cases import deck_files
from subsurface_uq.experiments.legacy.run_recovery_scores import temperature_metrics
from subsurface_uq.sampling.gstools_reference import GSToolsReferenceSpec
from subsurface_uq.sampling.separable_gaussian import SeparableGaussianSampler


def test_separable_covariance_matches_every_native_pair():
    spec=GSToolsReferenceSpec("gaussian",220.,130.,sigma_R=1.)
    sampler=SeparableGaussianSampler(spec,(25,31),cell_size_m=5.,workers=1)
    r=np.arange(25)*5.; c=np.arange(31)*5.
    row=sampler.r@sampler.r.T
    col=sampler.c@sampler.c.T
    expected=spec.correlation((r[:,None]-r[None,:])[:,:,None,None],
                              (c[:,None]-c[None,:])[None,None,:,:])
    np.testing.assert_allclose(row[:,:,None,None]*col[None,None,:,:],expected,atol=4e-12,rtol=0.)
    np.testing.assert_array_equal(sampler.sample_residual(12),sampler.sample_residual(12))


def test_historical_plume_metrics_retain_warm_cells_and_false_alarms():
    truth=np.array([[10.6,10.6],[11.6,11.6]])
    pred=np.array([[11.6,10.6],[10.6,11.6]])
    scores=temperature_metrics(pred,truth)
    assert scores["plume_iou"]==pytest.approx(1/3)
    assert scores["plume_rmse_C"]==pytest.approx(2**-.5)
    assert scores["peak_error_C"]==0


def test_deck_includes_nested_dependencies(tmp_path):
    (tmp_path/"pflotran.in").write_text("TYPE UNSTRUCTURED_EXPLICIT mesh.h5\nEXTERNAL_FILE region.txt\nFILENAME permeability.h5\n")
    (tmp_path/"region.txt").write_text("FILE north.ex # boundary\n")
    (tmp_path/"mesh.h5").touch()
    (tmp_path/"north.ex").touch()
    assert deck_files(tmp_path)==["mesh.h5","north.ex","pflotran.in","region.txt"]
