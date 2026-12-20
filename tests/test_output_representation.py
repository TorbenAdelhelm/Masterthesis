import json
from hashlib import sha256
import numpy as np
import pytest
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from subsurface_uq.statistics.gaussian_output import fit_gaussian_output, choose_rank
from subsurface_uq.statistics.importance import propose_standard_gaussian, importance_estimate, shift_weights, shift_conditional_field, tail_benchmark


@pytest.fixture(autouse=True)
def bounded_threads():
    with threadpool_limits(limits=1):yield


def test_snapshot_covariance_and_projection_match_direct_covariance():
    rng=np.random.default_rng(5);loading=rng.normal(size=(3,35));a=rng.normal(size=(180,3))
    fields=(10.6+a@loading*.1).reshape(180,5,7)
    model=fit_gaussian_output(fields,20)
    assert len(model.scales)==3
    np.testing.assert_allclose(model.modes@model.modes.T,np.eye(3),atol=1e-10)
    np.testing.assert_allclose(model.reconstruct(model.project(fields)),fields,atol=1e-10)
    expected=np.cov(fields.reshape(180,-1),rowvar=False)
    actual=(model.modes.T*model.scales**2)@model.modes
    np.testing.assert_allclose(actual,expected,atol=1e-10)
    np.testing.assert_allclose(model.variance_map(),fields.var(0,ddof=1),atol=1e-10)
    assert model.retained_fraction(3)==pytest.approx(1.)


def test_rank_selection_is_qoi_based_and_reports_failure():
    checks=[dict(rank=2,mean_temperature_C_relative_rmse=.02,affected_area_km2_relative_rmse=.3),
            dict(rank=4,mean_temperature_C_relative_rmse=.01,affected_area_km2_relative_rmse=.08)]
    assert choose_rank(checks)['rank']==4 and choose_rank(checks)['reconstruction_passed']
    assert not choose_rank(checks,tolerance=.001)['reconstruction_passed']
    x=np.full((10,3,4),10.6)
    with pytest.raises(ValueError,match='variability'):fit_gaussian_output(x)
    x[0,0,0]=np.nan
    with pytest.raises(ValueError,match='finite'):fit_gaussian_output(x)


def test_gaussian_shift_estimates_both_tails_of_nonlinear_event():
    rng=np.random.default_rng(71)
    z,w,_=propose_standard_gaussian(rng,160000,np.array([1.,0.]),2.)
    result=importance_estimate(np.abs(z[:,0])>2.,w)
    expected=2*norm.sf(2.)
    assert abs(result['probability']-expected)<5*result['standard_error']
    assert result['weight_mean']==pytest.approx(1.,abs=.025)
    assert w.max()<=10.+1e-12
    assert result['approximate_ci95'] is not None
    assert not np.isclose(np.mean(np.abs(z[:,0])>2.),expected,atol=.1)
    with pytest.raises(ValueError):shift_weights(z[:,0],2.,0.)


def test_no_false_zero_probability_precision_claim():
    result=importance_estimate(np.zeros(50,dtype=bool),np.ones(50))
    assert result['standard_error'] is None and result['approximate_ci95'] is None
    assert result['precision_status']=='insufficient_weighted_events'


def test_conditional_covariance_shift_retains_exact_readings():
    from subsurface_uq.sampling.controlled_fields import KnownMeanConditioner
    from subsurface_uq.sampling.gstools_reference import GSToolsReferenceSpec
    from subsurface_uq.experiments.goal_oriented_conditioning import linear_observation
    shape=(8,8);spec=GSToolsReferenceSpec('exponential_radial',12.,15.,sigma_R=.2)
    system=KnownMeanConditioner(shape,spec,[[0,0],[7,7]],mean_log10=-9.,cell_size_m=5.)
    readings=np.array([-8.9,-9.1]);base=system.conditional_log_field(np.zeros(shape),readings)
    obs=linear_observation(system,readings,[[3,5]])
    proposed,weight,z=shift_conditional_field(base,obs,-3.,True)
    np.testing.assert_allclose(proposed[tuple(system.indices.T)],readings,atol=1e-12)
    assert z==pytest.approx(-3.,abs=1e-10)
    assert weight==pytest.approx(float(shift_weights(-3.,-3.)))
    np.testing.assert_allclose(proposed-base,-3*obs['covariance']/np.sqrt(obs['variance']),atol=1e-12)


def test_exact_tail_benchmark_is_reproducible_and_reduces_rmse():
    a=tail_benchmark(probabilities=(.001,),budgets=(512,),replicates=120,seed=8)
    b=tail_benchmark(probabilities=(.001,),budgets=(512,),replicates=120,seed=8)
    assert a==b
    row=a['rows'][0]
    assert row['importance_rmse']<row['direct_rmse']/5
    assert row['direct_zero_fraction']>.4


def test_report_is_heldout_and_preserves_source(tmp_path):
    from subsurface_uq.experiments.legacy.output_representation import run
    study=tmp_path/'source';folder=study/'gaussian/truth-0000/n-0128';folder.mkdir(parents=True)
    rng=np.random.default_rng(80);a=rng.normal(size=(120,3));modes=rng.normal(size=(3,40))*.035
    fields=(10.8+a@modes).reshape(120,8,5)
    source=folder/'temperature_ensemble.npy';np.save(source,fields);checksum=sha256(source.read_bytes()).hexdigest()
    (folder/'result_files.json').write_text(json.dumps({source.name:checksum}))
    (study/'manifest.json').write_text(json.dumps(dict(configuration=dict(shape=[16,16],cell_size_m=5.,reference_id='RUN_TEST'))))
    result=run(study,'gaussian/truth-0000/n-0128',tmp_path/'out',region=[0,8,0,5],threshold_C=10.78,max_rank=8,generated_samples=256,threads=1)
    assert result['model_evaluations']==0 and result['rank']==3
    assert set(result['fit_ids']).isdisjoint(result['test_ids'])
    assert set(result['validation_ids']).isdisjoint(result['test_ids'])
    assert sha256(source.read_bytes()).hexdigest()==checksum
    assert (tmp_path/'out/report.html').is_file()
    assert (tmp_path/'out/figures/rare_event_sampling.png').is_file()
    model=np.load(tmp_path/'out/gaussian_output_model.npz')
    np.testing.assert_allclose(model['mean_C'],fields[result['fit_ids']].mean(0,dtype=float),atol=1e-10)
    with pytest.raises(FileExistsError):run(study,'gaussian/truth-0000/n-0128',tmp_path/'out')


def test_native_importance_execution_preserves_constraints_and_resumes(tmp_path,monkeypatch):
    from subsurface_uq.experiments.legacy import rare_event_importance as experiment
    from subsurface_uq.surrogates import frozen_temperature
    study=tmp_path/'study';case=study/'law/n-0001';case.mkdir(parents=True)
    covariance=dict(family='exponential_radial',ell_row_m=12.,ell_col_m=15.,sigma_R=.2,center='median')
    law=dict(covariance=covariance,indices=[[0,0]],known_mean_log10=-9.,observed_log10_k=[-8.95])
    (case/'input_summary.json').write_text(json.dumps(law))
    cfg=dict(shape=[8,8],cell_size_m=5.,reference_id='RUN_TEST',compact_storage=dict(temperature_shape=[8,8]),paired_embedding_shape=[64,64])
    (study/'manifest.json').write_text(json.dumps(dict(configuration=cfg,model=dict(kind='test'))))
    calls=[]
    class Model:
        metadata=dict(kind='test')
        def predict_temperature(self,k):
            assert k.shape==(8,8) and k.dtype==np.float32
            assert np.log10(float(k[0,0]))==pytest.approx(-8.95,abs=1e-7)
            calls.append(1)
            return np.full((8,8),10.8+np.log10(float(k[3,5]))+9.)
    monkeypatch.setattr(frozen_temperature,'load_frozen_temperature_model',lambda *a,**kw:Model())
    monkeypatch.setattr(experiment,'verify_model_context',lambda a,b:dict(status='matched'))
    plan=experiment.make_plan(study,'law/n-0001',region=[0,8,0,8],input_cell=[3,5],quantity='mean_temperature_C',
        threshold_C=10.9,event_level=11.1,shift=2.,samples=16)
    out=tmp_path/'out';out.mkdir()
    result=experiment.execute(plan,study,out,model_config=tmp_path/'model.yaml',torch_threads=1)
    assert len(calls)==32 and result['model_evaluations']==32
    assert len((out/'evaluations.jsonl').read_text().splitlines())==32
    assert {r['arm'] for r in result['results']}=={'MC','IS'}
    again=experiment.execute(plan,study,out,model_config=tmp_path/'model.yaml',torch_threads=1)
    assert len(calls)==32 and again['results']==result['results']
    assert not list(out.glob('*.npy'))
