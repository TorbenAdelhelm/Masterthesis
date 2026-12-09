"""Scientific checks: paired identities, spatial dependence and GP conditioning."""
from hashlib import sha256
import json
import numpy as np
import pytest

from subsurface_uq.visualization.input_influence import matched_previews,patch_features,screen,target_values
from subsurface_uq.visualization.spatial_explorer import output_query
from subsurface_uq.visualization.spatial_region import GridGeometry
from subsurface_uq.sampling.controlled_fields import KnownMeanConditioner
from subsurface_uq.sampling.gstools_reference import GSToolsReferenceSpec
from subsurface_uq.experiments.goal_oriented_conditioning import linear_observation,condition_base,update_linear_observation,nested_experiment,_target_reducer


def paired(tmp_path,n=300):
    rng=np.random.default_rng(14);x=rng.normal(size=(n,8,8));signal=x[:,:2,:2].mean(axis=(1,2))
    fields=(10+signal[:,None,None]+rng.normal(scale=.05,size=(n,4,4))).astype(np.float32)
    path=tmp_path/'temperature.npy';np.save(path,fields);grid=GridGeometry((8,8),(4,4),5.)
    base,_=output_query(path,grid=grid,selection=dict(type='rectangle',vertices=[[0,0],[4,4]]),options={},background=10)
    return x,path,grid,base


def test_matching_rejects_reordered_or_corrupt_previews(tmp_path):
    a=np.arange(3*16,dtype=np.float32).reshape(3,4,4);path=tmp_path/'p.npy';np.save(path,a)
    records=[dict(sample_index=i,input_preview_sha256=sha256(np.ascontiguousarray(f).view(np.uint8)).hexdigest()) for i,f in enumerate(a)]
    rp=tmp_path/'r.json';rp.write_text(json.dumps(records));np.testing.assert_array_equal(matched_previews(path,rp,3),a)
    np.save(path,a[::-1])
    with pytest.raises(ValueError,match='pairing'):matched_previews(path,rp,3)


def test_native_coordinate_mapping_and_linear_association(tmp_path):
    x,path,grid,base=paired(tmp_path);features,patches=patch_features(x,grid.input_shape,4)
    np.testing.assert_allclose(features[:,0],x[:,:2,:2].mean(axis=(1,2)))
    result=screen(x,path,base,grid,dict(grid=4,bootstrap=30))
    top=result['candidates'][0];assert top['id']=='p00-00' and top['score']>.99 and top['cv_r2']>.99
    assert top['top5_frequency']==1 and top['correlation']>.99
    assert top['cells']==[[0,0],[0,1],[1,0],[1,1]]
    yy,tt=target_values(path,base,grid,dict(target='field_spread'))
    assert yy.shape==(300,16);assert tt['native_mean_cell_variance']==pytest.approx(yy.var(axis=0,ddof=1).mean())
    result2=screen(x,path,base,grid,dict(grid=4,bootstrap=20,target='field_spread'))
    assert result2['candidates'][0]['id']=='p00-00';assert result2['candidates'][0]['score']>.98
    # Duplicating a correlated candidate must not turn scores into additive variance shares.
    x[:,2:4,:2]=x[:,:2,:2];dup=screen(x,path,base,grid,dict(grid=4,bootstrap=20))
    assert sum(p['score'] for p in dup['candidates'])>1.9


def test_constant_target_is_not_ranked(tmp_path):
    x,path,grid,base=paired(tmp_path);base['samples']['mean_warming_C']=[0.]*len(x)
    with pytest.raises(ValueError,match='no resolvable'):screen(x,path,base,grid,dict(grid=4,bootstrap=20))


def system_and_sampler():
    spec=GSToolsReferenceSpec('exponential_radial',5.,7.,sigma_R=.2);shape=(4,4)
    system=KnownMeanConditioner(shape,spec,[[0,0]],mean_log10=-9.,cell_size_m=5.)
    sites=np.column_stack(np.unravel_index(np.arange(16),shape));off=(sites[:,None]-sites[None])*5
    corr=spec.correlation(off[...,0],off[...,1]);chol=np.linalg.cholesky(corr)
    return system,lambda seed:(chol@np.random.default_rng(seed).normal(size=16)).reshape(shape),corr


def test_conditional_aggregate_moments_and_exact_old_observations():
    system,sample,corr=system_and_sampler();readings=np.array([-8.9]);cells=[[2,2],[3,3]];noise=.04
    obs=linear_observation(system,readings,cells,noise)
    post=.04*(corr-corr[:,:1]@corr[:1]);idx=[10,15];u=post[:,idx].mean(axis=1)
    np.testing.assert_allclose(obs['covariance'].ravel(),u,atol=1e-15)
    assert obs['variance']==pytest.approx(post[np.ix_(idx,idx)].mean()+noise**2)
    expected=post-np.outer(u,u)/obs['variance'];rng=np.random.default_rng(9);values=[]
    for i in range(2500):
        y=condition_base(system,readings,sample(i));out=update_linear_observation(y,obs,obs['mean']+.1,rng.normal(0,noise))
        assert out[0,0]==pytest.approx(readings[0],abs=1e-13);values.append(out.ravel())
    np.testing.assert_allclose(np.cov(values,rowvar=False),expected,atol=.003,rtol=.12)
    means=np.mean(values,axis=0);base_mean=-9+corr[:,0]*(readings[0]+9)
    np.testing.assert_allclose(means,base_mean+u/obs['variance']*.1,atol=.012)


def test_nested_output_variance_reduction_against_analytic_gaussian(tmp_path):
    system,sample,corr=system_and_sampler();plan=dict(input_shape=[4,4],output_shape=[4,4],cell_size_m=5.,
        selection=dict(type='point',vertices=[[3.5,3.5]]),settings=dict(reference_mode='custom',reference_C=0.,level_C=.1),fixed_reference_C=0.,
        target=dict(kind='qoi',qoi='mean_warming_C'),candidates=[dict(id='test',cells=[[3,3]],feature='mean_log10_at_preview_cells')],
        budget=dict(baseline_samples=700,outer_samples=12,inner_samples=80,noise_sd_log10=.08,seed=145))
    # An analytical surrogate: T = log10(K), so exact Gaussian variance reduction is available.
    result=nested_experiment(plan,system,np.array([-8.9]),sample,lambda k:np.log10(k.astype(float)))
    v=.04*(1-corr[15,0]**2);expected=v*.08**2/(v+.08**2)
    from scipy.stats import chi2
    ratio=result['baseline_variance']/v
    assert chi2.ppf(.0005,699)/699<ratio<chi2.ppf(.9995,699)/699
    z=result['results'][0];assert z['expected_conditional_variance']==pytest.approx(expected,rel=.13)
    assert z['relative_reduction']>.8;assert result['model_evaluations']==700+12*80
    assert result['status']=='complete'
    # Draw centring removes uniform shifts but is not applied to the full crop by accident.
    plan['settings']['reference_mode']='draw_mean';plan['selection']=dict(type='rectangle',vertices=[[0,0],[2,2]])
    reduce=_target_reducer(plan);field=np.arange(16,dtype=float).reshape(4,4)
    assert reduce(field)[0]==pytest.approx(0)


def test_async_screen_cache_plan_validation_and_source_preservation(tmp_path,monkeypatch):
    from test_spatial_region import wait_job
    from subsurface_uq.visualization.study_server import RegionManager
    from subsurface_uq.visualization.study_dashboard import digest
    from subsurface_uq.experiments.goal_oriented_conditioning import validate_plan,main
    x,path,grid,base=paired(tmp_path,n=60);source=tmp_path/'source';viewer=tmp_path/'viewer';case_dir=source/'gaussian/truth-0000/prior'
    case_dir.mkdir(parents=True);viewer.mkdir();np.save(case_dir/'temperature_ensemble.npy',np.load(path))
    x=x.astype(np.float32);np.save(case_dir/'log_permeability_previews.npy',x)
    records=[dict(sample_index=i,input_preview_sha256=sha256(np.ascontiguousarray(f).view(np.uint8)).hexdigest()) for i,f in enumerate(x)]
    (case_dir/'prediction_records.json').write_text(json.dumps(records))
    (case_dir/'input_summary.json').write_text(json.dumps(dict(indices=[],observed_log10_k=[],known_mean_log10=-9.,covariance=dict(family='gaussian',ell_row_m=5.,ell_col_m=5.,sigma_R=.2))))
    checks={p.name:digest(p) for p in case_dir.iterdir()};(case_dir/'result_files.json').write_text(json.dumps(checks))
    model_meta=dict(kind='analytic-test-only',fixed_run_id='RUN_TEST',release25=dict(random_k=False,cell_size_m=5.,background_temperature=10.),paths={'cnn1_dir':'/test/model'},files_sha256={'/test/model/weights.pt':'a'*64})
    manifest=dict(status='complete',model=model_meta,configuration=dict(reference_id='RUN_TEST',shape=[8,8],cell_size_m=5.,compact_storage=dict(preview_size=8)))
    (source/'manifest.json').write_text(json.dumps(manifest))
    case=dict(id='c00',profile='gaussian',family='gaussian',trial=0,design='prior',observations=0,n=60,directory='gaussian/truth-0000/prior')
    study=dict(study_id='test',reference='RUN_TEST',input_shape=[8,8],background=10.,cell_size_m=5.,spatial=dict(native_temperature_shape=[4,4]),cases=[case])
    (viewer/'analysis.json').write_text(json.dumps(study));(viewer/'viewer_manifest.json').write_text(json.dumps(dict(source_manifest_sha256=digest(source/'manifest.json'),output_sha256={'analysis.json':digest(viewer/'analysis.json')})))
    manager=RegionManager(source,viewer);before={p:digest(p) for p in source.rglob('*') if p.is_file()}
    try:
        a=wait_job(manager,manager.submit_exploration(dict(case_id='c00',selection=base['selection'],options={})))
        assert a['status']=='complete',a
        request=dict(operation='influence',case_id='c00',base_key=a['result']['cases'][0]['cache_key'],influence=dict(grid=4,bootstrap=20))
        done=wait_job(manager,manager.submit_exploration(request));assert done['status']=='complete',done
        result=done['result']['cases'][0]['input_influence'];assert result['candidates'][0]['id']=='p00-00'
        plan=result['plan'];validate_plan(plan,source)
        plan_path=tmp_path/'pilot.json';plan_path.write_text(json.dumps(plan));out=tmp_path/'pilot-output'
        main(['--study-dir',str(source),'--plan',str(plan_path),'--output-dir',str(out)])
        # A preparation command is idempotent; execution may subsequently reuse it.
        main(['--study-dir',str(source),'--plan',str(plan_path),'--output-dir',str(out)])
        # Exercise the execution command with a known analytical surrogate and
        # exact small-grid Gaussian sampler, never substituting for real LGCNN results.
        from types import SimpleNamespace
        from subsurface_uq.surrogates import frozen_temperature
        import subsurface_uq.experiments.goal_oriented_conditioning as runner
        mock_model=SimpleNamespace(input_shape=(8,8),cell_size_m=5.,background_temperature=10.,metadata=model_meta,
            predict_temperature=lambda k:10+np.log10(k.astype(float))[2:6,2:6])
        monkeypatch.setattr(frozen_temperature,'load_frozen_temperature_model',lambda *a,**kw:mock_model)
        class ExactSampler:
            def __init__(self,spec,shape,**kw):
                sites=np.column_stack(np.unravel_index(np.arange(np.prod(shape)),shape));off=(sites[:,None]-sites[None])*5.
                self.chol=np.linalg.cholesky(spec.correlation(off[...,0],off[...,1]));self.shape=shape;self.metadata={'kind':'analytic-test-only'}
            def sample_residual(self,seed):return (self.chol@np.random.default_rng(seed).normal(size=len(self.chol))).reshape(self.shape)
        monkeypatch.setattr(runner,'GSToolsReferenceFFTSampler',ExactSampler)
        pilot=json.loads(json.dumps(plan));pilot['candidates']=pilot['candidates'][:1];pilot['budget'].update(baseline_samples=8,outer_samples=4,inner_samples=4)
        pilot_path=tmp_path/'executed-plan.json';pilot_path.write_text(json.dumps(pilot));executed=tmp_path/'executed'
        main(['--study-dir',str(source),'--plan',str(pilot_path),'--output-dir',str(executed),'--model-config','analytical-test.yaml','--execute'])
        checked=json.loads((executed/'confirmation_result.json').read_text());assert checked['status']=='complete'
        assert checked['model_source_verification']['status']=='matched' and checked['model_evaluations']==24
        assert not list(executed.glob('*.npy'))
        pilot['retained_sd_fractions']=[.5,.75,.99];pilot['spatial_preview_size']=16
        pilot_path.write_text(json.dumps(pilot));enriched=tmp_path/'levels'
        main(['--study-dir',str(source),'--plan',str(pilot_path),'--output-dir',str(enriched),'--model-config','analytical-test.yaml','--execute'])
        checked=json.loads((enriched/'confirmation_result.json').read_text());assert checked['model_evaluations']==8+3*4*4
        assert len(checked['results'])==3 and (enriched/'spatial_products.npz').is_file()
        ledger=json.loads((enriched/'result_files.json').read_text())
        assert all(digest(enriched/name)==checksum for name,checksum in ledger.items())
        again=wait_job(manager,manager.submit_exploration(request));assert again['result']['cases'][0]['input_influence']['cache_reused']
        assert before=={p:digest(p) for p in source.rglob('*') if p.is_file()}
        (manager.explorer_cache/result['cache_key']/'influence_scores.npz').write_bytes(b'bad')
        bad=wait_job(manager,manager.submit_exploration(request));assert bad['status']=='error' and 'integrity' in bad['message']
    finally:manager.close()


def test_model_verification_allows_relocation_but_rejects_changed_weights():
    from copy import deepcopy
    from subsurface_uq.experiments.goal_oriented_conditioning import verify_model_context
    old=dict(kind='frozen',fixed_run_id='RUN_4',release25=dict(random_k=False,cell_size_m=5.,background_temperature=10.6),paths={'cnn1_dir':'/linux/model'},files_sha256={'/linux/model/weights.pt':'a'*64})
    new=deepcopy(old);new.update(paths={'cnn1_dir':'C:\\assets\\model'},files_sha256={'C:\\assets\\model\\weights.pt':'a'*64})
    assert verify_model_context(old,new)['status']=='matched'
    new['files_sha256']['C:\\assets\\model\\weights.pt']='b'*64
    with pytest.raises(ValueError,match='weights'):verify_model_context(old,new)
