import json
import numpy as np
import pytest

from subsurface_uq.experiments import localized_scan as scan
from subsurface_uq.sampling.controlled_fields import KnownMeanConditioner
from subsurface_uq.sampling.gstools_reference import GSToolsReferenceSpec
from subsurface_uq.visualization.spatial_region import GridGeometry


@pytest.fixture(autouse=True)
def bounded_blas_threads():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):yield


def setup_case(backgrounds=1):
    shape=(16,16);spec=GSToolsReferenceSpec('exponential_radial',10.,12.,sigma_R=.15)
    system=KnownMeanConditioner(shape,spec,[[0,0]],mean_log10=-9.,cell_size_m=5.);readings=np.array([-8.95]);sites=np.column_stack(np.unravel_index(np.arange(256),shape));off=(sites[:,None]-sites[None])*5.;chol=np.linalg.cholesky(spec.correlation(off[...,0],off[...,1]))
    counter={'samples':0,'predictions':0}
    def sample(seed):counter['samples']+=1;return (chol@np.random.default_rng(seed).normal(size=256)).reshape(shape)
    def predict(k):
        counter['predictions']+=1
        assert k.shape==shape and k.dtype==np.float32 and np.all(k>0)
        assert float(np.log10(k[0,0].astype(float)))==pytest.approx(readings[0],abs=1e-7)
        return np.full((8,8),10+np.log10(float(k[6,6])),dtype=np.float32)
    study=dict(study_id='test',reference='RUN_TEST',input_shape=[16,16],cell_size_m=5.,spatial=dict(native_temperature_shape=[8,8]))
    case=dict(id='c0',profile='law',trial=0,design='balanced-000',observations=1,directory='law/truth-0000/n-0001')
    base=dict(selection=dict(type='rectangle',vertices=[[0,0],[8,8]]),settings=dict(reference_mode='background',reference_C=10.,level_C=.1),reference=dict(mean_C=10.))
    law=dict(covariance=spec.__dict__,indices=[[0,0]],known_mean_log10=-9.,observed_log10_k=readings.tolist())
    plan=scan.make_plan(base,study,case,law,'a'*64,'b'*64,dict(scope='full',grid=4,draws=8,backgrounds=backgrounds));plan['display_size']=16
    return plan,system,readings,sample,predict,counter,law


def test_taper_and_scan_geometry():
    w=scan.taper_window((10,12),.15);assert np.all(w[[0,-1]]==0) and np.all(w[:,[0,-1]]==0)
    assert w[5,5]==1. and np.all((w>=0)&(w<=1))
    np.testing.assert_array_equal(scan.taper_window((4,4),0),1.)
    plan,*_=setup_case();s=plan['scan'];assert len(s['patches'])==16 and s['model_evaluations']==129
    assert sum(p['area_m2'] for p in s['patches'])==16*16*25
    grid=GridGeometry((100,100),(40,40),5.);selection=dict(type='rectangle',vertices=[[10,12],[20,24]])
    law=dict(covariance=dict(ell_row_m=40.,ell_col_m=80.,angle_deg=90.))
    expanded=scan.scan_options(dict(scope='expanded',grid=2,draws=8),grid,selection,law)
    assert expanded['bbox']==[26,70,32,58]
    with pytest.raises(ValueError):scan.scan_options(dict(grid=8),grid,dict(type='point',vertices=[[1.5,1.5]]),law)


def test_localized_influence_and_common_sampling(tmp_path):
    plan,system,d,sample,predict,counter,_=setup_case()
    result,products,coords=scan.run_scan(plan,system,d,sample,predict,tmp_path)
    assert counter==dict(samples=8,predictions=129)
    nonzero=[p for p in result['patches'] if p['resolved_effect']]
    assert len(nonzero)==1 and nonzero[0]['id']=='p01-01' and nonzero[0]['rank']==1
    assert nonzero[0]['field_rms_C']>0
    assert all(p['top5_frequency']==0 for p in result['patches'] if not p['resolved_effect'])
    result=scan.write_products(tmp_path,result,products,coords)
    assert (tmp_path/result['score_map']['file']).is_file()
    with np.load(tmp_path/'scan_products.npz') as a:assert a['field_rms_C'].shape==(4,4)
    # Outside the affected patch, examples are the unmodified reference.
    example=products['input_example'][5];reference=products['reference_input'];outside=np.ones((16,16),bool);outside[4:8,4:8]=False
    np.testing.assert_array_equal(example[outside],reference[outside])


def test_resume_replays_only_uncommitted_draws_and_verifies_reference(tmp_path):
    plan,system,d,sample,predict,counter,_=setup_case()
    class Interrupted(Exception):pass
    def interrupt(done,total):
        if done==1+16+3:raise Interrupted()
    with pytest.raises(Interrupted):scan.run_scan(plan,system,d,sample,predict,tmp_path,progress=interrupt)
    before=counter['predictions'];res,products,_=scan.run_scan(plan,system,d,sample,predict,tmp_path,resume=True)
    assert counter['predictions']-before==7*16
    plan2,system2,d2,sample2,predict2,_,_=setup_case();_,fresh,_=scan.run_scan(plan2,system2,d2,sample2,predict2,tmp_path/'fresh')
    for k in products:np.testing.assert_array_equal(products[k],fresh[k])
    (tmp_path/'reference-0.npy').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='integrity'):scan.run_scan(plan,system,d,sample,predict,tmp_path,resume=True)


def test_multiple_fixed_backgrounds_are_not_pooled_variance(tmp_path):
    plan,system,d,sample,predict,counter,_=setup_case(backgrounds=2)
    # Compare raw-temperature and QoI variance without a float32 subtraction
    # changing the representable anomaly values.
    plan['settings']['reference_mode']='custom';plan['settings']['reference_C']=0.;plan['fixed_reference_C']=0.
    res,products,_=scan.run_scan(plan,system,d,sample,predict,tmp_path)
    assert counter==dict(samples=9,predictions=258)
    j=5;row=res['patches'][j];x=np.asarray(row['qoi_samples']['mean_warming_C'])
    assert products['output_sd'][j,0,0]**2==pytest.approx(x.var(axis=1,ddof=1).mean(),abs=1e-12)
    assert len(row['field_rms_by_background_C'])==2


def test_scan_plan_validation_and_prepare_cli(tmp_path):
    from subsurface_uq.visualization.study_dashboard import digest
    plan,_,_,_,_,_,law=setup_case();source=tmp_path/'study';directory=source/plan['case']['directory'];directory.mkdir(parents=True)
    path=directory/'input_summary.json';path.write_text(json.dumps(law));manifest=dict(configuration=dict(shape=[16,16],cell_size_m=5.,reference_id='RUN_TEST',compact_storage=dict(temperature_shape=[8,8])))
    (source/'manifest.json').write_text(json.dumps(manifest));plan['source_manifest_sha256']=digest(source/'manifest.json');plan['input_summary_sha256']=digest(path)
    scan.validate_plan(plan,source);p=tmp_path/'plan.json';p.write_text(json.dumps(plan));out=tmp_path/'prepared'
    scan.main(['--study-dir',str(source),'--plan',str(p),'--output-dir',str(out)])
    assert (out/'plan.json').is_file() and not (out/'reference-0.npy').exists()
    plan['scan']['model_evaluations']=1
    with pytest.raises(ValueError,match='budget'):scan.validate_plan(plan,source)


def test_execute_cli_and_async_planner_preserve_source(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from subsurface_uq.surrogates import frozen_temperature
    from subsurface_uq.visualization.study_dashboard import digest
    from subsurface_uq.visualization.study_server import RegionManager
    from test_spatial_region import wait_job
    plan,system,d,sample,predict,counter,law=setup_case();source=tmp_path/'source';directory=source/plan['case']['directory'];directory.mkdir(parents=True)
    meta=dict(kind='analytical_validation_only',fixed_run_id='RUN_TEST',release25=dict(random_k=False,cell_size_m=5.,background_temperature=10.),paths={'cnn1_dir':'/test/model'},files_sha256={'/test/model/weights.pt':'a'*64})
    manifest=dict(status='complete',model=meta,configuration=dict(shape=[16,16],cell_size_m=5.,reference_id='RUN_TEST',compact_storage=dict(temperature_shape=[8,8])))
    (source/'manifest.json').write_text(json.dumps(manifest));summary=directory/'input_summary.json';summary.write_text(json.dumps(law))
    plan['source_manifest_sha256']=digest(source/'manifest.json');plan['input_summary_sha256']=digest(summary);path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    model=SimpleNamespace(metadata=meta,input_shape=(16,16),cell_size_m=5.,predict_temperature=predict)
    monkeypatch.setattr(frozen_temperature,'load_frozen_temperature_model',lambda *a,**kw:model)
    class Sampler:
        def __init__(self,*a,**kw):self.metadata={'kind':'analytical_validation_only'}
        def sample_residual(self,seed):return sample(seed)
    monkeypatch.setattr(scan,'GSToolsReferenceFFTSampler',Sampler)
    out=tmp_path/'executed';scan.main(['--study-dir',str(source),'--plan',str(path),'--output-dir',str(out),'--model-config','analytical.yaml','--execute'])
    result=json.loads((out/'scan_result.json').read_text());assert result['model_source_verification']['status']=='matched' and result['model_evaluations']==129
    ledger=json.loads((out/'result_files.json').read_text());assert all(digest(out/name)==checksum for name,checksum in ledger.items())
    assert not list(out.glob('*ensemble*.npy'))
    with pytest.raises(ValueError,match='already completed'):scan.main(['--study-dir',str(source),'--plan',str(path),'--output-dir',str(out),'--resume'])
    # The browser prepares the verified plan without loading any model.
    np.save(directory/'temperature_ensemble.npy',np.arange(8,dtype=np.float32)[:,None,None]+np.ones((8,8),np.float32)*10.)
    (directory/'result_files.json').write_text(json.dumps({v.name:digest(v) for v in directory.iterdir() if v.is_file()}))
    viewer=tmp_path/'viewer';viewer.mkdir();case={**plan['case'],'family':'gaussian','n':8}
    study=dict(study_id='test',reference='RUN_TEST',input_shape=[16,16],background=10.,cell_size_m=5.,spatial=dict(native_temperature_shape=[8,8]),cases=[case])
    (viewer/'analysis.json').write_text(json.dumps(study));(viewer/'viewer_manifest.json').write_text(json.dumps(dict(source_manifest_sha256=digest(source/'manifest.json'),output_sha256={'analysis.json':digest(viewer/'analysis.json')})))
    before={v:digest(v) for v in source.rglob('*') if v.is_file()};manager=RegionManager(source,viewer)
    try:
        base=wait_job(manager,manager.submit_exploration(dict(case_id='c0',selection=plan['selection'],options=plan['settings'])));assert base['status']=='complete'
        prepared=wait_job(manager,manager.submit_exploration(dict(operation='scan_plan',case_id='c0',base_key=base['result']['cases'][0]['cache_key'],scan=dict(scope='full',grid=4,draws=8))));assert prepared['status']=='complete',prepared
        exported=prepared['result']['cases'][0]['localized_scan_plan'];scan.validate_plan(exported,source)
        assert exported['scan']['model_evaluations']==129 and before=={v:digest(v) for v in source.rglob('*') if v.is_file()}
    finally:manager.close()
