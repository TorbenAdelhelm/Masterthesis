import numpy as np
import pytest

from subsurface_uq.visualization.spatial_explorer import output_query,input_query,find_clusters,plan_measurements,write_products
from subsurface_uq.visualization.spatial_region import GridGeometry
from subsurface_uq.visualization.study_server import csv_export
from subsurface_uq.visualization.study_dashboard import digest


def query(tmp_path,fields,mode='background',selection=None,**options):
    path=tmp_path/'temperature_ensemble.npy';np.save(path,np.asarray(fields,dtype=np.float32))
    grid=GridGeometry(fields.shape[1:],fields.shape[1:],5.)
    selection=selection or dict(type='rectangle',vertices=[[0,0],[fields.shape[2],fields.shape[1]]])
    result,products=output_query(path,grid=grid,selection=selection,options=dict(reference_mode=mode,**options),background=10.,chunk_samples=100)
    return result,products,path,grid


def test_reference_definitions_and_variances(tmp_path):
    pattern=np.array([[0,1],[2,3]],dtype=np.float32)
    fields=np.arange(4,dtype=np.float32)[:,None,None]+pattern+10
    fixed,p,_,_=query(tmp_path,fields,'region_mean')
    centered,c,_,_=query(tmp_path,fields,'draw_mean')
    raw,b,_,_=query(tmp_path,fields)
    custom,a,_,_=query(tmp_path,fields,'custom',reference_C=9.)
    assert fixed['reference']['mean_C']==13.
    assert np.mean(fixed['samples']['mean_warming_C'])==pytest.approx(0)
    np.testing.assert_allclose(centered['samples']['mean_warming_C'],0,atol=1e-12)
    np.testing.assert_allclose(c['variance'],0,atol=1e-12)
    np.testing.assert_allclose(p['variance'],np.var(fields.astype(float),axis=0,ddof=1))
    np.testing.assert_allclose(a['variance'],b['variance'])
    np.testing.assert_allclose(np.array(custom['samples']['mean_warming_C'])-raw['samples']['mean_warming_C'],1)
    assert centered['events']['all_cells']['count']==0 and centered['events']['any_cell']['count']==4
    assert raw['batch_size']<=4
    assert all(v.ndim==2 for v in p.values())
    assert raw['statistics']['mean_warming_C']['variance']==pytest.approx(5/3)
    np.testing.assert_allclose(raw['samples']['spatial_variance_C2'],1.25)


def test_native_threshold_ties_and_one_cell_variance(tmp_path):
    fields=np.array([[[0.]],[[.1]],[[.2]]],dtype=np.float32)
    path=tmp_path/'ties.npy';np.save(path,fields)
    r,p=output_query(path,grid=GridGeometry((1,1),(1,1),1.),selection=dict(type='point',vertices=[[.5,.5]]),options=dict(level_C=.1),background=0.)
    assert r['events']['all_cells']['count']==1
    assert p['probability'][0,0]==1/3
    assert r['samples']['spatial_variance_C2']==[0.,0.,0.]
    assert r['samples']['spatial_sd_C']==[0.,0.,0.]


def test_cell_spread_and_regional_spread_are_distinct(tmp_path):
    fields=np.array([[[10.,12.]],[[12.,10.]]],np.float32)
    r,p,_,_=query(tmp_path,fields,level_C=.5)
    assert r['cell_spread']['mean_cell_variance']==pytest.approx(2.)
    assert r['cell_spread']['mean_cell_sd']==pytest.approx(np.sqrt(2))
    assert r['statistics']['mean_warming_C']['sd']==0
    assert r['samples']['spatial_sd_C']==[1.,1.]
    assert r['statistics']['spatial_sd_C']['variance']==0
    assert np.mean(p['probability'])==pytest.approx(np.mean(r['samples']['warming_fraction']))
    descriptors=write_products(tmp_path/'views',p,'output')
    assert descriptors['sd']['unit']=='°C'
    assert descriptors['sd']['limits'][0]==pytest.approx(np.sqrt(2))
    with np.load(tmp_path/'views/native_products.npz') as stored:
        assert 'sd' not in stored.files  # SD previews must not duplicate native arrays.


def test_float64_threshold_semantics_and_dtype_are_recorded(tmp_path):
    path=tmp_path/'double.npy';np.save(path,np.array([[[0.]],[[.1]],[[.2]]],np.float64))
    r,p=output_query(path,grid=GridGeometry((1,1),(1,1),1.),selection=dict(type='point',vertices=[[.5,.5]]),options=dict(level_C=.1),background=0.)
    assert r['native_dtype']=='float64'
    assert r['events']['all_cells']['count']==1 and p['probability'][0,0]==1/3


def test_cellwise_cluster_probabilities_are_not_joint_probabilities(tmp_path):
    fields=np.array([[[11.,10.],[10.,10.]],[[10.,11.],[10.,10.]]],np.float32)
    r,p,path,g=query(tmp_path,fields,level_C=.5)
    result,labels=find_clusters(p,r,dict(rule='probability',cutoff=.4,min_cells=2,joint=True),cell_size_m=5,path=path)
    assert len(result['clusters'])==1
    cluster=result['clusters'][0]
    assert cluster['n_cells']==2 and cluster['area_m2']==50
    assert cluster['bbox']==[0,1,0,2]
    assert cluster['joint']['count']==0 and cluster['joint']['probability']==0
    assert cluster['joint']['ci95'][1]>0
    assert np.all(p['probability'][0]==.5)


def test_cluster_connectivity_masks_and_minimum_size():
    mask=np.ones((3,3),bool);field=np.eye(3)
    p=dict(mask=mask,mean=field,variance=field)
    base=dict(bbox=[4,7,8,11],domain='input')
    four,_=find_clusters(p,base,dict(rule='variance',cutoff=.5,min_cells=1,connectivity=4),cell_size_m=2)
    eight,_=find_clusters(p,base,dict(rule='variance',cutoff=.5,min_cells=1,connectivity=8),cell_size_m=2)
    assert len(four['clusters'])==3 and len(eight['clusters'])==1
    assert eight['clusters'][0]['n_cells']==3
    assert eight['clusters'][0]['centroid_row']==5.5
    assert eight['clusters'][0]['bbox']==[4,7,8,11]
    assert {tuple(c['bbox']) for c in four['clusters']}=={(4,5,8,9),(5,6,9,10),(6,7,10,11)}
    p['mask'][1,1]=False
    masked,_=find_clusters(p,base,dict(rule='variance',cutoff=.5,min_cells=2,connectivity=8),cell_size_m=2)
    assert not masked['clusters']


def test_input_domain_uses_native_analytical_moments_outside_temperature_crop(tmp_path):
    mean=np.arange(64,dtype=np.float32).reshape(8,8)-10;sd=np.full((8,8),.2,np.float32)
    np.save(tmp_path/'mean.npy',mean);np.save(tmp_path/'std.npy',sd)
    result,p=input_query(tmp_path/'mean.npy',tmp_path/'std.npy',grid=GridGeometry((8,8),(4,4),5),selection=dict(type='rectangle',vertices=[[0,0],[2,2]]))
    assert result['domain']=='input' and result['n']==0 and result['n_cells']==4
    assert result['summary']['mean_pointwise_variance']==pytest.approx(.04)
    np.testing.assert_allclose(p['mean'],mean[:2,:2])
    descriptors=write_products(tmp_path/'products',p,'input')
    assert descriptors['variance']['unit']=='(log10 k)²'
    assert descriptors['sd']['unit']=='log10(k/m²)'
    assert result['cell_spread']['mean_cell_sd']==pytest.approx(.2)
    with np.load(tmp_path/'products/native_products.npz') as stored:assert stored['variance'].shape==(2,2)


def test_prospective_design_matches_direct_gaussian_conditioning():
    from subsurface_uq.sampling.controlled_fields import KnownMeanConditioner
    from subsurface_uq.sampling.gstools_reference import GSToolsReferenceSpec
    grid=GridGeometry((12,12),(4,4),1.)
    law=dict(mean_log10_k=-9.,covariance=dict(family='matern32_radial',ell_row_m=3.,ell_col_m=4.,sigma_R=.2,center='median',angle_deg=0.))
    observed=[[0,0]];selection=dict(type='rectangle',vertices=[[0,0],[12,12]])
    result=plan_measurements(grid,selection,law,observed,steps=4)
    points=[(c['row'],c['column']) for c in result['candidates']]
    assert len(points)==len(set(points))==4 and (0,0) not in points
    assert np.all(np.diff([result['initial_mean_variance'],*result['remaining_mean_variance']])<=1e-14)
    system=KnownMeanConditioner(grid.input_shape,GSToolsReferenceSpec(**law['covariance']),observed+list(map(list,points)),mean_log10=-9.,cell_size_m=1.)
    q=np.column_stack(np.unravel_index(np.arange(144),(12,12)));features=system.features(q)
    direct=.04*np.maximum(1-np.sum(features*features,axis=1),0)
    assert result['remaining_mean_variance'][-1]==pytest.approx(direct.mean(),abs=1e-12)


def test_explorer_queue_cache_and_source_preservation(tmp_path):
    from test_spatial_region import manager_fixture,wait_job
    manager=manager_fixture(tmp_path)
    before={p:digest(p) for p in manager.source.rglob('*') if p.is_file()}
    request=dict(case_id='c00',domain='output',selection=dict(type='rectangle',vertices=[[0,0],[2,2]]),options=dict(reference_mode='draw_mean',level_C=.1))
    try:
        first=wait_job(manager,manager.submit_exploration(request));assert first['status']=='complete',first
        base=first['result']['cases'][0]
        csv=csv_export(first['result']).decode('utf-8-sig')
        assert 'sample_index' in csv and len(csv.splitlines())==base['n']+1
        second=wait_job(manager,manager.submit_exploration(request));assert second['result']['cases'][0]['cache_reused']
        clustered=wait_job(manager,manager.submit_exploration(dict(operation='clusters',case_id='c00',base_key=base['cache_key'],cluster=dict(rule='variance',cutoff=.01,min_cells=1,joint=True))))
        assert clustered['status']=='complete',clustered
        assert clustered['result']['cases'][0]['cluster_result']['clusters']
        assert before=={p:digest(p) for p in manager.source.rglob('*') if p.is_file()}
        (manager.explorer_cache/base['cache_key']/'native_products.npz').write_bytes(b'corrupt')
        broken=wait_job(manager,manager.submit_exploration(request))
        assert broken['status']=='error' and 'integrity' in broken['message']
    finally:manager.close()
