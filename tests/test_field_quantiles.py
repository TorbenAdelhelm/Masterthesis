import json
import numpy as np
import pytest
from PIL import Image

from subsurface_uq.visualization import field_quantiles as fq
from subsurface_uq.visualization.spatial_region import GridGeometry
from test_input_influence import paired


def test_quantile_ranks_ties_and_nearest_real_draw():
    a=np.arange(100,dtype=float);groups=fq.ranks(a,[.5,.75,.99],.1)
    assert [g['representative_index'] for g in groups]==[49,74,98]
    assert [g['n'] for g in groups]==[10,10,6]
    assert groups[-1]['tail_count']==1
    assert groups[-1]['band_probability']==[.94,1.]
    ties=fq.ranks(np.ones(100),[.5,.99],.1)
    assert all(g['n']==100 and g['representative_index']==0 for g in ties)
    tiny=fq.ranks([0.,1.],[.5],.02)[0]
    assert tiny['nearest_draw_fallback'] and tiny['n']==1


def test_regional_statistics_paired_maps_and_shared_scales(tmp_path):
    x,path,grid,base=paired(tmp_path,n=100);sel=dict(type='rectangle',vertices=[[0,0],[2,2]])
    opt=dict(metric='spatial_sd',input_selection=sel,quantiles=[.5,.75,.99],band_width=.1)
    result,products=fq.analyze(x,path,base,grid,opt);native=np.load(path)
    np.testing.assert_allclose(result['scores'],x[:,:2,:2].std(axis=(1,2)))
    assert result['input_region']['n_sites']==4
    for g,p in zip(result['groups'],products['groups']):
        idx=g['representative_index'];ids=g['indices'];delta=native[ids]-np.float32(10.)
        np.testing.assert_array_equal(products['representatives'][idx]['temperature'],native[idx])
        np.testing.assert_allclose(p['mean'],delta.mean(axis=0,dtype=float))
        np.testing.assert_allclose(p['sd'],delta.std(axis=0,dtype=float,ddof=1))
        np.testing.assert_array_equal(p['probability'],np.mean(delta>np.float32(.1),axis=0))
        np.testing.assert_allclose(products['representatives'][idx]['difference'],native[idx]-np.float32(10.)-products['baseline']['mean'])
    result=fq.write_products(tmp_path/'maps',result,products)
    assert len({tuple(g['representative_maps']['temperature']['limits']) for g in result['groups']})==1
    for g in result['groups']:
        image=Image.open(tmp_path/'maps'/g['native_temperature']['file']);assert image.size==(4,4)
    with np.load(tmp_path/'maps/quantile_maps.npz') as arrays:
        assert arrays['output_rows'].tolist()==list(range(4))
        assert all(arrays[k].ndim<=2 for k in arrays.files)


def test_rms_and_draw_centering_use_correct_reference(tmp_path):
    from subsurface_uq.visualization.spatial_explorer import output_query
    x,path,grid,base=paired(tmp_path,n=40)
    centered,_=output_query(path,grid=grid,selection=base['selection'],options=dict(reference_mode='draw_mean'),background=10.)
    z,p=fq.analyze(x,path,centered,grid,dict(metric='rms_deviation'))
    np.testing.assert_allclose(z['scores'],np.sqrt(np.mean((x-x.mean(axis=0))**2,axis=(1,2))))
    native=np.load(path).astype(float);delta=native-native.mean(axis=(1,2),keepdims=True)
    np.testing.assert_allclose(p['baseline']['sd'],delta.std(axis=0,ddof=1))
    np.testing.assert_allclose(p['baseline']['mean'],delta.mean(axis=0),atol=1e-15)


def test_empty_preview_selection_and_bad_options_are_explicit():
    grid=GridGeometry((100,100),(10,10),5.);previews=np.zeros((30,4,4))
    with pytest.raises(ValueError,match='no saved preview sites'):
        fq.input_region(previews,grid,dict(type='rectangle',vertices=[[4,4],[8,8]]))
    for change in [dict(quantiles=[.5,.5]),dict(quantiles=[np.nan]),dict(quantiles=[1.1]),dict(band_width=0.),dict(display_size=1028)]:
        with pytest.raises(ValueError):fq.options(change,grid)


def test_fast_rectangle_geometry_matches_native_cell_mask():
    from subsurface_uq.visualization.spatial_explorer import selection_geometry
    grid=GridGeometry((12,12),(4,4),5.)
    for vertices in [[[0,0],[12,12]],[[.5,1.5],[4.5,5.5]],[[1.25,2.1],[7.7,9.3]]]:
        s=dict(type='rectangle',vertices=vertices);canonical,_,mask,n=fq.input_geometry(s,grid)
        expected,_,native=selection_geometry(s,grid,'input')
        assert canonical==expected and n==int(native.sum()) and mask is None


def test_retained_sd_levels_and_expected_conditional_maps(tmp_path):
    from test_input_influence import system_and_sampler
    from subsurface_uq.experiments.goal_oriented_conditioning import nested_experiment,linear_observation,observation_level,retained_levels
    from subsurface_uq.experiments.conditional_spatial import SpatialPilot
    system,sample,corr=system_and_sampler();readings=np.array([-8.9])
    plan=dict(input_shape=[4,4],output_shape=[4,4],cell_size_m=5.,selection=dict(type='point',vertices=[[3.5,3.5]]),
        settings=dict(reference_mode='custom',reference_C=0.,level_C=.1),fixed_reference_C=0.,target=dict(kind='qoi',qoi='mean_warming_C'),
        candidates=[dict(id='test',cells=[[3,3]])],retained_sd_fractions=[.5,.75,.99],spatial_preview_size=16,
        budget=dict(baseline_samples=400,outer_samples=8,inner_samples=64,seed=431))
    latent=linear_observation(system,readings,[[3,3]])
    for f in retained_levels(plan):
        obs=observation_level(latent,f);remaining=latent['latent_variance']*obs['noise_sd']**2/obs['variance']
        assert remaining/latent['latent_variance']==pytest.approx(f*f)
    maps=SpatialPilot(plan);result=nested_experiment(plan,system,readings,sample,lambda k:np.log10(k.astype(float)),spatial=maps)
    assert result['model_evaluations']==400+3*8*64
    for row,fields in zip(result['results'],maps.results):
        f=row['retained_sd_fraction'];expected=latent['latent_variance']*f*f
        assert row['expected_conditional_variance']==pytest.approx(expected,rel=.20)
        assert fields['output_sd'][3,3]**2==pytest.approx(row['expected_conditional_variance'],abs=1e-14)
        assert fields['input_sd'][3,3]**2==pytest.approx(expected,abs=1e-14)
        assert fields['input_sd'][0,0]==pytest.approx(0.,abs=1e-12)
    desc=maps.write(tmp_path);assert len(desc['results'])==3
    with np.load(tmp_path/'spatial_products.npz') as arrays:
        assert 'conditional-0_output_sd_change' in arrays
        assert arrays['conditional-0_output_sd'][3,3]<arrays['baseline_output_sd'][3,3]*.7
    for levels in [[0.],[1.],[np.nan],[.5,.5]]:
        with pytest.raises(ValueError):retained_levels(dict(retained_sd_fractions=levels))


def test_async_quantile_cache_and_original_preservation(tmp_path):
    from hashlib import sha256
    from test_spatial_region import wait_job
    from subsurface_uq.visualization.study_dashboard import digest
    from subsurface_uq.visualization.study_server import RegionManager
    x,path,grid,base=paired(tmp_path,n=40);source=tmp_path/'source';viewer=tmp_path/'viewer';directory=source/'profile/truth-0000/prior'
    directory.mkdir(parents=True);viewer.mkdir();x=x.astype(np.float32)
    np.save(directory/'temperature_ensemble.npy',np.load(path));np.save(directory/'log_permeability_previews.npy',x)
    records=[dict(sample_index=i,input_preview_sha256=sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()) for i,a in enumerate(x)]
    (directory/'prediction_records.json').write_text(json.dumps(records));(directory/'result_files.json').write_text(json.dumps({p.name:digest(p) for p in directory.iterdir()}))
    (source/'manifest.json').write_text(json.dumps(dict(status='complete')))
    case=dict(id='c00',profile='profile',family='gaussian',trial=0,design='prior',observations=0,n=40,directory='profile/truth-0000/prior')
    study=dict(study_id='quantiles-test',reference='RUN_TEST',background=10.,cell_size_m=5.,input_shape=[8,8],spatial=dict(native_temperature_shape=[4,4]),cases=[case])
    (viewer/'analysis.json').write_text(json.dumps(study));(viewer/'viewer_manifest.json').write_text(json.dumps(dict(source_manifest_sha256=digest(source/'manifest.json'),output_sha256={'analysis.json':digest(viewer/'analysis.json')})))
    manager=RegionManager(source,viewer);before={p:digest(p) for p in source.rglob('*') if p.is_file()}
    try:
        first=wait_job(manager,manager.submit_exploration(dict(case_id='c00',selection=base['selection'],options={})));assert first['status']=='complete'
        request=dict(operation='quantiles',case_id='c00',base_key=first['result']['cases'][0]['cache_key'],quantiles=dict(metric='spatial_sd'))
        done=wait_job(manager,manager.submit_exploration(request));assert done['status']=='complete',done
        result=done['result']['cases'][0]['quantile_result'];assert result['n']==40 and result['groups'][0]['maps']['sd']['url']
        again=wait_job(manager,manager.submit_exploration(request));assert again['result']['cases'][0]['quantile_result']['cache_reused']
        assert before=={p:digest(p) for p in source.rglob('*') if p.is_file()}
        (manager.explorer_cache/result['cache_key']/'quantile_maps.npz').write_bytes(b'bad')
        broken=wait_job(manager,manager.submit_exploration(request));assert broken['status']=='error' and 'integrity' in broken['message']
    finally:manager.close()
