import csv
import io
import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request,urlopen

import numpy as np
import pytest

from subsurface_uq.visualization.spatial_region import GridGeometry,normalize_region,region_analysis
from subsurface_uq.visualization.study_server import RegionManager,make_server
from subsurface_uq.visualization.study_dashboard import digest


def fields(tmp_path):
    delta=np.zeros((6,4,4),np.float32)
    delta[1,0,0]=1
    delta[2,0,:2]=2
    delta[3,0,1]=2
    delta[4,0,0]=3
    delta[5,:2,:2]=3
    path=tmp_path/'temperature_ensemble.npy';np.save(path,delta+10)
    return path,delta


def test_input_output_mapping_and_cell_center_masks():
    grid=GridGeometry((8,8),(4,4),5.)
    assert grid.offset==(2,2)
    c,bbox,mask=normalize_region(dict(type='point',frame='input',vertices=[[4.7,3.2]]),grid)
    assert c['vertices']==[[2.5,1.5]] and bbox==(1,2,2,3) and mask.sum()==1
    _,bbox,mask=normalize_region(dict(type='rectangle',vertices=[[0,0],[2,2]]),grid)
    assert bbox==(0,2,0,2) and mask.sum()==4
    _,bbox,mask=normalize_region(dict(type='polygon',vertices=[[0,0],[3,0],[0,3]]),grid)
    assert mask.sum()==6  # Includes centers on the diagonal boundary.


@pytest.mark.parametrize('selection',[
    dict(type='point',frame='input',vertices=[[.5,.5]]),
    dict(type='rectangle',frame='input',vertices=[[1,1],[5,5]]),
    dict(type='point',vertices=[[4,1]]),
    dict(type='rectangle',vertices=[[0,0],[.1,.1]]),
    dict(type='polygon',vertices=[[0,0],[3,3],[0,3],[3,0]]),
])
def test_invalid_or_unavailable_regions_are_not_silently_clipped(selection):
    with pytest.raises(ValueError):normalize_region(selection,GridGeometry((8,8),(4,4),5.))


def test_native_region_statistics_joint_events_and_conditional_maps(tmp_path):
    path,delta=fields(tmp_path);truth=tmp_path/'truth.npy';np.save(truth,delta[2]+10)
    result,maps,mask,rows,cols=region_analysis(path,grid=GridGeometry((8,8),(4,4),5.),
        selection=dict(type='rectangle',vertices=[[0,0],[2,2]]),
        criteria=dict(temperature_qoi='mean_warming_C',temperature_limit_C=.9,
                      area_threshold_C=2.5,fraction_limit=.1,event='temperature'),
        background=10.,truth_path=truth,chunk_samples=2)
    assert result['n_cells']==4 and result['area_m2']==100
    np.testing.assert_allclose(result['samples']['mean_warming_C'],[0,.25,1,.5,.75,3])
    np.testing.assert_array_equal(result['samples']['warming_area_m2'],[0,0,0,0,25,100])
    assert result['risks']['temperature']['indices']==[2,5]
    assert result['risks']['area']['indices']==[4,5]
    assert result['risks']['either']['indices']==[2,4,5]
    assert result['risks']['both']['indices']==[5]
    mean=result['statistics']['mean_warming_C']
    assert mean['mean']==pytest.approx(5.5/6)
    assert mean['truth']==1
    assert mean['sem']==pytest.approx(np.std([0,.25,1,.5,.75,3],ddof=1)/np.sqrt(6))
    assert maps['conditional'][0,0]==2.5
    assert maps['mcse'][0,0]==pytest.approx(.5)
    np.testing.assert_allclose(maps['probability'],[[2/6,1/6],[1/6,1/6]])


def test_single_cell_receptor_ties_lower_risk_and_empty_event_maps(tmp_path):
    path,delta=fields(tmp_path)
    arguments=dict(grid=GridGeometry((8,8),(4,4),5.),selection=dict(type='point',vertices=[[.5,.5]]),background=10.)
    result,maps,*_=region_analysis(path,criteria=dict(temperature_limit_C=3),**arguments)
    assert result['risks']['temperature']['count']==0  # Strict > excludes ties.
    assert result['risks']['temperature']['ci95'][1]>0
    assert 'conditional' not in maps and 'mcse' not in maps
    lower,*_=region_analysis(path,criteria=dict(temperature_limit_C=1,direction='lower'),**arguments)
    assert lower['risks']['temperature']['indices']==[0,3]


def manager_fixture(tmp_path):
    source=tmp_path/'RUN';viewer=tmp_path/'viewer';directory=source/'gaussian/truth-0000/prior'
    directory.mkdir(parents=True);viewer.mkdir()
    path,delta=fields(directory)
    (directory/'result_files.json').write_text(json.dumps({'temperature_ensemble.npy':digest(path)}))
    truth=directory.parent/'truth_temperature.npy';np.save(truth,delta[2]+10)
    (directory.parent/'truth_files.json').write_text(json.dumps({'truth_temperature.npy':digest(truth)}))
    (source/'manifest.json').write_text(json.dumps({'status':'complete'}))
    analysis=dict(study_id='unit-study',reference='RUN',background=10.,cell_size_m=5.,input_shape=[8,8],
        spatial=dict(native_temperature_shape=[4,4]),cases=[dict(id='c00',profile='gaussian',family='gaussian',trial=0,
        observations=0,design='prior',n=6,directory=directory.relative_to(source).as_posix())])
    (viewer/'analysis.json').write_text(json.dumps(analysis))
    (viewer/'viewer_manifest.json').write_text(json.dumps(dict(source_manifest_sha256=digest(source/'manifest.json'),output_sha256={'analysis.json':digest(viewer/'analysis.json')})))
    return RegionManager(source,viewer)


def wait_job(manager,token):
    deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        job=manager.get(token)
        if job['status'] in {'complete','error'}:return job
        time.sleep(.01)
    raise AssertionError('Region job did not finish')


def test_async_cache_integrity_and_source_preservation(tmp_path):
    manager=manager_fixture(tmp_path)
    before={p:digest(p) for p in manager.source.rglob('*') if p.is_file()}
    request=dict(case_ids=['c00'],selection=dict(type='point',vertices=[[.5,.5]]),criteria={})
    try:
        first=wait_job(manager,manager.submit(request));assert first['status']=='complete',first
        second=wait_job(manager,manager.submit(request));assert second['status']=='complete',second
        assert second['result']['cases'][0]['cache_reused']
        assert before=={p:digest(p) for p in manager.source.rglob('*') if p.is_file()}
        result=manager.cache/second['result']['cases'][0]['cache_key']/'result.json'
        result.write_text('{}')
        broken=wait_job(manager,manager.submit(request))
        assert broken['status']=='error' and 'integrity' in broken['message']
    finally:manager.close()


def test_http_region_api_exports_and_access_boundaries(tmp_path):
    manager=manager_fixture(tmp_path);server=make_server(manager,0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    body=json.dumps(dict(case_ids=['c00'],selection=dict(type='rectangle',vertices=[[0,0],[2,2]]),criteria={})).encode()
    try:
        with urlopen(base+'/api/health') as response:assert json.load(response)['geometry']['offset_rows_cols']==[2,2]
        request=Request(base+'/api/regions',data=body,headers={'Content-Type':'application/json','Origin':base})
        with urlopen(request) as response:token=json.load(response)['id']
        job=wait_job(manager,token);assert job['status']=='complete',job
        with urlopen(base+'/api/regions/'+token+'.csv') as response:rows=list(csv.DictReader(io.StringIO(response.read().decode('utf-8-sig'))))
        assert len(rows)==6 and float(rows[2]['mean_warming_C'])==1
        with pytest.raises(HTTPError) as denied:urlopen(Request(base+'/api/regions',data=body,headers={'Content-Type':'application/json','Origin':'http://unrelated.test'}))
        assert denied.value.code==403
        with pytest.raises(HTTPError) as traversal:urlopen(base+'/viewer/%2e%2e/private.txt')
        assert traversal.value.code==403
    finally:server.shutdown();server.server_close();manager.close()


def test_entire_output_matches_direct_native_reduction_and_input_crop(tmp_path):
    path,delta=fields(tmp_path)
    grid=GridGeometry((8,8),(4,4),5.)
    kwargs=dict(grid=grid,background=10.,criteria=dict(area_threshold_C=1.5,
        temperature_limit_C=2.5,fraction_limit=.1),chunk_samples=2)
    a,*_=region_analysis(path,selection=dict(type='rectangle',vertices=[[0,0],[4,4]]),**kwargs)
    b,*_=region_analysis(path,selection=dict(type='rectangle',frame='input',vertices=[[2,2],[6,6]]),**kwargs)
    assert a['n_cells']==16 and a['area_m2']==400
    assert a['samples']==b['samples'] and a['risks']==b['risks']
    np.testing.assert_allclose(a['samples']['mean_warming_C'],delta.mean(axis=(1,2),dtype=np.float64))
    np.testing.assert_allclose(a['samples']['maximum_warming_C'],delta.max(axis=(1,2)))
    np.testing.assert_allclose(a['samples']['warming_area_m2'],(delta>1.5).sum(axis=(1,2))*25)
    assert a['risks']['temperature']['indices']==[4,5]
    with pytest.raises(ValueError,match='output window'):
        normalize_region(dict(type='rectangle',frame='input',vertices=[[0,0],[8,8]]),grid)
