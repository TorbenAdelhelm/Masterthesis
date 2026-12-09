"""Independent checks for native compound events and conditional reductions."""
import json

import numpy as np
import pytest

from subsurface_uq.visualization.decision_views import (
    criteria_config, prepare_decision_views, stream_decision_products,
)
from subsurface_uq.visualization.study_dashboard import digest


def small_fields(tmp_path):
    delta=np.array([
        [[0,0,0],[0,0,0]],
        [[1,0,0],[0,0,0]],
        [[2,2,0],[0,0,0]],
        [[0,2,2],[0,0,0]],
        [[2,0,0],[0,0,0]],
        [[0,0,0],[0,0,0]],
    ],dtype=np.float32)
    path=tmp_path/'temperature_ensemble.npy';np.save(path,delta+np.float32(10))
    criterion=dict(id='test',label='Test',receptor='receptor_001',receptor_limit_C=1.,
                   area_threshold_C=1.,area_limit_m2=25.,probability_budget=.05)
    return path,delta,criterion


@pytest.mark.parametrize('chunk',[1,4,10])
def test_compound_events_native_ties_and_conditional_mcse(tmp_path,chunk):
    path,delta,c=small_fields(tmp_path)
    p=stream_decision_products(path,n=6,background=10.,cell_size_m=5.,
        thresholds=[0.,1.,2.],criteria=[c],receptors={'receptor_001':[0,0]},
        preview_size=3,chunk_samples=chunk)
    # Hand-enumerated areas and masks distinguish correlated joint events.
    np.testing.assert_array_equal(p['areas'][:,1],[0,0,50,50,25,0])
    np.testing.assert_array_equal(p['areas'][:,2],0)
    expected=np.array([[0,0,0,0],[0,0,0,0],[1,1,1,1],
                       [0,1,1,0],[1,0,1,0],[0,0,0,0]],dtype=bool)
    np.testing.assert_array_equal(p['masks'],expected)
    assert p['masks'][:,3].mean()!=p['masks'][:,0].mean()*p['masks'][:,1].mean()
    np.testing.assert_allclose(p['means'][0],(delta[2]+delta[4])/2)
    assert p['mcse'][0,0,1]==pytest.approx(1.)
    np.testing.assert_allclose(p['baseline'],delta.mean(axis=0,dtype=np.float64))
    assert np.isnan(p['mcse'][3]).all()  # One draw cannot estimate MCSE.


def test_empty_event_is_missing_not_a_zero_temperature_map(tmp_path):
    path,delta,c=small_fields(tmp_path);c['area_threshold_C']=2.
    p=stream_decision_products(path,n=6,background=10.,cell_size_m=5.,
        thresholds=[1.,2.],criteria=[c],receptors={'receptor_001':[0,0]},preview_size=2)
    assert not p['masks'][:,1].any() and not p['masks'][:,3].any()
    assert np.isnan(p['means'][1]).all() and np.isnan(p['mcse'][1]).all()
    assert p['means'].shape==(4,2,2)
    assert p['cols'].tolist()==[0,2]


def test_cache_reuse_lineage_maps_and_corruption_detection(tmp_path):
    source=tmp_path/'study';source.mkdir();output=tmp_path/'viewer';output.mkdir()
    path,delta,c=small_fields(source)
    qois=[dict(id='receptor_001',kind='receptor',label='R1',location=[0,0]),
          dict(id='warming_area_gt_1C_m2',kind='area',label='Area',threshold=1.)]
    def cases():
        return [dict(id='c00',directory='.',family='gaussian',observations=64,n=6,
                     samples={'receptor_001':(delta[:,0,0]+10.).tolist(),
                              'warming_area_gt_1C_m2':[0,0,50,50,25,0]})]
    hashes={path:digest(path)};checked=[]
    def verify(p):
        assert digest(p)==hashes[p]
        checked.append(p)
    before=digest(path)
    a=cases();meta=prepare_decision_views(a,qois,source,output,background=10.,cell_size_m=5.,
        thresholds=[1.],verify=verify,expected_hashes=hashes,digest=digest,map_size=2,supplied=[c])
    assert meta['enabled'] and checked==[path]
    assert digest(path)==before and not a[0]['decision_views']['cache_reused']
    events=a[0]['decision_views']['events']['test']
    assert events['either']['sample_indices']==[2,3,4]
    assert set(events['both']['maps'])=={'mean','difference'}
    assert set(events['receptor']['maps'])=={'mean','difference','mcse'}
    assert all((output/url).is_file() for e in events.values() for url in e['maps'].values())
    checked.clear();b=cases()
    prepare_decision_views(b,qois,source,output,background=10.,cell_size_m=5.,
        thresholds=[1.],verify=verify,expected_hashes=hashes,digest=digest,map_size=2,supplied=[c])
    assert not checked and b[0]['decision_views']['cache_reused']
    record=json.loads((output/'decision_cache/c00.json').read_text())
    assert record['inputs']['native_sha256']==before
    with (output/'decision_cache/c00.npz').open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError,match='cache checksum'):
        prepare_decision_views(cases(),qois,source,output,background=10.,cell_size_m=5.,
            thresholds=[1.],verify=verify,expected_hashes=hashes,digest=digest,map_size=2,supplied=[c])


def test_invalid_preset_or_native_draw_inventory_is_rejected(tmp_path):
    path,delta,c=small_fields(tmp_path)
    qois=[dict(id='receptor_001',kind='receptor',label='R1')]
    for key,value in [('probability_budget',1.),('area_limit_m2',-1.),('receptor','missing')]:
        with pytest.raises(ValueError):
            criteria_config(qois,[1.],[dict(c,**{key:value})])
    with pytest.raises(ValueError,match='Native temperature'):
        stream_decision_products(path,n=5,background=10.,cell_size_m=5.,thresholds=[1.],
            criteria=[c],receptors={'receptor_001':[0,0]})
