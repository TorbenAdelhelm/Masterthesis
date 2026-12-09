"""Tests for the read-only, saved-QoI dashboard, independent of neural models."""
import json

import numpy as np
from PIL import Image
import pytest
from scipy.stats import binom, binomtest

from subsurface_uq.visualization.study_dashboard import (
    build_dashboard, digest, inside, moments, quantile_interval, scalar_analysis, joint_receptor_risk,
    empirical_tail_mean, probability_intervals,
)


def fixture_study(tmp_path, *, maps=False):
    source=tmp_path/'RUN_4';source.mkdir()
    image=source/'browser/tile.png';image.parent.mkdir()
    Image.new('RGB',(12,12),'#21918c').save(image)
    roles=['input','output','input_error','output_error','input_deviation','output_deviation']
    profile='RUN_4_gaussian'
    old=[]
    names=['receptor_001','warming_area_gt_0.1C_m2']
    for count in [0,64]:
        directory=source/profile/'truth-0000'/('prior' if count==0 else 'balanced-000/n-0064')
        directory.mkdir(parents=True)
        a=np.column_stack([10.6+np.arange(8)/10+(0.2 if count else 0),np.arange(8)*25.])
        np.save(directory/'qoi_samples.npy',a)
        summary=dict(scenario=profile,trial=0,design='prior' if count==0 else 'balanced-000',
                     n_measurements=count,n_samples=8,qoi_names=names,
                     qoi_truth={names[0]:10.9,names[1]:75.},
                     field_statistics={'U_RMS':.1},field_convergence=[],mean_field_truth_rmse_C=.1)
        (directory/'summary.json').write_text(json.dumps(summary))
        interval=binomtest(4,8).proportion_ci(method='exact')
        risk=dict(comparison='>',thresholds=[dict(threshold_C=.1,probability_map='exceedance_probability_00.npy',
             expected_excess_map='expected_excess_00.npy',checkpoints=[dict(n_samples=8,receptors={
             'receptor_001':dict(exceedance_count=4,count=8,probability=.5,
                 probability_ci95=[float(interval.low),float(interval.high)],
                 expected_excess_C=.1,conditional_excess_C=.2)})])])
        (directory/'risk.json').write_text(json.dumps(risk))
        (directory/'prediction_records.json').write_text(json.dumps([{}]*8))
        if maps:
            for name in ['temperature_mean','temperature_std','temperature_q05','temperature_q50','temperature_q95','temperature_width90']:
                np.save(directory/(name+'.npy'),np.full((3,4),10.8 if name!='temperature_std' else .1))
            (directory/'risk').mkdir()
            np.save(directory/'risk/exceedance_probability_00.npy',np.full((3,4),a[:,1].mean()/(3*4*25)))
            np.save(directory/'risk/expected_excess_00.npy',np.full((3,4),.02))
        ledger={p.relative_to(directory).as_posix():digest(p) for p in directory.rglob('*') if p.is_file()}
        (directory/'result_files.json').write_text(json.dumps(ledger))
        old.append(dict(label=f'{profile} | {count}',native_arrays=directory.relative_to(source).as_posix(),
                        n_samples=8,images={role:image.name for role in roles},native_views={}))
    payload=dict(cases=old,roles=roles,labels=roles,limits={r:[-1,1] for r in roles},tile=4,columns=2,
                 native_input_shape=[5,5],native_temperature_shape=[3,4])
    (source/'ensemble_browser.html').write_text('const study='+json.dumps(payload)+', picker=null;')
    manifest=dict(status='complete',study_id='controlled-test',planned_cases=2,model_evaluations=18,reference_id='RUN_4',
      configuration=dict(n_samples=8,n_truths=1,sample_budgets=[4,8],shape=[5,5],cell_size_m=5.,risk_thresholds_C=[.1],
                         scenarios={profile:dict(covariance=dict(family='gaussian'))}),
      model=dict(release25=dict(background_temperature=10.6),qoi=dict(receptors=[[1,1]],mean_anomaly_roi=None)),
      report_sha256={'ensemble_browser.html':digest(source/'ensemble_browser.html'),'browser/tile.png':digest(image)})
    (source/'manifest.json').write_text(json.dumps(manifest))
    return source


def test_statistics_distinguish_mc_error_predictive_spread_and_reference_error():
    x=np.arange(10,dtype=float)
    s=scalar_analysis(x,3.,[5,10])
    assert s['mean']==4.5
    assert s['sd']==pytest.approx(np.std(x,ddof=1))
    assert s['sem']==pytest.approx(s['sd']/np.sqrt(10))
    assert s['bias_to_truth']==1.5
    assert s['crps']==pytest.approx(np.abs(x-3).mean()-.5*np.abs(x[:,None]-x).mean())
    assert s['prefixes'][-1]['budget']==10
    assert s['prefixes'][-1]['mean']==s['mean']
    assert sum(h['n'] for h in s['halves'])==10
    assert s['mean_ci95'][0]<s['mean']<s['mean_ci95'][1]
    constant=scalar_analysis([10.621637344360352]*500,10.621637344360352,[100,250,500])
    assert constant['sd']==constant['sem']==constant['crps']==0.


def test_tail_means_preserve_exact_mass_with_noninteger_boundaries_and_ties():
    assert empirical_tail_mean([0,1,2,3],.625)==pytest.approx((3+.5*2)/1.5)
    assert empirical_tail_mean([0,1,2,3],.625,upper=False)==pytest.approx(.5/1.5)
    assert empirical_tail_mean([2]*500)==pytest.approx(2.)
    s=scalar_analysis(np.arange(500),0,[])
    assert s['upper_tail_mean95']==pytest.approx(np.mean(np.arange(475,500)))
    assert s['lower_tail_mean05']==pytest.approx(np.mean(np.arange(25)))
    assert s['tail_mass_samples']==25


def test_decision_probability_bounds_match_exact_cp_and_widen_for_multiple_cases():
    pointwise=probability_intervals(500)
    simultaneous=probability_intervals(500,12)
    for k in [0,1,25,250,499,500]:
        expected=binomtest(k,500).proportion_ci(method='exact')
        assert pointwise[k]==pytest.approx([expected.low,expected.high])
        assert simultaneous[k][0]<=pointwise[k][0]
        assert simultaneous[k][1]>=pointwise[k][1]
    assert pointwise[0][1]>0


def test_quantile_intervals_have_binomial_coverage_and_explicit_open_tails():
    n=500
    for p in [.05,.5,.95]:
        bounds=quantile_interval(np.arange(1,n+1),p)
        lo,hi=(int(v) for v in bounds)
        assert binom.cdf(hi-1,n,p)-binom.cdf(lo-1,n,p)>=.95
    assert quantile_interval([1,2,3,4],.05)[0] is None
    assert quantile_interval([1,2,3,4],.95)[1] is None
    assert quantile_interval([2]*500,.5)==[2.,2.]
    with pytest.raises(ValueError):
        moments([1,np.nan])


def test_joint_receptor_events_keep_float32_threshold_ties_and_exact_intervals():
    x=np.array([[10.6,10.6],[11.6,11.6],[11.8,10.6],[11.8,11.8]],dtype=np.float32)
    mask=(x-np.float32(10.6))>np.float32(1.)
    r={'comparison':'>','thresholds':[{'threshold_C':1.,'checkpoints':[{'n_samples':4,
       'receptors':{f'receptor_{j+1:03d}':{'exceedance_count':int(mask[:,j].sum())} for j in range(2)}}]}]}
    row=joint_receptor_risk(x,r,10.6)[0]
    assert row['any_receptor']['exceedance_count']==2
    assert row['all_receptors']['exceedance_count']==1
    assert row['any_receptor']['probability']==.5
    assert row['all_receptors']['probability_ci95'][1]>.25
    r['thresholds'][0]['checkpoints'][0]['receptors']['receptor_001']['exceedance_count']=0
    with pytest.raises(ValueError,match='disagree'):
        joint_receptor_risk(x,r,10.6)


def test_export_preserves_sources_checks_integrity_and_uses_paired_differences(tmp_path):
    source=fixture_study(tmp_path)
    before={p.relative_to(source).as_posix():digest(p) for p in source.rglob('*') if p.is_file()}
    output=build_dashboard(source,map_size=0)
    after={p.relative_to(source).as_posix():digest(p) for p in source.rglob('*') if p.is_file()}
    assert before==after
    data=json.loads((output/'analysis.json').read_text(encoding='utf-8'))
    assert len(data['cases'])==2 and len(data['qois'])==2
    assert data['qois'][0]['kind']=='receptor' and data['background']==10.6
    assert data['qois'][1]['unit']=='km²' and data['qois'][1]['scale']==1e-6
    s=data['contrasts'][0]['qois']['receptor_001']
    assert s['mean']==pytest.approx(.2)
    assert s['sem']<1e-12  # Common-index differences, not independent-case SEM.
    assert data['cases'][0]['statistics']['receptor_001']['mean']>10.6  # Raw units retained.
    assert data['cases'][0]['risk']['comparison']=='>'
    assert data['cases'][0]['images']['input'].startswith('../RUN_4/browser/')
    assert '__STUDY_DATA__' not in (output/'index.html').read_text(encoding='utf-8')
    assert 'Temperature quantities' in (output/'index.html').read_text(encoding='utf-8')
    proof=json.loads((output/'viewer_manifest.json').read_text())
    assert proof['original_results_modified'] is False
    assert proof['new_model_evaluations']==0
    assert len((output/'qoi_samples.csv').read_text(encoding='utf-8-sig').splitlines())==17
    assert build_dashboard(source,output,map_size=0)==output


def test_modified_scalars_and_incomplete_studies_are_rejected(tmp_path):
    source=fixture_study(tmp_path)
    sample=next(source.rglob('qoi_samples.npy'))
    np.save(sample,np.ones((8,2)))
    with pytest.raises(ValueError,match='Checksum mismatch'):
        build_dashboard(source,map_size=0)
    manifest=json.loads((source/'manifest.json').read_text());manifest['status']='temperatures'
    (source/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='complete manifest'):
        build_dashboard(source,map_size=0)


def test_native_decision_samples_and_crop_events_are_preserved(tmp_path):
    source=fixture_study(tmp_path)
    for directory in [p.parent for p in source.rglob('qoi_samples.npy')]:
        a=np.load(directory/'qoi_samples.npy')
        native=a[:,:1].astype(np.float32)
        a[:,0]=native[:,0]
        np.save(directory/'qoi_samples.npy',a)
        risk=json.loads((directory/'risk.json').read_text())
        count=int(((native[:,0]-np.float32(10.6))>np.float32(.1)).sum())
        risk['thresholds'][0]['checkpoints'][0]['receptors']['receptor_001']['exceedance_count']=count
        (directory/'risk.json').write_text(json.dumps(risk))
        (directory/'risk').mkdir()
        np.savez(directory/'risk/risk_samples.npz',receptor_temperature_C=native,
                 thresholds_C=np.array([.1]),area_m2=a[:,1:])
        ledger={p.relative_to(directory).as_posix():digest(p) for p in directory.rglob('*') if p.is_file() and p.name!='result_files.json'}
        (directory/'result_files.json').write_text(json.dumps(ledger))
    output=build_dashboard(source,map_size=0)
    data=json.loads((output/'analysis.json').read_text(encoding='utf8'))
    for case in data['cases']:
        receptors=case['decision_receptors']['receptor_001']
        assert receptors['dtype']=='float32'
        assert receptors['temperature']==case['samples']['receptor_001']
        expected=(np.array(receptors['temperature'],np.float32)-np.float32(10.6)).tolist()
        assert receptors['warming']==expected
        assert case['crop_risk'][0]['exceedance_count']==7
        assert case['crop_risk'][0]['probability']==7/8


def test_output_and_resource_paths_cannot_overwrite_the_frozen_study(tmp_path):
    source=fixture_study(tmp_path)
    for output in [source,source/'new',source.parent]:
        with pytest.raises(ValueError,match='separate directory'):
            build_dashboard(source,output,map_size=0)
    with pytest.raises(ValueError,match='Non-relative'):
        inside(source,'../outside.json')
    other=tmp_path/'unrelated';other.mkdir();(other/'keep.txt').write_text('original')
    with pytest.raises(ValueError,match='not an existing generated'):
        build_dashboard(source,other,map_size=0)


def test_native_map_previews_share_scales_and_do_not_replace_arrays(tmp_path):
    source=fixture_study(tmp_path,maps=True)
    output=build_dashboard(source,map_size=2,verify_full=True)
    data=json.loads((output/'analysis.json').read_text(encoding='utf-8'))
    assert len(data['maps'])==8
    spatial=data['cases'][0]['spatial_risk'][0]
    assert spatial['expected_area_m2']==pytest.approx(87.5)
    assert spatial['integrated_positive_excess_C_m2']==pytest.approx(.02*3*4*25)
    assert spatial['probability_footprint_m2']['0.05']==300
    assert spatial['probability_footprint_m2']['0.5']==0
    mean=next(m for m in data['maps'] if m['id']=='mean')
    assert mean['limits'][0]==pytest.approx(.2)
    probability=next(m for m in data['maps'] if m['id']=='prob0')
    assert probability['limits']==[0,1]
    for c in data['cases']:
        assert c['maps']['mean']['shape']==[3,4]
        assert c['maps']['mean']['display_shape']==[2,2]
        assert Image.open(output/c['maps']['mean']['url']).size==(2,2)
    assert data['verification']['mode']=='all recorded artifacts'
