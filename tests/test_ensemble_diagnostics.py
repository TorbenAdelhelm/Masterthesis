"""Scientific checks for nonlinear screening and held-out whole-field coverage."""
from hashlib import sha256
import json
import numpy as np
import pytest

from subsurface_uq.statistics.dependence import dependence_screen
from subsurface_uq.statistics.simultaneous import calibration_rank, ensemble_split, simultaneous_bands


def test_quadratic_dependence_missed_by_linear_correlation():
    rng=np.random.default_rng(8);signal=np.linspace(-2,2,128)
    x=np.column_stack([signal,rng.normal(size=128),np.ones(128)])
    result=dependence_screen(x,signal**2,permutations=99,seed=14)
    assert result['pearson_r2'][0]<1e-20
    assert result['scores'][0]>.2
    assert result['scores'][0]>result['scores'][1]*5
    assert result['bonferroni_p'][0]<.05
    assert not result['usable'][2] and result['scores'][2]==0 and result['permutation_p'][2]==1
    again=dependence_screen(x,signal**2,permutations=99,seed=14)
    assert again['scores']==result['scores'] and again['permutation_p']==result['permutation_p']


def test_dependence_is_affine_invariant_and_not_an_additive_allocation():
    rng=np.random.default_rng(8);x=rng.normal(size=(80,2));y=x[:,0]**2
    original=dependence_screen(x,y,permutations=0)
    transformed=dependence_screen(x*3-12,y*7+10.6,permutations=0)
    np.testing.assert_allclose(original['scores'],transformed['scores'],atol=1e-12)
    duplicate=dependence_screen(np.column_stack([y,y,y]),y,permutations=0)
    assert sum(duplicate['scores'])>2.99
    with pytest.raises(ValueError,match='constant'):
        dependence_screen(x,np.ones(len(x)))
    with pytest.raises(ValueError,match='Finite'):
        dependence_screen(x,np.full(len(x),np.nan))


def test_calibration_rank_and_small_calibration_failure():
    assert calibration_rank(150,.05)==144
    assert calibration_rank(19,.05)==19
    with pytest.raises(ValueError,match='Too few'):
        calibration_rank(8,.05)
    with pytest.raises(ValueError):ensemble_split(10,.7,.5)


def test_joint_bands_cover_whole_fields_and_use_separate_splits():
    fields=10.6+np.random.default_rng(9).normal(size=(500,8,8))
    result,products=simultaneous_bands(fields,seed=7,tile_rows=3)
    assert len(result['fit_ids'])==200 and len(result['calibration_ids'])==150 and len(result['test_ids'])==150
    assert set(result['fit_ids']).isdisjoint(result['test_ids'])
    assert set(result['fit_ids']).isdisjoint(result['calibration_ids'])
    assert set(result['calibration_ids']).isdisjoint(result['test_ids'])
    assert .90<result['pointwise_mean_cell_coverage']<.99
    assert result['pointwise_whole_field_coverage']['fraction']<.2
    assert result['simultaneous_whole_field_coverage']['fraction']>.85
    assert result['simultaneous_mean_width_C']>result['pointwise_mean_width_C']
    assert np.all(products['simultaneous_lower_C']<=products['pointwise_lower_C']+1e-10)
    assert np.all(products['simultaneous_upper_C']>=products['pointwise_upper_C']-1e-10)
    # The independent test fields must never affect fitted maps or calibration.
    changed=fields.copy();changed[result['test_ids']]+=100
    altered,maps=simultaneous_bands(changed,seed=7,tile_rows=2)
    np.testing.assert_allclose(maps['fit_mean_temperature_C'],products['fit_mean_temperature_C'])
    np.testing.assert_allclose(maps['simultaneous_lower_C'],products['simultaneous_lower_C'])
    assert altered['maximum_standardized_residual_cutoff']==pytest.approx(result['maximum_standardized_residual_cutoff'])
    assert altered['simultaneous_whole_field_coverage']['count']==0


def test_band_is_temperature_translation_equivariant_and_handles_zero_spread():
    rng=np.random.default_rng(22);latent=rng.normal(size=(240,1,1))
    fields=latent*np.linspace(.2,.8,20).reshape(1,4,5)
    a,pa=simultaneous_bands(fields,seed=12)
    b,pb=simultaneous_bands(fields+10.6,seed=12)
    assert a['simultaneous_whole_field_coverage']['count']==b['simultaneous_whole_field_coverage']['count']
    np.testing.assert_allclose(pb['simultaneous_upper_C'],pa['simultaneous_upper_C']+10.6)
    # A single common latent mode gives the same pointwise and joint bands.
    np.testing.assert_allclose(pa['simultaneous_upper_C'],pa['pointwise_upper_C'],atol=1e-12)
    fixed,maps=simultaneous_bands(np.full((100,4,5),10.6))
    assert fixed['maximum_standardized_residual_cutoff']==0
    assert fixed['simultaneous_whole_field_coverage']['fraction']==1
    np.testing.assert_allclose(maps['simultaneous_upper_C'],10.6)


def test_case_cli_writes_portable_report_without_changing_source(tmp_path):
    from subsurface_uq.experiments.ensemble_diagnostics import run
    study=tmp_path/'source';case=study/'gaussian/truth-0000/balanced-000/n-0128';case.mkdir(parents=True)
    rng=np.random.default_rng(11);previews=rng.normal(-9,.2,size=(100,8,8)).astype(np.float32)
    fields=(10.6+((previews[:,:2,:2].mean((1,2))+9)**2)[:,None,None]+rng.normal(0,.03,(100,8,8))).astype(np.float32)
    np.save(case/'temperature_ensemble.npy',fields);np.save(case/'log_permeability_previews.npy',previews)
    records=[dict(sample_index=i,input_preview_sha256=sha256(np.ascontiguousarray(v).view(np.uint8)).hexdigest()) for i,v in enumerate(previews)]
    (case/'prediction_records.json').write_text(json.dumps(records))
    ledger={p.name:sha256(p.read_bytes()).hexdigest() for p in case.iterdir()}
    (case/'result_files.json').write_text(json.dumps(ledger))
    (study/'manifest.json').write_text(json.dumps(dict(configuration=dict(shape=[16,16],cell_size_m=5.,reference_id='RUN_TEST'))))
    result=run(study,'gaussian/truth-0000/balanced-000/n-0128',tmp_path/'report',region=[2,6,2,6],grid=4,permutations=39,threads=1)
    assert result['context']['model_evaluations']==0
    assert len(result['bands']['test_ids'])==30
    assert (tmp_path/'report/report.html').exists()
    assert (tmp_path/'report/figures/dependence.png').exists()
    assert (tmp_path/'report/figures/excursion_envelope.png').exists()
    assert (tmp_path/'report/native_bands.npz').exists()
    for name,expected in ledger.items():assert sha256((case/name).read_bytes()).hexdigest()==expected
    with pytest.raises(FileExistsError):
        run(study,'gaussian/truth-0000/balanced-000/n-0128',tmp_path/'report',grid=4,permutations=39)
