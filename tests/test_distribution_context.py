import json

import pytest

from subsurface_uq.visualization.distribution_context import input_context, attach_input_context
from subsurface_uq.visualization.study_dashboard import digest
from test_study_dashboard import fixture_study


def add_input_summaries(source):
    path=source/'manifest.json'
    manifest=json.loads(path.read_text())
    profile=next(iter(manifest['configuration']['scenarios']))
    law=dict(mean_log10_k=-9.,covariance=dict(family='gaussian',sigma_R=.2,
        ell_row_m=100.,ell_col_m=120.,angle_deg=0.))
    manifest['configuration']['scenarios'][profile]=law
    cases=[]
    for index,directory in enumerate(sorted(source.glob('*/truth-0000/**/qoi_samples.npy'))):
        directory=directory.parent
        count=0 if directory.name=='prior' else 64
        # This export fixture uses a tiny output; enlarge only its declared input grid.
        manifest['configuration']['shape']=[20,20]
        cells=[[i//20,i%20] for i in range(count)]
        summary=dict(scenario=profile,trial=0,n_measurements=count,
            covariance=law['covariance'],known_mean_log10=-9.,indices=cells,
            observed_log10_k=[-9.]*count,analytic_average_variance_log10=.04 if count==0 else .01)
        file=directory/'input_summary.json';file.write_text(json.dumps(summary))
        (directory/'input_files.json').write_text(json.dumps({'input_summary.json':digest(file)}))
        cases.append(dict(id='c'+str(index),profile=profile,trial=0,observations=count,
                          directory=directory.relative_to(source).as_posix()))
    path.write_text(json.dumps(manifest))
    return cases


def test_verified_analytic_input_context_keeps_laws_and_information_states_separate(tmp_path):
    source=fixture_study(tmp_path);cases=add_input_summaries(source);checked=[]
    context=input_context(source,cases,lambda p:checked.append(p))
    assert len(checked)==2 and len(context['cases'])==2
    prior=next(c for c in cases if c['observations']==0)
    conditioned=next(c for c in cases if c['observations']==64)
    assert context['cases'][prior['id']]['remaining_prior_variance_fraction']==pytest.approx(1.)
    assert context['cases'][conditioned['id']]['remaining_prior_variance_fraction']==pytest.approx(.25)
    assert context['cases'][conditioned['id']]['rms_pointwise_sd_log10']==pytest.approx(.1)
    assert len(context['cases'][conditioned['id']]['observation_cells'])==64


@pytest.mark.parametrize('change',[{'n_measurements':3},{'known_mean_log10':-8.},
    {'analytic_average_variance_log10':.05},{'observed_log10_k':[]}])
def test_inconsistent_input_summary_is_rejected(tmp_path,change):
    source=fixture_study(tmp_path);cases=add_input_summaries(source)
    case=next(c for c in cases if c['observations']==64)
    path=source/case['directory']/'input_summary.json'
    row=json.loads(path.read_text());row.update(change);path.write_text(json.dumps(row))
    with pytest.raises(ValueError):input_context(source,cases,lambda _:None)


def test_enrichment_checks_originals_and_preserves_existing_numerical_data(tmp_path):
    from subsurface_uq.visualization.study_dashboard import build_dashboard
    source=fixture_study(tmp_path);add_input_summaries(source)
    viewer=build_dashboard(source,map_size=0)
    before={p:p.read_bytes() for p in source.rglob('*') if p.is_file()}
    analysis=json.loads((viewer/'analysis.json').read_text(encoding='utf8'))
    attach_input_context(source,viewer)
    after=json.loads((viewer/'analysis.json').read_text(encoding='utf8'))
    assert after['cases']==analysis['cases'] and after['contrasts']==analysis['contrasts']
    assert all(p.read_bytes()==data for p,data in before.items())
    proof=json.loads((viewer/'viewer_manifest.json').read_text(encoding='utf8'))
    assert digest(viewer/'analysis.json')==proof['output_sha256']['analysis.json']
    file=next(source.rglob('input_summary.json'));file.write_text(file.read_text()+' ')
    with pytest.raises(ValueError,match='checksum'):attach_input_context(source,viewer)
