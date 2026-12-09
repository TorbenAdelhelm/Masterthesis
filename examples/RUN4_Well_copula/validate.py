"""Spatial holdout for matched exact copulas. No map data enter the fit."""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from scipy.spatial.distance import cdist
import csv
import json
import sys
run = Path(__file__).resolve().parents[2] / 'run_output'
out = run / 'RUN4_Well_copula'
sys.path.insert(0,str(run.parent/'src'))
from subsurface_uq.sampling.well_copula import well_marginal, conditional_scores

def table(name,rows):
    with (out/name).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def scores(fold, wells, resolution):
    train,test=fold['train_excel_rows'],fold['test_excel_rows']
    assert not set(train).intersection(test)
    def read(ids):
        a=np.array([[float(wells[i][s]) for s in ('local_row_m','local_col_m','observed_log10_m2')] for i in ids])
        return a[:,:2],a[:,2]
    x,y=read(train)
    u,v=read(test)
    assert cdist(x,u).min()>=fold['guard_m']
    law=fold['laws']['residual']
    mu,sd=y.mean(),y.std()
    np.testing.assert_allclose([mu,sd],[law['mean'],law['total_sd']],atol=1e-10)
    L=law['correlation']['ell_row_m']
    assert L==law['correlation']['ell_col_m']
    share=law['residual_fraction']
    empirical=well_marginal(y)
    p=(np.arange(resolution)+.5)/resolution
    for family in ('lognormal','empirical'):
        z=(y-mu)/sd if family=='lognormal' else empirical.to_score(y)
        inverse=(lambda a:mu+sd*a) if family=='lognormal' else empirical.from_score
        for ell in (0,25,100):
            if ell:
                a,b=conditional_scores(x,u,z,L,ell,share)
            else:
                a,b=np.zeros(len(test)),np.ones(len(test))
            def evaluate(probs):
                return inverse(a[:,None]+b[:,None]*ndtri(probs))
            qs=evaluate(p)
            # Integrate the quantile form of CRPS, using a common midpoint rule.
            crps=(abs(qs-v[:,None])-qs*(2*p-1)).mean(axis=1)
            lo,hi=evaluate([.05,.95]).T
            for i,well in enumerate(test):
                yield dict(guard_m=fold['guard_m'],fold=fold['fold'],excel_row=well,family=family,
                           short_m=ell,observed=v[i],predicted=qs[i].mean(),crps=crps[i],lo=lo[i],hi=hi[i])

def main():
    directory=run/'run4_buffer_holdout'
    archive=json.loads((directory/'fits.json').read_text())
    m=json.loads((run/'run_recovery/RUN_4/inputs/manifest.json').read_text())
    for k in ('workbook_sha256','mapping_sha256'):
        assert archive[k]==m[k]
    with (directory/'wells.csv').open() as h:
        wells={int(r['excel_row']):r for r in csv.DictReader(h) if r['interior']=='True'}
    assert set(wells)==set(m['excel_rows']) and len(wells)==55
    np.testing.assert_allclose([float(wells[i]['observed_log10_m2']) for i in m['excel_rows']],m['logs'])
    def full(n):
        return [r for f in archive['fits'] if f['pool']=='interior' for r in scores(f,wells,n)]
    A=full(8192)
    B=full(4096)
    for k in ('predicted','crps'):
        assert max(abs(a[k]-b[k]) for a,b in zip(A,B))<1e-4
    stats=[]
    with (run/'RUN4_Nugget_split/holdout_summary.csv').open() as h:
        ref={(int(r['guard_m']),int(r['short_m'])):r for r in csv.DictReader(h) if r['geology_pct']=='100'}
    for guard in (0,500):
        for family in ('lognormal','empirical'):
            for ell in (0,25,100):
                group=[r for r in A if (r['guard_m'],r['family'],r['short_m'])==(guard,family,ell)]
                assert len(group)==len(wells) and {r['excel_row'] for r in group}==set(wells)
                errors=np.array([r['predicted']-r['observed'] for r in group])
                s=dict(guard_m=guard,family=family,short_m=ell,rmse=np.sqrt(np.mean(errors**2)),
                       mae=np.mean(abs(errors)),crps=np.mean([r['crps'] for r in group]),
                       covered90=sum(int(r['lo']<=r['observed']<=r['hi']) for r in group),n=len(group))
                if family=='lognormal' and ell:
                    for k in ('rmse','crps'):
                        assert abs(float(ref[guard,ell][k])-s[k])<1e-5
                stats.append(s)
                print(guard,family,ell,*(round(float(s[k]),5) for k in ('rmse','crps','covered90')))
    out.mkdir(parents=True, exist_ok=True)
    table('holdout.csv',A)
    table('holdout_summary.csv',stats)

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
