"""Audit the source and matched results before calculating variation on common cells."""
import csv
import json
import sys
import argparse
from pathlib import Path
import numpy as np
run = Path(__file__).resolve().parents[2] / 'run_output'
sys.path.insert(0, str(run.parent / 'src'))
from subsurface_uq.io import sha256_file

out = run / 'RUN4_Well_copula'
data=out/'data'
base=run/'RUN4_Nugget_split'
models=('5082','5080')


def analyze(family, ell, m, archive, ref, known):
    parent=family=='lognormal'
    path=base/'data' if parent else data
    rec=dict(family=family,short_m=ell,draws=4)
    draws=[]
    outside={mid:[] for mid in models}
    errors=[]
    for i,seed in enumerate(m['seeds']):
        tag=f'g100_l{ell:03d}_d{i}'
        file=path/f'k_{tag}.npy'
        meta=json.loads((path/f'{tag}.json').read_text())
        ksha=sha256_file(file)
        assert ksha==meta['sha256' if parent else 'input'] and meta['seed']==seed
        if not parent:
            assert meta['parent_sha256']==sha256_file(base/'data'/file.name)
        k=np.load(file,mmap_mode='r')
        assert k.shape==(2560,2560) and np.isfinite(k).all() and k.min()>0
        err=abs(np.log10(k[tuple(np.array(m['cells_rc']).T)].astype(float))-np.array(m['logs'])).max()
        errors.append(err)
        assert err<1e-7
        maps=[np.log10(k[766:1794,766:1794].astype(float))]
        for mid in models:
            lo,hi=ref[mid]['stage1_bounds']
            outside[mid].append(100*np.mean((k<lo)|(k>hi)))
            tf=path/f'T_{mid}_{tag}.npy'
            metaT=archive[mid][tag] if parent else json.loads(tf.with_suffix('.json').read_text())
            assert metaT['model']==mid and metaT['input']==ksha and sha256_file(tf)==metaT['output' if parent else 'sha256']
            if not parent:
                assert metaT['files_sha256']==ref[mid]['runtime']['files_sha256']
                assert metaT['origin']==ref[mid]['predictions'][f'T_{mid}_nugget_clean_C.npy']['origin_rc']
            maps.append(np.load(tf).astype(float))
        assert all(a.shape==(1028,1028) and np.isfinite(a).all() for a in maps)
        draws.append(maps)
    rec['max_well_error_log10']=max(errors)
    z,a,b=np.stack(draws,axis=1)
    for name,t in zip(('log10','5082_C2','5080_C2','gap_C2'),(z,a,b,a-b)):
        v=t.var(axis=0,ddof=1)
        np.testing.assert_allclose(v,sum((t[i]-t[j])**2 for i in range(4) for j in range(i))/12,rtol=1e-9,atol=1e-14)
        rec['var_'+name]=v.mean()
        np.save(data/f'var_{family}_{ell}_{name}.npy',v)
        if parent:
            np.testing.assert_allclose(v.mean(),float(known[ell]['var_'+name]),rtol=1.e-6)
    for mid,t in zip(models,(a,b)):
        rec['outside_pct_'+mid]=np.mean(outside[mid])
        rec['peak_draw0_'+mid]=t[0].max()
        rec['peak_'+mid]=t.max()
        rec['pct_over13_'+mid]=100*np.mean(t>13)
    rec['mean_rms_gap_C']=np.sqrt(((a-b)**2).mean(axis=(1,2))).mean()
    return rec



def main():
    m=json.loads((run/'run_recovery/RUN_4/inputs/manifest.json').read_text())
    archive={mid:json.loads((base/f'checks_{mid}.json').read_text()) for mid in models}
    ref=json.loads((run/'RUN4_Noise/data/manifest.json').read_text())['models']
    with (base/'summary.csv').open() as h:
        known={int(r['short_m']):r for r in csv.DictReader(h) if r['geology_pct']=='100'}

    data.mkdir(parents=True, exist_ok=True)
    rows=[]
    for ell in (25,100):
        for family in ('lognormal','empirical'):
            rec=analyze(family, ell, m, archive, ref, known)
            print(family,ell,{key:round(float(v),5) for key,v in rec.items() if key!='family'},flush=True)
            rows.append(rec)
    with (out/'temperature_summary.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
