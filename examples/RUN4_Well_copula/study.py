"""Matched exact Gaussian-copula study on the RUN_4 well data."""
import argparse
from pathlib import Path
import contextlib
import gc
import json
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

run = Path(__file__).resolve().parents[2] / 'run_output'
out = run / 'RUN4_Well_copula'
root = run.parent
sys.path.insert(0, str(root / "src"))
from subsurface_uq.sampling.well_copula import well_marginal, condition_grid
from subsurface_uq.experiments.legacy.compare_checkpoints import CONFIGS, RELEASES, crop_origin
from subsurface_uq.io import sha256_file
from subsurface_uq.surrogates.frozen_temperature import load_frozen_temperature_model

data = out / 'data'
old = run / 'RUN4_Nugget_split/data'
source = run / 'run_recovery/RUN_4/inputs/manifest.json'
cases = [(ell,i,f'g100_l{ell:03d}_d{i}') for i in range(4) for ell in (25,100)]

def generate(meta, prior):
    data.mkdir(exist_ok=True)
    y = np.array(meta['logs'])
    cells = np.array(meta['cells_rc'])
    assert len(y)==55
    law = meta['arms']['residual']['law']
    mu, sigma = law['mean'],law['total_sd']
    np.testing.assert_allclose([mu,sigma],[y.mean(),y.std()])
    long_m = law['correlation']['ell_row_m']
    share = law['residual_fraction']
    marginal = well_marginal(y)
    z = marginal.to_score(y)
    np.testing.assert_allclose(marginal.from_score(z),y,atol=1e-12,rtol=0.)
    print('Empirical tail limits',10**marginal.lower_log10,10**marginal.upper_log10,flush=True)
    for ell,i,tag in cases:
        rec = json.loads((old/f'{tag}.json').read_text())
        f = old/f'k_{tag}.npy'
        assert rec['sha256']==sha256_file(f) and rec['source_hash']==sha256_file(source)
        assert rec['seed']==meta['seeds'][i] and rec['geology_pct']==100 and rec['observation_pct']==0
        assert rec['long_m']==long_m and rec['short_m']==ell
        a = np.log10(np.load(f).astype(float))
        assert a.shape==(2560,2560)
        np.testing.assert_allclose(a[tuple(cells.T)],y,atol=1e-7,rtol=0.)
        with threadpool_limits(limits=2,user_api='blas'):
            scores = condition_grid((a-mu)/sigma,cells,z,5.,long_m,ell,share)
        k = marginal.score_to_permeability(scores).astype('float32')
        assert np.isfinite(k).all() and k.min()>0
        err = abs(np.log10(k[tuple(cells.T)].astype(float))-y).max()
        assert err<1e-7
        dest = data/f'k_{tag}.npy'
        np.save(dest,k)
        new = dict(parent_sha256=rec['sha256'],input=sha256_file(dest),seed=rec['seed'],short_m=ell,
                   long_m=long_m,short_score_share=share,well_max_error_log10=float(err),
                   min_m2=float(k.min()),max_m2=float(k.max()),draw=i)
        for mid in ('5080','5082'):
            lo,hi = prior[mid]['stage1_bounds']
            new['outside_pct_'+mid]=100*np.mean((k<lo)|(k>hi))
        (data/f'{tag}.json').write_text(json.dumps(new,indent=2))
        print(tag,err,k.min(),k.max(),flush=True)
        del a,scores,k

def infer(prior):
    for key,config in CONFIGS.items():
        mid=RELEASES[key]
        print('Loading',mid,flush=True)
        m=load_frozen_temperature_model(root/'configs'/config,asset_root=root,reference_id='RUN_4',
            prepared_pki_dir=root/'data/reference_cases/RUN_4/prepared_pki',torch_threads=4)
        assert m.metadata['files_sha256']==prior[mid]['runtime']['files_sha256']
        assert m.metadata['release25']['random_k']==(mid=='5080')
        expected=prior[mid]['predictions'][f'T_{mid}_nugget_clean_C.npy']['origin_rc']
        for ell,i,tag in cases:
            f=data/f'k_{tag}.npy'
            ksha=sha256_file(f)
            assert ksha==json.loads((data/f'{tag}.json').read_text())['input']
            dest=data/f'T_{mid}_{tag}.npy'
            info=dest.with_suffix('.json')
            if info.is_file() and dest.is_file():
                rec=json.loads(info.read_text())
                if (rec['input']==ksha and rec['sha256']==sha256_file(dest) and rec['origin']==expected
                        and rec['files_sha256']==m.metadata['files_sha256'] and rec['model']==mid):
                    continue
            t=time.perf_counter()
            with (out/'inference.log').open('a') as h, contextlib.redirect_stdout(h), contextlib.redirect_stderr(h):
                temp=m.predict_temperature(np.load(f))
            vs=m.surrogate.adapter.last_velocity_shape
            org=np.array(crop_origin(m.input_shape,vs))+np.array(crop_origin(vs,temp.shape))
            assert org.tolist()==expected
            y,x=766-org
            a=temp[y:y+1028,x:x+1028].copy()
            assert a.shape==(1028,1028) and np.isfinite(a).all()
            np.save(dest,a)
            rec=dict(model=mid,input=ksha,sha256=sha256_file(dest),origin=org.tolist(),files_sha256=m.metadata['files_sha256'],
                     min_C=float(a.min()),max_C=float(a.max()),runtime_s=time.perf_counter()-t)
            info.write_text(json.dumps(rec,indent=2))
            print(mid,tag,'peak',round(float(a.max()),3),'seconds',round(rec['runtime_s'],1),flush=True)
            del temp,a
        del m
        gc.collect()


def main():
    meta = json.loads(source.read_text())
    prior = json.loads((run/'RUN4_Noise/data/manifest.json').read_text())['models']
    out.mkdir(parents=True, exist_ok=True)
    generate(meta, prior)
    infer(prior)

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
