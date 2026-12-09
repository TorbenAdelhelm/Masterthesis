"""Native localized log-permeability perturbations with shared Gaussian draws.

Y_B = b + W_B (Y_D - m_D). Background b is fixed during each experiment;
W_B tapers to zero inside patch edges. This is a controlled diagnostic law,
not a decomposition of the original correlated input uncertainty.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import numpy as np

from .goal_oriented_conditioning import condition_base,verify_model_context
from ..sampling.controlled_fields import KnownMeanConditioner,physical_permeability
from ..sampling.gstools_reference import GSToolsReferenceSpec,GSToolsReferenceFFTSampler
from ..visualization.spatial_region import GridGeometry,_samples
from ..visualization.spatial_explorer import selection_geometry,settings
from ..visualization.field_quantiles import raster
from ..visualization.study_dashboard import digest,inside


QOIS=['mean_warming_C','maximum_warming_C','minimum_warming_C','warming_area_m2','warming_fraction','integrated_excess_C_m2','spatial_variance_C2','spatial_sd_C']


def seed_for(seed,*keys):return int.from_bytes(sha256(json.dumps([seed,*keys],sort_keys=True).encode()).digest()[:8],'little')
def object_hash(value):return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def atomic_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)


def scan_options(value,grid,output_selection,law):
    mode=value.get('scope','output');div=value.get('grid',4);n=value.get('draws',16);backgrounds=value.get('backgrounds',1)
    if mode not in {'output','expanded','full','custom','refine'} or isinstance(div,bool) or div not in {2,4,8}:raise ValueError('Choose a 4×4 or 8×8 search, or a 2×2 refinement')
    if isinstance(n,bool) or not isinstance(n,int) or not 8<=n<=256 or isinstance(backgrounds,bool) or backgrounds not in {1,2,3}:raise ValueError('Use 8–256 common residual draws and 1–3 backgrounds')
    taper=float(value.get('taper_fraction',.15));factor=float(value.get('expansion',1.));seed=value.get('seed',271828)
    if not np.isfinite([taper,factor]).all() or not 0<=taper<=.4 or not 0<=factor<=8 or isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32:raise ValueError('Invalid taper, expansion or seed')
    h,w=grid.input_shape
    if mode=='full':bbox=[0,h,0,w]
    elif mode in {'custom','refine'}:
        raw=np.asarray(value.get('bbox'))
        if raw.shape!=(4,) or raw.dtype.kind not in 'iu':raise ValueError('Input search bounds must be integer [row start,row end,column start,column end]')
        bbox=list(map(int,raw))
    else:
        _,(r0,r1,c0,c1),_=selection_geometry(output_selection,grid,'output');dr,dc=grid.offset;bbox=[r0+dr,r1+dr,c0+dc,c1+dc]
        if mode=='expanded':
            c=law['covariance'];a=np.deg2rad(c.get('angle_deg',0.));er=c['ell_row_m'];ec=c['ell_col_m']
            pr=int(np.ceil(factor*np.hypot(er*np.cos(a),ec*np.sin(a))/grid.cell_size_m));pc=int(np.ceil(factor*np.hypot(ec*np.cos(a),er*np.sin(a))/grid.cell_size_m))
            bbox=[max(0,bbox[0]-pr),min(h,bbox[1]+pr),max(0,bbox[2]-pc),min(w,bbox[3]+pc)]
    r0,r1,c0,c1=bbox
    if not 0<=r0<r1<=h or not 0<=c0<c1<=w or min(r1-r0,c1-c0)<4*div:raise ValueError('Each native patch needs at least four cells along both axes; enlarge the search or reduce the grid')
    re=np.linspace(r0,r1,div+1).astype(int);ce=np.linspace(c0,c1,div+1).astype(int);patches=[]
    for i in range(div):
        for j in range(div):
            b=[int(re[i]),int(re[i+1]),int(ce[j]),int(ce[j+1])]
            patches.append(dict(id=f'p{i:02d}-{j:02d}',grid_row=i,grid_column=j,bbox=b,area_m2=float((b[1]-b[0])*(b[3]-b[2])*grid.cell_size_m**2)))
    return dict(scope=mode,grid=int(div),draws=n,backgrounds=backgrounds,taper_fraction=taper,expansion=factor,seed=seed,bbox=bbox,patches=patches,
        model_evaluations=backgrounds*(1+n*len(patches)),residual_fields_generated=n,additional_background_fields=backgrounds-1,
        expansion_definition='Expansion uses rotated characteristic covariance lengths, not a physical thermal influence cutoff.')


def make_plan(base,study,case,law,manifest_hash,summary_hash,value):
    grid=GridGeometry(tuple(study['input_shape']),tuple(study['spatial']['native_temperature_shape']),float(study['cell_size_m']))
    scan=scan_options(value,grid,base['selection'],law)
    return dict(schema='localized-field-scan-v1',status='planned',study_id=study['study_id'],reference_id=study['reference'],source_manifest_sha256=manifest_hash,input_summary_sha256=summary_hash,
        case={k:case[k] for k in ['id','profile','trial','design','observations','directory']},input_shape=list(grid.input_shape),output_shape=list(grid.output_shape),cell_size_m=grid.cell_size_m,
        selection=base['selection'],settings=base['settings'],fixed_reference_C=base['reference']['mean_C'],scan=scan,display_size=96,
        law='Latent Y_B=b+W_B*delta, delta~N(0,C_D), K=10**Y_B. The first fixed background is m_D; additional fixed backgrounds are independent posterior draws. This replaces covariance by W_B*C_D*W_B for each background. Known readings are preserved.',
        interpretation='Localized model-response experiment. Outside values are fixed, so this is not the original full-field posterior, a causal physical attribution or an additive Sobol variance decomposition. RMS scores include mean shifts and stochastic spread. Ranks depend on patch size, taper and fixed backgrounds. All predictors receive full native inputs.')


def taper_window(shape,fraction):
    if min(shape)<4:raise ValueError('Patch dimensions must be at least four cells')
    if fraction==0:return np.ones(shape)
    axes=[]
    for n in shape:
        x=np.linspace(0,1,n);axes.append(np.sin(np.pi/2*np.clip(np.minimum(x,1-x)/fraction,0,1))**2)
    return axes[0][:,None]*axes[1][None,:]


def validate_plan(plan,study_dir):
    if plan.get('schema')!='localized-field-scan-v1' or plan.get('status')!='planned':raise ValueError('A localized scan plan exported by the dashboard is required')
    source=Path(study_dir).resolve();manifest=json.loads((source/'manifest.json').read_text(encoding='utf8'));cfg=manifest['configuration']
    if digest(source/'manifest.json')!=plan.get('source_manifest_sha256') or cfg['reference_id']!=plan['reference_id']:raise ValueError('Scan plan and source study/reference differ')
    if cfg['shape']!=plan['input_shape'] or cfg['cell_size_m']!=plan['cell_size_m']:raise ValueError('Scan geometry differs from source')
    if cfg.get('compact_storage',{}).get('temperature_shape',plan['output_shape'])!=plan['output_shape']:raise ValueError('Output crop differs from source')
    path=inside(source,plan['case']['directory'])/'input_summary.json'
    if digest(path)!=plan.get('input_summary_sha256'):raise ValueError('Conditional input law differs from the exported plan')
    law=json.loads(path.read_text(encoding='utf8'))
    if len(law['indices'])!=plan['case']['observations']:raise ValueError('Observation count differs')
    grid=GridGeometry(tuple(plan['input_shape']),tuple(plan['output_shape']),plan['cell_size_m']);settings(plan['settings'],plan['fixed_reference_C'])
    if not np.isfinite(plan['fixed_reference_C']):raise ValueError('Finite analysis reference required')
    canonical=scan_options(plan['scan'],grid,plan['selection'],law)
    if canonical!=plan['scan']:raise ValueError('Scan patch inventory or evaluation budget changed; export a fresh plan')
    if not isinstance(plan.get('display_size'),int) or not 16<=plan['display_size']<=192:raise ValueError('Map size must be 16–192')
    return manifest,law


class Reducer:
    def __init__(self,plan):
        self.plan=plan;self.grid=GridGeometry(tuple(plan['input_shape']),tuple(plan['output_shape']),plan['cell_size_m'])
        _,self.bbox,self.mask=selection_geometry(plan['selection'],self.grid,'output');self.level=plan['settings']['level_C']
        self.coordinates={k:[np.linspace(0,n-1,min(n,plan['display_size'])).astype(int) for n in shape] for k,shape in [('input',self.grid.input_shape),('output',self.grid.output_shape)]}
    def evaluate(self,temperature):
        t=np.asarray(temperature)
        if t.shape!=self.grid.output_shape or not np.isfinite(t).all():raise ValueError('Finite matching native model output required')
        r0,r1,c0,c1=self.bbox;region=t[r0:r1,c0:c1];mode=self.plan['settings']['reference_mode'];ref=self.plan['fixed_reference_C']
        if mode=='draw_mean':ref=float(region[self.mask].mean(dtype=float))
        delta=region-np.asarray(ref,dtype=t.dtype) if mode in {'background','custom'} else region.astype(float)-ref
        values={k:float(v[0]) for k,v in _samples(delta[None],self.mask,self.grid.cell_size_m**2,self.level).items()}
        values['spatial_variance_C2']=float(delta[self.mask].var(dtype=float));values['spatial_sd_C']=np.sqrt(values['spatial_variance_C2'])
        rr,cc=self.coordinates['output'];raw=np.asarray(t[np.ix_(rr,cc)],float)
        sampled=np.asarray(t[np.ix_(rr,cc)])
        excess=sampled-np.asarray(ref,dtype=t.dtype) if mode in {'background','custom'} else sampled.astype(float)-ref
        cutoff=float(np.asarray(self.level,dtype=t.dtype)) if mode in {'background','custom'} else self.level
        return np.asarray([values[k] for k in QOIS]),raw,excess>cutoff,region[self.mask].astype(float)


def _checkpoint(folder,arrays,meta):
    slot=meta['completed_draws']%2;name=f'checkpoint-{slot}.npz';tmp=folder/(name+'.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays,metadata=np.array(json.dumps(meta,sort_keys=True)))
    tmp.replace(folder/name);atomic_json(folder/'checkpoint.json',dict(file=name,sha256=digest(folder/name)))


def run_scan(plan,system,readings,sample_prior,predict,folder,*,resume=False,context_hash='analytic',progress=None,stage=None):
    """One residual per draw is reused across all patches and backgrounds.

    Atomic draw-level checkpoints never advance after a partially evaluated
    draw. At most one native stochastic input is processed at a time.
    """
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);s=plan['scan'];patches=s['patches'];B=s['backgrounds'];P=len(patches);N=s['draws'];reducer=Reducer(plan)
    signature=object_hash([plan,context_hash]);known=tuple(system.indices.T);readings=np.asarray(readings,float)
    if stage:stage('Computing the native conditional log-permeability mean')
    mean=condition_base(system,readings,np.zeros(system.shape));mean[known]=readings
    backgrounds=[];reference_fields=[];reference_q=[];reference_roi=[];reference_maps=[]
    ref_proof_path=folder/'reference_files.json';ref_proof=json.loads(ref_proof_path.read_text()) if resume and ref_proof_path.is_file() else dict(signature=signature,files={})
    if ref_proof['signature']!=signature:raise ValueError('Reference predictions belong to another scan/model context')
    for b in range(B):
        if stage:stage(f'Preparing fixed background {b+1}/{B}')
        bg=mean.copy() if b==0 else condition_base(system,readings,sample_prior(seed_for(s['seed'],'background',plan['case'],b)))
        bg[known]=readings;backgrounds.append(bg);reference_fields.append(physical_permeability(bg))
        path=folder/f'reference-{b}.npy'
        if resume and path.name in ref_proof['files']:
            if not path.is_file() or digest(path)!=ref_proof['files'][path.name]:raise ValueError('Reference prediction integrity check failed')
            t=np.load(path,allow_pickle=False)
        else:
            if stage:stage(f'Evaluating fixed reference prediction {b+1}/{B}')
            t=np.asarray(predict(reference_fields[-1]));np.save(path,t,allow_pickle=False)
            ref_proof['files'][path.name]=digest(path);atomic_json(ref_proof_path,ref_proof)
        q,display,_,roi=reducer.evaluate(t);reference_q.append(q);reference_roi.append(roi);reference_maps.append(display)
    out_shape=reference_maps[0].shape;input_shape=tuple(len(v) for v in reducer.coordinates['input'])
    arrays=dict(q_values=np.zeros((B,P,N,len(QOIS))),field_ms=np.zeros((B,P,N)),out_mean=np.zeros((B,P,*out_shape)),out_m2=np.zeros((B,P,*out_shape)),out_exceed=np.zeros((B,P,*out_shape),np.uint32),
        input_example=np.zeros((P,*input_shape)),output_example=np.zeros((P,*out_shape)))
    start=0
    if resume and (folder/'checkpoint.json').is_file():
        proof=json.loads((folder/'checkpoint.json').read_text(encoding='utf8'));path=inside(folder,proof['file'])
        if digest(path)!=proof['sha256']:raise ValueError('Scan checkpoint integrity check failed')
        with np.load(path,allow_pickle=False) as stored:
            meta=json.loads(str(stored['metadata']))
            if meta['signature']!=signature:raise ValueError('Checkpoint belongs to a different plan, engine or model context')
            start=meta['completed_draws']
            if not isinstance(start,int) or not 0<=start<=N:raise ValueError('Invalid checkpoint draw count')
            for k,a in arrays.items():
                if stored[k].shape!=a.shape:raise ValueError('Checkpoint shape differs')
                arrays[k]=np.array(stored[k],copy=True)
    elif resume and (folder/'checkpoint.json').exists():raise ValueError('Incomplete checkpoint')
    for n in range(start,N):
        if stage:stage(f'Generating common residual {n+1}/{N}; it will be reused across {P} patches and {B} backgrounds')
        y=condition_base(system,readings,sample_prior(seed_for(s['seed'],'residual',plan['case'],n)));residual=y-mean;residual[known]=0.;del y
        for b,bg in enumerate(backgrounds):
            field=reference_fields[b].copy()
            for j,patch in enumerate(patches):
                r0,r1,c0,c1=patch['bbox'];window=taper_window((r1-r0,c1-c0),s['taper_fraction'])
                field[r0:r1,c0:c1]=physical_permeability(bg[r0:r1,c0:c1]+window*residual[r0:r1,c0:c1])
                try:
                    t=predict(field);q,display,exceed,roi=reducer.evaluate(t)
                    arrays['q_values'][b,j,n]=q;arrays['field_ms'][b,j,n]=np.mean((roi-reference_roi[b])**2)
                    diff=display-arrays['out_mean'][b,j];arrays['out_mean'][b,j]+=diff/(n+1);arrays['out_m2'][b,j]+=diff*(display-arrays['out_mean'][b,j]);arrays['out_exceed'][b,j]+=exceed
                    if n==0 and b==0:
                        ri,ci=reducer.coordinates['input'];arrays['input_example'][j]=np.log10(field[np.ix_(ri,ci)].astype(float));arrays['output_example'][j]=display
                finally:field[r0:r1,c0:c1]=reference_fields[b][r0:r1,c0:c1]
                if progress:progress(B+(n*B*P+b*P+j+1),s['model_evaluations'])
        _checkpoint(folder,arrays,dict(signature=signature,completed_draws=n+1))
    refs=np.asarray(reference_q);per_draw=arrays['field_ms'].mean(axis=0);scores=np.sqrt(per_draw.mean(axis=1));rng=np.random.default_rng(s['seed']);boots=[];wins=np.zeros(P)
    for _ in range(200):
        ids=rng.integers(0,N,N);v=np.sqrt(per_draw[:,ids].mean(axis=1));boots.append(v);eligible=np.flatnonzero(v>1e-12);wins[eligible[np.argsort(-v[eligible],kind='stable')[:5]]]+=1
    ci=np.quantile(boots,[.025,.975],axis=0);rows=[];rank=np.argsort(-scores,kind='stable')
    for j,p in enumerate(patches):
        rows.append(dict(**p,rank=int(np.where(rank==j)[0][0])+1,resolved_effect=bool(scores[j]>1e-12),field_rms_C=float(scores[j]),field_rms_ci95=ci[:,j].tolist(),top5_frequency=float(wins[j]/200),
            field_rms_by_background_C=np.sqrt(arrays['field_ms'][:,j].mean(axis=1)).tolist(),
            qoi_samples={k:arrays['q_values'][:,j,:,i].tolist() for i,k in enumerate(QOIS)}))
    result=dict(schema='localized-field-scan-result-v1',status='complete',plan=plan,native_dtype=str(np.asarray(t).dtype),reference_qois={k:refs[:,i].tolist() for i,k in enumerate(QOIS)},patches=rows,n_draws=N,n_backgrounds=B,model_evaluations=s['model_evaluations'],
        definitions=dict(score='RMS absolute temperature change from each fixed-background prediction, across every native selected output cell, averaged over common residual draws and evaluated backgrounds. Units °C; includes mean changes and spread.',
            uncertainty='Pointwise output SD is sqrt(mean across fixed backgrounds of within-background sample variance). It is not the SD of predictions pooled across different backgrounds.',
            bootstrap='Pointwise 95% bootstrap intervals and top-five frequencies resample common residual indices jointly across all patches/backgrounds. Backgrounds are treated as fixed; intervals do not establish a globally optimal ranking.',
            law=plan['interpretation']))
    products=dict(input_example=arrays['input_example'],output_example=arrays['output_example'],output_mean_change=arrays['out_mean'].mean(axis=0)-np.mean(reference_maps,axis=0),
        output_sd=np.sqrt(np.maximum(arrays['out_m2'].mean(axis=0)/(N-1),0.)),output_probability=arrays['out_exceed'].mean(axis=0)/N,
        reference_temperature=reference_maps[0],reference_input=np.log10(reference_fields[0][np.ix_(*reducer.coordinates['input'])].astype(float)))
    return result,products,reducer.coordinates


def write_products(folder,result,products,coordinates):
    from matplotlib import colormaps
    folder=Path(folder);descriptors={};arrays={}
    specifications=dict(input_example=('viridis','log10(k/m²)'),output_example=('coolwarm','°C'),output_mean_change=('coolwarm','°C'),output_sd=('Blues','°C'),output_probability=('Purples','probability'))
    for key,(palette,unit) in specifications.items():
        values=products[key];lo=float(values.min());hi=float(values.max())
        if key=='input_example':lo=min(lo,float(products['reference_input'].min()));hi=max(hi,float(products['reference_input'].max()))
        if key=='output_example':lo=min(lo,float(products['reference_temperature'].min()));hi=max(hi,float(products['reference_temperature'].max()))
        if key=='output_mean_change':hi=max(abs(lo),abs(hi),1e-12);lo=-hi
        if key=='output_sd':lo=0.
        if key=='output_probability':lo,hi=0.,1.
        if hi<=lo:hi=lo+max(1e-12,abs(lo)*1e-8)
        spec=dict(limits=[lo,hi],unit=unit,palette=[list(colormaps[palette](v)) for v in np.linspace(0,1,17)])
        for j,patch in enumerate(result['patches']):
            name=f'{patch["id"]}-{key}.png';raster(folder/name,values[j],spec['limits'],palette);patch.setdefault('maps',{})[key]=dict(file=name,**spec)
        descriptors[key]=spec;arrays[key]=values.astype(np.float32)
    result['reference_maps']={}
    for key,spec_key in [('reference_input','input_example'),('reference_temperature','output_example')]:
        spec=descriptors[spec_key];name=key+'.png';raster(folder/name,products[key],spec['limits'],'viridis' if key=='reference_input' else 'coolwarm');result['reference_maps'][key]=dict(file=name,**spec);arrays[key]=products[key].astype(np.float32)
    for domain,coords in coordinates.items():arrays[domain+'_rows']=coords[0];arrays[domain+'_columns']=coords[1]
    scores=np.zeros((result['plan']['scan']['grid'],)*2)
    for patch in result['patches']:scores[patch['grid_row'],patch['grid_column']]=patch['field_rms_C']
    limits=[0.,max(float(scores.max()),1e-12)];raster(folder/'scan_score.png',scores,limits,'magma')
    result['score_map']=dict(file='scan_score.png',limits=limits,unit='°C RMS change',palette=[list(colormaps['magma'](v)) for v in np.linspace(0,1,17)])
    arrays['field_rms_C']=scores
    np.savez_compressed(folder/'scan_products.npz',**arrays)
    result['coordinates']={k:[v.tolist() for v in c] for k,c in coordinates.items()};result['scales']=descriptors
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-dir',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--model-config',type=Path);p.add_argument('--model-asset-root',type=Path);p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--workers',type=int,default=4);p.add_argument('--torch-threads',type=int,default=8)
    args=p.parse_args(argv);plan=json.loads(args.plan.read_text(encoding='utf8'));manifest,law=validate_plan(plan,args.study_dir);folder=args.output_dir.resolve();source=args.study_dir.resolve()
    if folder==source or folder.is_relative_to(source):raise ValueError('Scan outputs must be outside the frozen source study')
    if args.execute and args.model_config is None:raise ValueError('--execute requires the matching frozen model configuration')
    if folder.exists() and any(folder.iterdir()):
        if not (folder/'plan.json').is_file() or json.loads((folder/'plan.json').read_text(encoding='utf8'))!=plan:raise ValueError('Output folder is not owned by this scan plan')
        if (folder/'scan_result.json').exists():raise ValueError('This scan already completed; choose another output folder')
        if {v.name for v in folder.iterdir()}!={'plan.json'} and not args.resume:raise ValueError('Use --resume for the existing partial scan')
    folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'plan.json',plan)
    print(f"Plan valid: {plan['scan']['grid']}×{plan['scan']['grid']} patches, {plan['scan']['draws']} common draws, {plan['scan']['backgrounds']} backgrounds; {plan['scan']['model_evaluations']} model evaluations.",flush=True)
    if not args.execute:print('Preparation only; add --execute and matching model assets to run.',flush=True);return
    from ..surrogates.frozen_temperature import load_frozen_temperature_model
    from threadpoolctl import threadpool_limits
    model=load_frozen_temperature_model(args.model_config,asset_root=args.model_asset_root,torch_threads=args.torch_threads,reference_id=plan['reference_id']);verified=verify_model_context(manifest['model'],model.metadata)
    if tuple(model.input_shape)!=tuple(plan['input_shape']) or model.cell_size_m!=plan['cell_size_m']:raise ValueError('Model input geometry differs')
    from importlib.metadata import version
    context=object_hash([model.metadata,digest(Path(__file__)),digest(Path(condition_base.__code__.co_filename)),digest(Path(sys.modules[KnownMeanConditioner.__module__].__file__)),digest(Path(sys.modules[GSToolsReferenceFFTSampler.__module__].__file__)),sys.version,{k:version(k) for k in ['numpy','scipy','gstools','torch']}])
    marker=folder/'run_manifest.json'
    if args.resume and marker.is_file() and json.loads(marker.read_text())['context_hash']!=context:raise ValueError('Model/runtime/engine changed since checkpoint')
    atomic_json(marker,dict(schema='localized-scan-run-v1',context_hash=context,plan_sha256=object_hash(plan),model_source_verification=verified))
    spec=GSToolsReferenceSpec(**law['covariance']);system=KnownMeanConditioner(plan['input_shape'],spec,np.asarray(law['indices'],int).reshape(-1,2),mean_log10=law['known_mean_log10'],cell_size_m=plan['cell_size_m'])
    sampler=GSToolsReferenceFFTSampler(replace(spec,sigma_R=1.),system.shape,cell_size_m=system.cell_size_m,workers=args.workers,embedding_shape=manifest['configuration'].get('paired_embedding_shape'))
    started=time.perf_counter()
    with threadpool_limits(limits=args.torch_threads):result,products,coords=run_scan(plan,system,np.asarray(law['observed_log10_k']),sampler.sample_residual,model.predict_temperature,folder,resume=args.resume,context_hash=context,progress=lambda done,total:print(f'Model evaluation {done}/{total}',flush=True),stage=lambda message:print(message,flush=True))
    result=write_products(folder,result,products,coords);result.update(model_source_verification=verified,model_metadata=model.metadata,sampler_metadata=sampler.metadata,elapsed_seconds=time.perf_counter()-started,engine_sha256=digest(Path(__file__)))
    atomic_json(folder/'scan_result.json',result);atomic_json(folder/'result_files.json',{v.name:digest(v) for v in folder.iterdir() if v.is_file() and v.name!='result_files.json' and not v.name.endswith('.partial')})
    print(f'Completed scan: {folder/"scan_result.json"}',flush=True)


if __name__=='__main__':main()
