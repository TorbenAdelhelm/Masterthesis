"""Independent nested-Monte-Carlo checks of output-targeted input patches.

Prepare with --plan and --study-dir; add --execute plus the frozen model assets
to run. No full ensembles are saved, and original study files are read-only.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import cho_solve

from ..sampling.controlled_fields import KnownMeanConditioner,physical_permeability
from ..sampling.gstools_reference import GSToolsReferenceSpec,GSToolsReferenceFFTSampler
from ..visualization.spatial_explorer import selection_geometry,settings
from ..visualization.spatial_region import GridGeometry,_samples
from ..visualization.study_dashboard import digest,inside


def budget(value):
    result={k:int(value.get(k,d)) for k,d in dict(baseline_samples=64,outer_samples=8,inner_samples=16,seed=81729).items()}
    result['noise_sd_log10']=float(value.get('noise_sd_log10',0.))
    if not 8<=result['baseline_samples']<=4096 or not 4<=result['outer_samples']<=256 or not 4<=result['inner_samples']<=1024:
        raise ValueError('Pilot budgets: baseline 8–4096, future readings 4–256, conditional draws 4–1024')
    if not 0<=result['seed']<2**32 or not np.isfinite(result['noise_sd_log10']) or result['noise_sd_log10']<0:
        raise ValueError('Finite nonnegative observation noise and valid seed required')
    return result


def retained_levels(plan):
    levels=plan.get('retained_sd_fractions')
    if levels is None:return [None]
    values=np.asarray(levels,float)
    if values.ndim!=1 or not 1<=len(values)<=5 or not np.isfinite(values).all() or (values<=0).any() or (values>=1).any() or len(set(values))!=len(values):
        raise ValueError('Choose 1–5 distinct retained aggregate-SD fractions strictly between zero and one')
    return values.tolist()


def observation_level(observation,fraction,legacy_noise=0.):
    latent=observation['latent_variance']
    noise=float(legacy_noise) if fraction is None else float(np.sqrt(latent*fraction**2/(1-fraction**2)))
    return {**observation,'noise_sd':noise,'variance':float(latent+noise**2)}


def condition_base(system,readings,prior_unit,chunk_size=8192):
    """Matheron update with a single small Cholesky solve per whole draw."""
    prior=np.asarray(prior_unit,float)
    if prior.shape!=system.shape or not np.isfinite(prior).all():raise ValueError('Finite native Gaussian prior required')
    d=system._readings(readings,len(system.indices));y=system.mean_log10+system.spec.sigma_R*prior
    if len(d):
        at=prior[tuple(system.indices.T)];alpha=cho_solve((system.cholesky,True),d-system.mean_log10-system.spec.sigma_R*at)
        for start in range(0,y.size,chunk_size):
            stop=min(start+chunk_size,y.size);q=np.column_stack(np.unravel_index(np.arange(start,stop),system.shape))
            y.ravel()[start:stop]+=system.cross_correlation(q)@alpha
    return y


def linear_observation(system,readings,cells,noise_sd=0.,chunk_size=4096,*,with_covariance=True):
    """Exact posterior moments and Cov(Y(x), mean(Y(cells)) + noise | D).

    A patch is a single aggregate log-permeability reading. It is neither all
    values inside the patch nor a single borehole at its centre.
    """
    raw=np.asarray(cells)
    if raw.dtype.kind not in 'iu' or not np.isfinite(noise_sd) or noise_sd<0:raise ValueError('Integer sites and finite nonnegative observation noise required')
    cells=np.asarray(cells,int)
    if cells.ndim!=2 or cells.shape[1]!=2 or not len(cells) or len(np.unique(cells,axis=0))!=len(cells):
        raise ValueError('Distinct native observation sites required')
    if (cells<0).any() or (cells>=system.shape).any():raise ValueError('Observation outside native input grid')
    d=system._readings(readings,len(system.indices));spec=system.spec;scale=system.cell_size_m
    cross=system.cross_correlation(cells);u=cross.mean(axis=0)
    coefficient=cho_solve((system.cholesky,True),u) if len(u) else u
    mean=system.mean_log10+float(coefficient@(d-system.mean_log10))
    offsets=(cells[:,None]-cells[None,:])*scale
    prior_var=float(spec.correlation(offsets[...,0],offsets[...,1]).mean())
    latent_var=spec.sigma_R**2*(prior_var-float(u@coefficient));variance=latent_var+noise_sd**2
    if latent_var < -1e-10*spec.sigma_R**2 or variance<=1e-14*spec.sigma_R**2:
        raise ValueError('Candidate aggregate already known or has unresolved numerical variance')
    if not with_covariance:return dict(mean=mean,variance=float(variance),latent_variance=float(max(latent_var,0.)),cells=cells,noise_sd=float(noise_sd))
    c=np.empty(system.shape)
    for start in range(0,c.size,chunk_size):
        stop=min(start+chunk_size,c.size);q=np.column_stack(np.unravel_index(np.arange(start,stop),system.shape))
        off=(q[:,None]-cells[None,:])*scale
        c.ravel()[start:stop]=spec.sigma_R**2*(spec.correlation(off[...,0],off[...,1]).mean(axis=1)-system.cross_correlation(q)@coefficient)
    return dict(mean=mean,variance=float(variance),latent_variance=float(max(latent_var,0.)),covariance=c,cells=cells,noise_sd=float(noise_sd))


def update_linear_observation(log_field,observation,value,noise):
    cells=observation['cells'];simulated=float(log_field[tuple(cells.T)].mean())+noise
    return log_field+observation['covariance']/observation['variance']*(value-simulated)


def _target_reducer(plan):
    grid=GridGeometry(tuple(plan['input_shape']),tuple(plan['output_shape']),float(plan['cell_size_m']))
    _,bbox,mask=selection_geometry(plan['selection'],grid,'output');r0,r1,c0,c1=bbox;opt=settings(plan['settings'],plan['fixed_reference_C'])
    target=plan['target'];probes=np.asarray(target.get('probe_cells',[]),int)
    if target['kind']=='field_spread' and (probes.ndim!=2 or probes.shape[1]!=2 or not len(probes)):
        raise ValueError('Output-probe target requires explicit native sites')
    if len(probes):
        if (probes<0).any() or (probes>=grid.output_shape).any() or (probes[:,0]<r0).any() or (probes[:,0]>=r1).any() or (probes[:,1]<c0).any() or (probes[:,1]>=c1).any():raise ValueError('Target probes must lie in the output region')
        if not mask[probes[:,0]-r0,probes[:,1]-c0].all():raise ValueError('Target probes must lie in the output region')
    allowed={'mean_warming_C','maximum_warming_C','minimum_warming_C','warming_area_m2','warming_fraction','spatial_variance_C2','spatial_sd_C'}
    if target['kind'] not in {'qoi','field_spread'} or (target['kind']=='qoi' and target.get('qoi') not in allowed):raise ValueError('Unsupported output target')
    def reduce(field):
        field=np.asarray(field)
        if field.shape!=grid.output_shape or not np.isfinite(field).all():raise ValueError('Model output differs from the planned finite native grid')
        block=field[r0:r1,c0:c1];ref=float(block[mask].mean(dtype=float)) if opt['reference_mode']=='draw_mean' else plan['fixed_reference_C']
        delta=block-np.asarray(ref,dtype=field.dtype) if opt['reference_mode'] in {'background','custom'} else block.astype(float)-ref
        if target['kind']=='field_spread':return np.asarray(delta[probes[:,0]-r0,probes[:,1]-c0],float)
        q=target['qoi']
        if q in {'spatial_variance_C2','spatial_sd_C'}:
            v=float(delta[mask].var(dtype=float));return np.array([v if q=='spatial_variance_C2' else np.sqrt(v)])
        return np.asarray(_samples(delta[None],mask,grid.cell_size_m**2,opt['level_C'])[q],float)
    return reduce


def validate_plan(plan,study_dir):
    if plan.get('schema')!='goal-oriented-conditioning-v1' or plan.get('status')!='planned':raise ValueError('A dashboard conditional pilot plan is required')
    source=Path(study_dir).resolve();manifest=json.loads((source/'manifest.json').read_text(encoding='utf8'))
    if digest(source/'manifest.json')!=plan.get('source_manifest_sha256'):raise ValueError('Plan and source manifest do not match')
    cfg=manifest.get('configuration',{})
    if cfg.get('reference_id')!=plan['reference_id'] or cfg.get('shape')!=plan['input_shape'] or cfg.get('cell_size_m')!=plan['cell_size_m']:
        raise ValueError('Plan reference or input geometry differs from source')
    case=plan['case'];directory=inside(source,case['directory']);summary_path=directory/'input_summary.json'
    if digest(summary_path)!=plan.get('input_summary_sha256'):raise ValueError('Plan and conditional input law do not match')
    law=json.loads(summary_path.read_text(encoding='utf8'))
    if law.get('n_measurements',len(law['indices']))!=case['observations'] or len(law['indices'])!=case['observations']:
        raise ValueError('Observation count differs from selected case')
    if len(plan.get('candidates',[])) not in {1,2,3} or len({p['id'] for p in plan['candidates']})!=len(plan['candidates']):raise ValueError('Choose 1–3 distinct candidate aggregates')
    shape=tuple(plan['input_shape']);preview_size=int(cfg.get('compact_storage',{}).get('preview_size',96))
    preview_rows=np.linspace(0,shape[0]-1,preview_size).astype(int);preview_cols=np.linspace(0,shape[1]-1,preview_size).astype(int)
    for p in plan['candidates']:
        cells=np.asarray(p['cells'])
        if (p.get('feature')!='mean_log10_at_preview_cells' or cells.ndim!=2 or cells.shape[1]!=2 or not 1<=len(cells)<=1024
            or cells.dtype.kind not in 'iu' or len(np.unique(cells,axis=0))!=len(cells)
            or not np.isin(cells[:,0],preview_rows).all() or not np.isin(cells[:,1],preview_cols).all()):raise ValueError('Candidate does not describe saved numerical preview sites')
    _target_reducer(plan);b=budget(plan.get('budget',{}));retained_levels(plan)
    if 'spatial_preview_size' in plan and (isinstance(plan['spatial_preview_size'],bool) or not isinstance(plan['spatial_preview_size'],int) or not 16<=plan['spatial_preview_size']<=192):raise ValueError('Pilot spatial map size must be an integer from 16 to 192')
    system=KnownMeanConditioner(shape,GSToolsReferenceSpec(**law['covariance']),np.asarray(law['indices'],int).reshape(-1,2),mean_log10=law['known_mean_log10'],cell_size_m=plan['cell_size_m'])
    for candidate in plan['candidates']:linear_observation(system,np.asarray(law['observed_log10_k']),candidate['cells'],with_covariance=False)
    return manifest,law,b


def nested_experiment(plan,system,readings,sample_prior,predict,*,progress=None,spatial=None):
    """Nested MC with optional aggregate-SD levels and bounded spatial moments."""
    b=budget(plan['budget']);levels=retained_levels(plan);reduce=_target_reducer(plan)
    rng=np.random.default_rng(b['seed']);total=b['baseline_samples']+len(plan['candidates'])*len(levels)*b['outer_samples']*b['inner_samples'];done=0
    if spatial is not None:spatial.set_input_law(system,readings)
    for candidate in plan['candidates']:linear_observation(system,readings,candidate['cells'],with_covariance=False)
    def draw(observation=None,value=None):
        nonlocal done
        seed=int(rng.integers(0,2**63));y=condition_base(system,readings,sample_prior(seed))
        if observation is not None:y=update_linear_observation(y,observation,value,float(rng.normal(0,observation['noise_sd'])))
        field=predict(physical_permeability(y));result=reduce(field)
        if spatial is not None:spatial.add(y,np.asarray(field))
        done+=1
        if progress:progress(done,total)
        return result
    baseline=np.asarray([draw() for _ in range(b['baseline_samples'])]);v0=float(baseline.var(axis=0,ddof=1).mean())
    if spatial is not None:spatial.finish_baseline()
    if v0<=1e-24:raise ValueError('Validation baseline target variance is unresolved; choose a nonconstant target')
    results=[];boot_rng=np.random.default_rng(b['seed']+1)
    for candidate in plan['candidates']:
        latent=linear_observation(system,readings,candidate['cells'],0.)
        for fraction in levels:
            observation=observation_level(latent,fraction,b['noise_sd_log10'])
            future=rng.normal(observation['mean'],np.sqrt(observation['variance']),b['outer_samples'])
            if spatial is not None:spatial.start_level(observation)
            groups=[]
            for value in future:
                if spatial is not None:spatial.start_outer()
                groups.append([draw(observation,float(value)) for _ in range(b['inner_samples'])])
                if spatial is not None:spatial.finish_outer()
            conditional=np.asarray(groups)
            if spatial is not None:spatial.finish_level()
            group_var=conditional.var(axis=1,ddof=1).mean(axis=1);expected=float(group_var.mean());reductions=[]
            # Whole baseline draws, outer reading groups, then complete inner
            # vectors are resampled; spatial dependence remains intact.
            for _ in range(400):
                vb=float(baseline[boot_rng.integers(0,len(baseline),len(baseline))].var(axis=0,ddof=1).mean())*len(baseline)/(len(baseline)-1)
                ids=boot_rng.integers(0,len(conditional),len(conditional));variances=[]
                for g in ids:
                    values=conditional[g][boot_rng.integers(0,b['inner_samples'],b['inner_samples'])]
                    variances.append(float(values.var(axis=0,ddof=1).mean())*b['inner_samples']/(b['inner_samples']-1))
                if vb>1e-24:reductions.append(1-float(np.mean(variances))/vb)
            results.append(dict(candidate_id=candidate['id'],retained_sd_fraction=fraction,noise_sd_log10=observation['noise_sd'],
                future_readings_log10=future.tolist(),reading_mean_log10=observation['mean'],reading_variance_log10=observation['variance'],
                analytic_remaining_aggregate_variance_log10=observation['latent_variance']*observation['noise_sd']**2/observation['variance'],
                conditional_variances=group_var.tolist(),expected_conditional_variance=expected,absolute_reduction=v0-expected,relative_reduction=1-expected/v0,
                relative_reduction_ci95=np.quantile(reductions,[.025,.975]).tolist() if reductions else [0.,0.]))
            del conditional
        del latent,observation
    return dict(schema='goal-oriented-conditioning-result-v1',status='complete',plan=plan,budget=b,baseline_variance=v0,results=results,model_evaluations=done,
        interpretation='Expected conditional target variance averaged over future noisy aggregate readings. Candidates and retained-SD levels are separate experiments. Fractions prescribe residual SD of the latent sampled regional mean, not every cell or the browsing statistic. Negative MC reduction estimates are retained. Field targets use exactly the listed probes; spatial SD maps average within-reading variances, never pooled draws. No causal attribution or historical measurement recovery.')


def verify_model_context(recorded,current):
    """Compare content under role roots, allowing Windows/Linux path relocation."""
    if recorded.get('kind')!=current.get('kind') or recorded.get('fixed_run_id')!=current.get('fixed_run_id'):
        raise ValueError('The confirmation model must match the original fixed model and RUN')
    for key in ['random_k','cell_size_m','background_temperature']:
        if recorded['release25'].get(key)!=current['release25'].get(key):raise ValueError('Model physical context differs from original study')
    for key,default in [('mode','bounded'),('method','RK45'),('max_nfev',100000)]:
        if recorded.get('streamlines',{}).get(key,default)!=current.get('streamlines',{}).get(key,default):raise ValueError('Streamline calculation differs from original study')
    def inventory(meta):
        files={}
        for role,root in meta.get('paths',{}).items():
            prefix=str(root).replace('\\','/').rstrip('/')+'/'
            for name,checksum in meta.get('files_sha256',{}).items():
                norm=name.replace('\\','/')
                if norm.startswith(prefix):files[(role,norm[len(prefix):])]=checksum
        return files
    before=inventory(recorded);after=inventory(current)
    if not before or before!=after:raise ValueError('Model weights, upstream code or fixed physical inputs differ from original study; use matching assets')
    return dict(status='matched',compared_files=len(before),path_relocation_allowed=True,
        note='Device and host paths may differ; checkpoint, upstream code, prepared inputs and physical/streamline settings match. Current device/numerics are recorded separately.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir',type=Path,required=True);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--model-config',type=Path);parser.add_argument('--model-asset-root',type=Path)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--workers',type=int,default=4);parser.add_argument('--torch-threads',type=int,default=8)
    args=parser.parse_args(argv);plan=json.loads(args.plan.read_text(encoding='utf8'));manifest,law,b=validate_plan(plan,args.study_dir)
    destination=args.output_dir.resolve();source=args.study_dir.resolve()
    if destination==source or destination.is_relative_to(source):raise ValueError('Pilot output must be outside the frozen study')
    if destination.exists() and any(destination.iterdir()):
        names={p.name for p in destination.iterdir()}
        if names!={'plan.json'} or json.loads((destination/'plan.json').read_text(encoding='utf8'))!=plan:
            raise ValueError('Choose an empty pilot output directory or the matching prepared plan directory')
    if args.execute and args.model_config is None:raise ValueError('--execute requires --model-config with the matching RUN inputs')
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'plan.json').write_text(json.dumps(plan,indent=2,allow_nan=False),encoding='utf8')
    evaluations=b['baseline_samples']+len(plan['candidates'])*len(retained_levels(plan))*b['outer_samples']*b['inner_samples']
    print(f"Plan validated: {plan['reference_id']}, {plan['case']['profile']}, {plan['case']['observations']} readings; {len(plan['candidates'])} candidates, {evaluations} model evaluations. Full ensembles will not be saved.",flush=True)
    if not args.execute:
        print('Preparation only. Run with --execute and --model-config to propagate fresh conditional fields.',flush=True);return
    from ..surrogates.frozen_temperature import load_frozen_temperature_model
    from threadpoolctl import threadpool_limits
    model=load_frozen_temperature_model(args.model_config,asset_root=args.model_asset_root,torch_threads=args.torch_threads,reference_id=plan['reference_id'])
    model_match=verify_model_context(manifest['model'],model.metadata)
    if tuple(model.input_shape)!=tuple(plan['input_shape']) or model.cell_size_m!=plan['cell_size_m'] or model.background_temperature!=manifest['configuration'].get('background_temperature',model.background_temperature):
        raise ValueError('Loaded model input geometry or background differs from plan')
    spec=GSToolsReferenceSpec(**law['covariance']);system=KnownMeanConditioner(plan['input_shape'],spec,np.asarray(law['indices'],int).reshape(-1,2),mean_log10=law['known_mean_log10'],cell_size_m=plan['cell_size_m'])
    sampler=GSToolsReferenceFFTSampler(replace(spec,sigma_R=1.),system.shape,cell_size_m=system.cell_size_m,workers=args.workers,embedding_shape=manifest['configuration'].get('paired_embedding_shape'))
    started=time.perf_counter()
    from .conditional_spatial import SpatialPilot
    spatial=SpatialPilot(plan) if 'retained_sd_fractions' in plan or 'spatial_preview_size' in plan else None
    with threadpool_limits(limits=args.torch_threads):
        result=nested_experiment(plan,system,np.asarray(law['observed_log10_k']),sampler.sample_residual,model.predict_temperature,
            progress=lambda done,total:print(f'Model evaluations: {done}/{total}',flush=True),spatial=spatial)
    if spatial is not None:
        result['spatial_maps']=spatial.write(destination)
        result['spatial_engine_sha256']=digest(Path(__file__).with_name('conditional_spatial.py'))
    result.update(model_metadata=model.metadata,model_source_verification=model_match,sampler_metadata=sampler.metadata,elapsed_seconds=time.perf_counter()-started,plan_sha256=digest(args.plan),engine_sha256=digest(Path(__file__)))
    path=destination/'confirmation_result.json';path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    (destination/'result_files.json').write_text(json.dumps({p.name:digest(p) for p in destination.iterdir() if p.is_file() and p.name!='result_files.json'},indent=2),encoding='utf8')
    print(f'Completed pilot: {path}',flush=True)


if __name__=='__main__':main()
