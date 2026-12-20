"""Plan or execute exact-law directional importance sampling through the LGCNN.

The defensive proposal translates a conditional log-Gaussian field along the
posterior covariance with one selected input cell. Likelihood weighting
estimates probabilities under the ORIGINAL conditional field law. No KL map,
Gaussian temperature assumption, field clipping, or retained full ensembles.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ..ensemble_diagnostics import file_hash, write_json
from ..goal_oriented_conditioning import condition_base, linear_observation, verify_model_context
from ...sampling.controlled_fields import KnownMeanConditioner, physical_permeability
from ...sampling.gstools_reference import GSToolsReferenceSpec, GSToolsReferenceFFTSampler
from ...statistics.gaussian_output import temperature_qois
from ...statistics.importance import shift_conditional_field, importance_estimate


def make_plan(study_dir, case, *, region, input_cell, quantity, threshold_C, event_level,
              shift, samples=256, replicates=1, defensive_fraction=.1,seed=2026111707):
    study=Path(study_dir).resolve();folder=(study/case).resolve()
    if not folder.is_relative_to(study) or not folder.is_dir():raise ValueError('Completed case within source study required')
    manifest=json.loads((study/'manifest.json').read_text(encoding='utf8'));cfg=manifest['configuration']
    law=json.loads((folder/'input_summary.json').read_text(encoding='utf8'))
    shape=cfg.get('compact_storage',{}).get('temperature_shape')
    if shape is None:shape=list(np.load(folder/'temperature_ensemble.npy',mmap_mode='r').shape[1:])
    if len(region)!=4 or not 0<=region[0]<region[1]<=shape[0] or not 0<=region[2]<region[3]<=shape[1]:raise ValueError('Valid native output region required')
    if len(input_cell)!=2 or any(not 0<=v<n for v,n in zip(input_cell,cfg['shape'])):raise ValueError('Input cell outside native input grid')
    if list(input_cell) in law['indices']:raise ValueError('Importance direction cell is already exactly observed')
    if quantity not in {'mean_temperature_C','maximum_temperature_C','affected_area_km2'}:raise ValueError('Unsupported event quantity')
    if not all(np.isfinite(v) for v in [shift,threshold_C,event_level]) or shift==0 or samples<16 or replicates<1 or not 0<defensive_fraction<1:raise ValueError('Finite nonzero shift/event levels, samples >=16, repetitions >=1 and defensive fraction in (0,1) required')
    return dict(schema='native-gaussian-importance-v1',case=Path(case).as_posix(),reference_id=cfg['reference_id'],
        source_manifest_sha256=file_hash(study/'manifest.json'),input_summary_sha256=file_hash(folder/'input_summary.json'),
        region=list(region),input_cell=list(input_cell),quantity=quantity,temperature_threshold_C=float(threshold_C),
        event_level=float(event_level),event_operator='>',shift=float(shift),samples_per_arm=int(samples),
        replicates=int(replicates),defensive_fraction=float(defensive_fraction),seed=int(seed),
        total_model_evaluations=2*samples*replicates,retain_full_fields=False,
        interpretation='Fixed input-cell covariance shift with defensive original-law draws. Ordinary likelihood-weighted estimator targets the original full conditional law. Direction/shift are experimental choices; no guarantee of variance reduction. New paired MC arm; no Gaussian-output approximation.')


def execute(plan, study_dir, output_dir, *, model_config, model_asset_root=None, workers=4,torch_threads=8):
    study=Path(study_dir).resolve();output=Path(output_dir).resolve();folder=study/plan['case']
    if file_hash(study/'manifest.json')!=plan['source_manifest_sha256'] or file_hash(folder/'input_summary.json')!=plan['input_summary_sha256']:raise ValueError('Study or conditional law changed after planning')
    manifest=json.loads((study/'manifest.json').read_text(encoding='utf8'));cfg=manifest['configuration']
    law=json.loads((folder/'input_summary.json').read_text(encoding='utf8'))
    from ...surrogates.frozen_temperature import load_frozen_temperature_model
    model=load_frozen_temperature_model(model_config,asset_root=model_asset_root,torch_threads=torch_threads,reference_id=plan['reference_id'])
    match=verify_model_context(manifest['model'],model.metadata)
    spec=GSToolsReferenceSpec(**law['covariance'])
    system=KnownMeanConditioner(cfg['shape'],spec,np.asarray(law['indices'],int).reshape(-1,2),mean_log10=law['known_mean_log10'],cell_size_m=cfg['cell_size_m'])
    readings=np.asarray(law['observed_log10_k'])
    sampler=GSToolsReferenceFFTSampler(replace(spec,sigma_R=1.),system.shape,cell_size_m=system.cell_size_m,
        workers=workers,embedding_shape=cfg.get('paired_embedding_shape'))
    log=output/'evaluations.jsonl';records=[]
    if log.exists():
        for line in log.read_text(encoding='utf8').splitlines():records.append(json.loads(line))
    by_id={(r['replicate'],r['arm'],r['sample']):r for r in records}
    if len(by_id)!=len(records):raise ValueError('Duplicate checkpoint records')
    started=time.perf_counter();r0,r1,c0,c1=plan['region']
    with threadpool_limits(limits=torch_threads):
        observation=linear_observation(system,readings,[plan['input_cell']],0.)
        for rep in range(plan['replicates']):
            for arm in ['MC','IS']:
                for i in range(plan['samples_per_arm']):
                    key=(rep,arm,i)
                    if key in by_id:continue
                    draw_rng=np.random.default_rng(np.random.SeedSequence([plan['seed'],rep,0 if arm=='MC' else 1,i]))
                    seed=int(draw_rng.integers(0,2**32-1));shifted=arm=='IS' and draw_rng.random()>=plan['defensive_fraction']
                    field=condition_base(system,readings,sampler.sample_residual(seed))
                    if arm=='IS':field,weight,z=shift_conditional_field(field,observation,plan['shift'],shifted,plan['defensive_fraction'])
                    else:weight=1.;z=(float(field[tuple(plan['input_cell'])])-observation['mean'])/np.sqrt(observation['latent_variance'])
                    if len(system.indices):
                        error=float(np.max(np.abs(field[tuple(system.indices.T)]-readings)))
                        if error>1e-7*spec.sigma_R:raise ArithmeticError('Proposal changed an exact observation')
                    output_temperature=model.predict_temperature(physical_permeability(field))
                    if tuple(output_temperature.shape)!=tuple(cfg['compact_storage']['temperature_shape']):raise ValueError('Model output geometry differs from source')
                    q=float(temperature_qois(output_temperature[None,r0:r1,c0:c1],plan['temperature_threshold_C'],cfg['cell_size_m'])[plan['quantity']][0])
                    record=dict(replicate=rep,arm=arm,sample=i,field_seed=seed,shifted=bool(shifted),standardized_direction=z,
                        weight=weight,qoi=q,event=bool(q>plan['event_level']))
                    with log.open('a',encoding='utf8') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
                    records.append(record);by_id[key]=record
                    print(f'Native evaluations {len(records)}/{plan["total_model_evaluations"]}',flush=True)
    if len(records)!=plan['total_model_evaluations']:raise ValueError('Checkpoint has unexpected records')
    results=[]
    for rep in range(plan['replicates']):
        for arm in ['MC','IS']:
            rows=[r for r in records if r['replicate']==rep and r['arm']==arm]
            results.append(dict(replicate=rep,arm=arm,**importance_estimate(np.asarray([r['event'] for r in rows],bool),np.asarray([r['weight'] for r in rows]))))
    result=dict(schema='native-gaussian-importance-result-v1',plan=plan,results=results,
        model_metadata=model.metadata,model_source_verification=match,sampler_metadata=sampler.metadata,
        elapsed_seconds=time.perf_counter()-started,model_evaluations=len(records),
        notes=['Each arm targets the same original conditional law. Full fields were not saved.',
            'Do not treat weighted proposal hits as an unweighted event probability.',
            'Inspect weight mean, weighted event ESS and independent repetitions before claiming a gain.'])
    write_json(output/'results.json',result);return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-dir',type=Path,required=True);p.add_argument('--case',required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--region',type=int,nargs=4,required=True);p.add_argument('--input-cell',type=int,nargs=2,required=True)
    p.add_argument('--quantity',choices=['mean_temperature_C','maximum_temperature_C','affected_area_km2'],default='mean_temperature_C')
    p.add_argument('--threshold-C',type=float,default=10.9);p.add_argument('--event-level',type=float,required=True)
    p.add_argument('--shift',type=float,required=True);p.add_argument('--samples',type=int,default=256);p.add_argument('--replicates',type=int,default=1)
    p.add_argument('--defensive-fraction',type=float,default=.1);p.add_argument('--seed',type=int,default=2026111707)
    p.add_argument('--execute',action='store_true');p.add_argument('--model-config',type=Path);p.add_argument('--model-asset-root',type=Path)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--torch-threads',type=int,default=8)
    a=p.parse_args(argv)
    plan=make_plan(a.study_dir,a.case,region=a.region,input_cell=a.input_cell,quantity=a.quantity,
        threshold_C=a.threshold_C,event_level=a.event_level,shift=a.shift,samples=a.samples,replicates=a.replicates,
        defensive_fraction=a.defensive_fraction,seed=a.seed)
    out=a.output_dir.resolve();source=a.study_dir.resolve()
    if out==source or out.is_relative_to(source):raise ValueError('Output must be outside read-only study')
    if out.exists() and any(out.iterdir()):
        if not (out/'plan.json').exists() or json.loads((out/'plan.json').read_text(encoding='utf8'))!=plan:raise FileExistsError('Choose a fresh output directory or resume the identical plan')
    out.mkdir(parents=True,exist_ok=True);write_json(out/'plan.json',plan)
    print(f'Planned {plan["total_model_evaluations"]} native evaluations. Full fields will not be retained.',flush=True)
    if not a.execute:print('Preparation only. Add --execute and matching model assets to run.',flush=True);return
    if a.model_config is None:p.error('--execute requires --model-config')
    execute(plan,a.study_dir,out,model_config=a.model_config,model_asset_root=a.model_asset_root,workers=a.workers,torch_threads=a.torch_threads)


if __name__=='__main__':main()
