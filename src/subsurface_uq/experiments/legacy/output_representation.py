"""Held-out compact Gaussian output-field benchmark and exact rare-event demonstration.

Reads one completed native-temperature ensemble. No LGCNN evaluations. The
Gaussian tail demonstration validates the sampling method on the fitted law;
it is not validation of unobserved LGCNN tail probabilities.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import ks_2samp, norm
from threadpoolctl import threadpool_limits

from ..ensemble_diagnostics import file_hash, write_json
from ...statistics.gaussian_output import fit_gaussian_output, temperature_qois, projection_checks, choose_rank
from ...statistics.importance import tail_benchmark


def binomial_interval(k, n):
    """Wilson 95% interval for iid held-out whole-field event indicators."""
    z = 1.959963984540054
    p = k / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [float(max(0, center-half)), float(min(1, center+half))]


def nested_events(fields, order, sizes, threshold):
    ordered = np.asarray(fields).reshape(len(fields), -1)[:, order]
    minima = np.minimum.accumulate(ordered, axis=1)
    return np.column_stack([np.ones(len(fields), bool) if n == 0 else minima[:, n-1] > threshold for n in sizes])


def run(study_dir, case, output_dir, *, region=None, threshold_C=10.9, max_rank=128,
        generated_samples=4096, seed=2026111701, threads=4):
    study, output = Path(study_dir).resolve(), Path(output_dir).resolve()
    folder = (study / case).resolve()
    if not folder.is_relative_to(study) or not folder.is_dir():
        raise ValueError('A completed case within the study required')
    if output == study or output.is_relative_to(study):
        raise ValueError('Output must be outside the read-only source study')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose a fresh output directory')
    if generated_samples < 256 or max_rank < 2 or not np.isfinite(threshold_C) or not 1 <= threads <= 32:
        raise ValueError('Use at least 256 Gaussian draws, rank >=2, finite threshold and 1–32 threads')
    manifest_path = study/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    path = folder/'temperature_ensemble.npy'
    ledger = json.loads((folder/'result_files.json').read_text(encoding='utf8'))
    print('Verifying source temperature ensemble', flush=True)
    checksum = file_hash(path)
    if checksum != ledger.get(path.name):
        raise ValueError('Source temperature checksum mismatch')
    stamp = path.stat().st_size, path.stat().st_mtime_ns
    source = np.load(path, mmap_mode='r', allow_pickle=False)
    if source.ndim != 3 or len(source) < 100:
        raise ValueError('At least 100 complete native output fields required')
    region = list(region or [0, source.shape[1], 0, source.shape[2]])
    r0,r1,c0,c1 = region
    if not 0 <= r0 < r1 <= source.shape[1] or not 0 <= c0 < c1 <= source.shape[2]:
        raise ValueError('Region outside native output')
    if (r1-r0)*(c1-c0) > 150000:
        raise ValueError('Choose a region <=150,000 native cells for this pilot; no silent spatial decimation')
    print('Reading native region; no spatial decimation', flush=True)
    fields = np.empty((len(source), r1-r0, c1-c0), dtype=float)
    for i in range(len(source)):
        fields[i] = source[i,r0:r1,c0:c1]
    if not np.isfinite(fields).all():
        raise ValueError('Nonfinite temperatures')
    n = len(fields)
    ids = np.random.default_rng(seed).permutation(n)
    nfit,nval = int(.6*n), int(.2*n)
    fit_ids, val_ids, test_ids = ids[:nfit], ids[nfit:nfit+nval], ids[nfit+nval:]
    max_rank = min(max_rank,nfit-1,fields[0].size)
    ranks = sorted(set([r for r in [2,4,8,16,32,64,128,256] if r <= max_rank]+[max_rank]))
    output.mkdir(parents=True);(output/'figures').mkdir()
    started = time.perf_counter()
    cell_size = float(manifest['configuration']['cell_size_m'])
    background = float(manifest.get('model',{}).get('release25',{}).get('background_temperature',10.6))
    with threadpool_limits(limits=threads):
        print('Fitting training-only snapshot POD', flush=True)
        model = fit_gaussian_output(fields[fit_ids],max_rank)
        ranks = sorted(set([r for r in ranks if r <= len(model.scales)]+[len(model.scales)]))
        checks = projection_checks(model,fields[val_ids],ranks,threshold_C,cell_size)
        selection = choose_rank(checks)
        rank = selection['rank']
        print(f'Selected rank {rank}; reconstruction passed={selection["reconstruction_passed"]}',flush=True)
        # All following evaluation uses the already fixed model and rank.
        mean = model.mean.reshape(model.shape)
        sd = np.sqrt(model.variance_map(rank))
        pmap = np.where(sd>0,norm.sf(np.divide(threshold_C-mean,sd,out=np.zeros_like(sd),where=sd>0)),mean>threshold_C)
        # A training-defined family, including the 95% pointwise region.
        levels = sorted(set([.999,.995,.99,.975,.95,.9,.8,.7,.5]+
            np.linspace(.35,min(.995,float(pmap.max())),16).tolist()),reverse=True)
        order = np.argsort(-pmap.ravel(),kind='stable')
        sizes = [int(np.count_nonzero(pmap>=p)) for p in levels]
        native_q = temperature_qois(fields[test_ids],threshold_C,cell_size)
        native_events = nested_events(fields[test_ids],order,sizes,threshold_C)
        native_map = (fields[test_ids]>threshold_C).mean(0)
        test_scores = model.project(fields[test_ids])
        reconstruction = model.reconstruct(test_scores,rank)
        projected_q = temperature_qois(reconstruction,threshold_C,cell_size)
        gaussian_q = {k:[] for k in native_q}
        gaussian_hits = np.zeros(len(sizes),int)
        below_background = 0
        snapshots = None
        rng = np.random.default_rng(seed+1)
        for start in range(0,generated_samples,64):
            batch = model.sample(rng,min(64,generated_samples-start),rank)
            if snapshots is None:snapshots=batch[:4].copy()
            for key,values in temperature_qois(batch,threshold_C,cell_size).items():gaussian_q[key].extend(values)
            gaussian_hits += nested_events(batch,order,sizes,threshold_C).sum(0)
            below_background += int(np.count_nonzero(batch<background))
        gaussian_q = {k:np.asarray(v) for k,v in gaussian_q.items()}
        metrics=[]
        for key,values in native_q.items():
            fitted=gaussian_q[key]
            metrics.append(dict(quantity=key,test_mean=float(values.mean()),gaussian_mean=float(fitted.mean()),
                test_sd=float(values.std(ddof=1)),gaussian_sd=float(fitted.std(ddof=1)),
                test_q05_q50_q95=np.quantile(values,[.05,.5,.95]).tolist(),
                gaussian_q05_q50_q95=np.quantile(fitted,[.05,.5,.95]).tolist(),
                projected_test_q05_q50_q95=np.quantile(projected_q[key],[.05,.5,.95]).tolist(),
                ks_distance=float(ks_2samp(values,fitted).statistic),
                test_projection_rmse=float(np.sqrt(np.mean((projected_q[key]-values)**2)))))
        excursions=[]
        for j,(level,size) in enumerate(zip(levels,sizes)):
            k=int(native_events[:,j].sum())
            excursions.append(dict(pointwise_probability_cutoff=level,native_cells=size,area_km2=size*cell_size**2/1e6,
                test_event_count=k,test_count=len(test_ids),test_probability=k/len(test_ids),
                test_ci95=binomial_interval(k,len(test_ids)),gaussian_probability=float(gaussian_hits[j]/generated_samples),
                gaussian_draws=generated_samples,empty_set=size==0))
        raw_q_mean=float(model.mean.mean())
        q_loadings=model.modes[:rank].mean(1)*model.scales[:rank]
        raw_q_sd=float(np.linalg.norm(q_loadings))
        benchmark=tail_benchmark(seed=seed+2)
        benchmark['temperature_interpretation']=dict(mean_C=raw_q_mean,sd_C=raw_q_sd,
            thresholds_C=[raw_q_mean+raw_q_sd*norm.isf(p) for p in [.01,.001,.0001]],
            note='Exact ONLY for the fitted Gaussian regional-mean law. Thresholds chosen to demonstrate tail estimators; not validated LGCNN risk thresholds.')
    result=dict(schema='output-representation-benchmark-v1',reference_id=manifest['configuration'].get('reference_id'),case=Path(case).as_posix(),
        region=region,native_shape=list(source.shape[1:]),cell_size_m=cell_size,threshold_C=threshold_C,background_temperature_C=background,
        source_manifest_sha256=file_hash(manifest_path),source_temperature_sha256=checksum,seed=seed,
        fit_ids=fit_ids.tolist(),validation_ids=val_ids.tolist(),test_ids=test_ids.tolist(),rank_selection=selection,
        reconstruction_checks=checks,metrics=metrics,excursion_sets=excursions,generated_samples=generated_samples,
        rank=rank,retained_training_variance=model.retained_fraction(rank),
        test_below_background_fraction=float(np.mean(fields[test_ids]<background)),
        gaussian_below_background_fraction=below_background/(generated_samples*fields[0].size),
        model_evaluations=0,elapsed_seconds=time.perf_counter()-started,
        engine_sha256=file_hash(Path(__file__)),
        distribution_status='Approximation evaluated on held-out fields; not physically calibrated.',
        limitations=['Gaussian independent-score model is an assumption. POD orthogonality alone does not establish it.',
            'Omitted residual is measured, not replaced by independent noise. No temperature clipping.',
            'Synthetic Gaussian draws do not increase the number of independent LGCNN realizations.',
            'Held-out binomial intervals concern fixed, training-defined regions and exclude fitted-law uncertainty.',
            'Output-only law cannot predict measurement interventions or validate unseen LGCNN tails.'])
    np.savez_compressed(output/'gaussian_output_model.npz',mean_C=model.mean.reshape(model.shape),
        modes=model.modes[:rank].reshape((rank,)+model.shape),scales=model.scales[:rank],fit_ids=fit_ids,
        validation_ids=val_ids,test_ids=test_ids,region=region)
    np.savez_compressed(output/'numerical_results.npz',**{f'test_{k}':v for k,v in native_q.items()},
        **{f'projected_{k}':v for k,v in projected_q.items()},
        **{f'gaussian_{k}':v for k,v in gaussian_q.items()},test_exceedance_probability=native_map,
        gaussian_exceedance_probability=pmap,mean_temperature_C=mean,sd_temperature_C=sd,
        native_example_C=fields[test_ids[0]],projected_example_C=reconstruction[0],gaussian_examples_C=snapshots,
        test_projection_error_C=np.sqrt(np.mean((reconstruction-fields[test_ids])**2,axis=0)))
    write_json(output/'results.json',result);write_json(output/'rare_event_benchmark.json',benchmark)
    with (output/'qoi_metrics.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    if stamp != (path.stat().st_size,path.stat().st_mtime_ns):raise RuntimeError('Source changed during analysis')
    from ...visualization.output_representation import render_report
    render_report(output,result,benchmark)
    write_json(output/'result_files.json',{p.relative_to(output).as_posix():file_hash(p) for p in output.rglob('*') if p.is_file() and p.name!='result_files.json'})
    print(f'Completed: {output}/report.html',flush=True)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study-dir',type=Path,required=True);p.add_argument('--case',required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--region',nargs=4,type=int)
    p.add_argument('--threshold-C',type=float,default=10.9);p.add_argument('--max-rank',type=int,default=128)
    p.add_argument('--generated-samples',type=int,default=4096);p.add_argument('--seed',type=int,default=2026111701)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args(argv);run(a.study_dir,a.case,a.output_dir,region=a.region,threshold_C=a.threshold_C,
        max_rank=a.max_rank,generated_samples=a.generated_samples,seed=a.seed,threads=a.threads)


if __name__=='__main__':main()
