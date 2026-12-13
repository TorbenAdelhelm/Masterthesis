"""Compare Gaussian permeability covariance scenarios by direct frozen 5080 inference."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from examples.paired_pce_5080 import conditional_kl as kl, gaussian_metrics as metrics
from examples.paired_pce_5080.coupling_inputs import sha
from subsurface_uq.sampling.conditional_gaussian import ConditionalGaussian
from subsurface_uq.surrogates.release25_runtime import PreparedLGCNNScenario

LENGTHS = (250., 50., 100., 500., 1000., 2500., kl.LENGTH_M)
DIRECTIONS = ("isotropic", "along", "across")
CHUNK = 10
RESULTS = ("summary.json", "input_comparison.csv", "responses.csv", "roi_convergence.csv",
           "maps.npz", "samples.npz")
MANIFEST = "run_output/run_recovery/RUN_4/inputs/manifest.json"
PREPARED = "data/synthetic_release/prepared_temperature"


def scenarios(lengths, directions, ratio):
    if (not lengths or not directions or not 1 < ratio < np.inf
            or len(set(lengths)) != len(lengths) or len(set(directions)) != len(directions)
            or not set(directions) <= set(DIRECTIONS)):
        raise ValueError("Use unique lengths and directions and an anisotropy ratio above 1")
    cases = []
    for length in lengths:
        for direction in directions:
            scale = {"isotropic": 1., "along": np.sqrt(ratio), "across": 1/np.sqrt(ratio)}[direction]
            row, col = length*scale, length/scale
            if not (kl.domain.CELL <= min(row, col) and max(row, col) < np.inf):
                raise ValueError("Both Gaussian scales must be finite and at least one 5 m cell")
            cases.append(dict(name=f"{direction}_{float(length)}m", length_m=length,
                              direction=direction, row_m=row, col_m=col))
    return cases


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def load_assets(args):
    assets = args.asset_root.resolve()
    manifest = args.manifest or assets/MANIFEST
    prepared = assets/PREPARED
    need = [manifest, prepared/"info.yaml"]
    if not args.screen_only:
        need.append(assets/"external/release25-repo/Heat-Plume-Prediction")
        need.extend(assets/f"models/LGCNN_step{step}_randomK" for step in (1, 3))
    for run in (("RUN_1",) if args.screen_only else ("RUN_1", "RUN_4")):
        if not (prepared/"Inputs"/run).exists():
            need.append(prepared/"Inputs"/(run+".pt"))
    missing = [str(path) for path in need if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing private 5080 inputs. Use --asset-root with the extracted "
                                "Gaussian_5080_assets directory. Missing:\n" + "\n".join(missing))
    site = kl.site_data(json.loads(manifest.read_text(encoding="utf-8")), args.sampling)
    predict, model = None, {}
    if not args.screen_only:
        predict, model = kl.frozen_predictor(assets, args.threads, device=args.device,
                                             full_output=True, grid=args.grid)
        model["files_sha256"] = sorted(model["files_sha256"].values())
    ref = PreparedLGCNNScenario.from_prepared_pki(prepared, "RUN_1")
    reference = metrics.reference_patches(ref.original_permeability.cpu().numpy())
    reference_file = prepared/"Inputs"/"RUN_1"
    if not reference_file.exists():
        reference_file = reference_file.with_suffix(".pt")
    model.update(reference_run="RUN_1", pressure_run="RUN_4", reference_sha256=sha(reference_file), reference_patches=len(reference),
                 manifest_sha256=sha(manifest))
    return site, predict, model, reference


def plan_run(out, args, model, cases):
    grid = args.grid
    plan = dict(schema=2, screen_only=args.screen_only, seed=args.seed, draws=args.draws, cases=cases, model=model,
                threads=args.threads, numpy=np.__version__, cell_m=metrics.CELL, years=kl.domain.YEARS,
                shape_rc=grid.shape, native_output_rc=grid.output, output_origin_rc=(166, 166),
                input_origin_global_rc=grid.origin, sampling_shape_rc=args.sampling.shape,
                sampling_origin_global_rc=args.sampling.origin, pumps_output_rc=grid.output_pumps,
                pumps_parent_rc=grid.pumps, wells=55, bounds_m2=kl.BOUNDS, noise_sd_log10=kl.NOISE_SD,
                thresholds_C=metrics.LIMITS, kernel="Gaussian exp(-0.5*((dr/row_m)^2+(dc/col_m)^2))")
    # Include inference and sampling code to prevent mixing runs after an implementation change.
    from subsurface_uq.sampling import bounded_kl, separable_gaussian, training_compatibility
    from subsurface_uq.surrogates import (frozen_temperature, release25_runtime, release25,
                                          bounded_streamlines, inference_device)
    modules = (kl, metrics, metrics.stats, training_compatibility, ConditionalGaussian, bounded_kl,
               separable_gaussian, frozen_temperature, release25, release25_runtime,
               bounded_streamlines, inference_device)
    files = [Path(__file__), *(Path(inspect.getfile(m)) for m in modules)]
    plan["code_sha256"] = {path.name: sha(path) for path in files}
    dest = out/"study.json"
    out.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if json.loads(dest.read_text(encoding="utf-8")) != json.loads(json.dumps(plan)):
            raise ValueError("Study settings, assets or device changed. Choose a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory or resume an existing study.")
    else:
        write_json(dest, plan)
    return sha(dest)


def stream(case, seed, index):
    # Stable across reordered sweeps and the input-only screen.
    tag = hashlib.sha256(case["name"].encode()).digest()[:8]
    return np.random.default_rng([seed, int.from_bytes(tag, "little"), index])


def screen(out, site, cases, reference, args):
    rows = []
    r, c = args.sampling.pumps[0]
    window = (slice(r-8, r+72), slice(c-32, c+32))
    for case in cases:
        sampler = ConditionalGaussian(*site, lengths_m=(case["row_m"], case["col_m"]))
        k, logw = zip(*(sampler.draw(stream(case, args.seed, i), window)
                         for i in range(args.draws)))
        w = softmax(logw)
        for values in metrics.compare_inputs(np.stack(k), w, reference):
            rows.append(dict(**case, ess=float(1/(w @ w)), **values))
        print(f"  {case['name']}  ESS {1/(w @ w):.1f}", flush=True)
    kl.domain.write_csv(out/"screen.csv", rows)
    print("Input comparison", out/"screen.csv", flush=True)


def infer(folder, case, sampler, predict, draws, seed, study_hash, grid, sampling):
    """Atomically checkpoint disjoint chunks. Every draw has its own stable random stream."""
    store = folder/"draws"
    store.mkdir(parents=True, exist_ok=True)
    k = np.empty((draws, *grid.output), dtype=np.float32)
    t = np.empty_like(k)
    logw = np.empty(draws)
    bounds = np.empty((draws, 2, 2))
    crop = grid.window_in(sampling)
    window = tuple(slice(166, 166+n) for n in grid.output)
    start = time.monotonic()
    for lo in range(0, draws, CHUNK):
        hi = min(draws, lo+CHUNK)
        chunk = store/f"{lo:07d}.npz"
        if chunk.exists():
            with np.load(chunk, allow_pickle=False) as rec:
                if (rec["study"].item() != study_hash or rec["case"].item() != case["name"]
                        or not np.array_equal(rec["index"], np.arange(lo, hi))):
                    raise ValueError(f"Unmatched cache at {chunk}")
                k[lo:hi], t[lo:hi] = rec["permeability_m2"], rec["temperature_C"]
                logw[lo:hi], bounds[lo:hi] = rec["log_weight"], rec["outside"]
            continue
        digests, source_hashes = [], []
        for i in range(lo, hi):
            source, logw[i] = sampler.draw(stream(case, seed, i))
            source_hashes.append(kl.domain.digest(source))
            field = np.ascontiguousarray(source[crop])
            digests.append(kl.domain.digest(field))
            k[i] = field[window]
            with (folder/"inference.log").open("a", encoding="utf-8") as log:
                with contextlib.redirect_stderr(log):
                    pred, diag = predict(field)
            if pred.shape != grid.output:
                raise ValueError(f"Unexpected temperature shape {pred.shape}")
            t[i] = pred
            bounds[i] = [[diag[stage]["fraction_below"], diag[stage]["fraction_above"]]
                         for stage in ("cnn1", "cnn3")]
        tmp = chunk.with_suffix(".tmp")
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, study=study_hash, case=case["name"], index=np.arange(lo, hi),
                                permeability_m2=k[lo:hi], temperature_C=t[lo:hi],
                                log_weight=logw[lo:hi], outside=bounds[lo:hi], parent_sha256=digests,
                                sampling_sha256=source_hashes)
        tmp.replace(chunk)
        print(f"  {hi}/{draws} fields, {time.monotonic()-start:.1f} s this session", flush=True)
    if (not np.isfinite(k).all() or k.min() <= 0 or not np.isfinite(t).all()
            or not np.isfinite(logw).all() or not np.isfinite(bounds).all()):
        raise ValueError(f"Invalid cached results in {folder}")
    return k, t, softmax(logw), bounds


def summarize(folder, case, sampler, k, t, w, bounds, reference, grid):
    report, maps, samples, comparison, response, convergence = metrics.analyze(k, t, w, reference, grid)
    ess = float(1/(w @ w))
    outside = np.einsum("i,ijk->jk", w, bounds)
    report.update(case=case, shape_rc=grid.shape, native_output_rc=grid.output,
                  draws=len(w), ess=ess, max_weight=float(w.max()), low_ess=ess < .5*len(w),
                  ranks=sampler.ranks, covariance_error_bound=sampler.covariance_error_bound,
                  cnn1_below=outside[0, 0], cnn1_above=outside[0, 1],
                  cnn3_below=outside[1, 0], cnn3_above=outside[1, 1])
    if not np.isfinite(report["pump_correlation"]):
        report["pump_correlation"] = None
    np.savez_compressed(folder/"maps.npz", **maps)
    np.savez_compressed(folder/"samples.npz", **samples)
    for name, rows in (("input_comparison", comparison), ("responses", response),
                       ("roi_convergence", convergence)):
        kl.domain.write_csv(folder/(name+".csv"), rows)
    write_json(folder/"summary.json", report)
    return report


def publish(out, cases):
    """Refresh the comparison after each finished case, including on resume."""
    rows = []
    for case in cases:
        path = out/case["name"]/"summary.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        for j, entry in enumerate(r["full"]["areas"]):
            roi = r["roi"]["areas"][j]
            rows.append(dict(**case, rows=r["shape_rc"][0], cols=r["shape_rc"][1],
                             threshold_C=entry["threshold_C"], ess=r["ess"],
                             low_ess=r["low_ess"], max_weight=r["max_weight"],
                             cnn1_outside=r["cnn1_above"]+r["cnn1_below"],
                             cnn3_outside=r["cnn3_above"]+r["cnn3_below"],
                             k_pc1=r["roi_log10_k"]["pc1"], t_pc1=r["roi_temperature"]["pc1"],
                             k_n95=r["roi_log10_k"]["n95"], t_n95=r["roi_temperature"]["n95"],
                             pump_log_k_r=r["pump_correlation"],
                             full_peak_mean_C=r["full"]["peak_C"]["mean"],
                             full_peak_p95_C=r["full"]["peak_C"]["q95"],
                             full_peak_gt_14_probability=r["full_peak_gt_14_probability"],
                             full_area_mean_m2=entry["area_m2"]["mean"],
                             full_area_mean_mcse_m2=entry["mean_mcse_m2"],
                             full_area_p95_m2=entry["area_m2"]["q95"],
                             full_edge_probability=entry["edge_probability"],
                             roi_area_mean_m2=roi["area_m2"]["mean"],
                             roi_area_p95_m2=roi["area_m2"]["q95"],
                             roi_edge_probability=roi["edge_probability"]))
    kl.domain.write_csv(out/"comparison.csv", rows)


def run(args):
    if args.draws < 2 or args.seed < 0 or args.threads < 1:
        raise ValueError("Need at least two draws per case, a nonnegative seed and positive threads")
    cases = scenarios(args.lengths_m, args.directions, args.ratio)
    out = args.out.resolve()
    print(f"{len(cases)} cases, {args.draws*len(cases)} total draws. Output {out}", flush=True)
    print(f"Sampling {args.sampling.shape}, input {args.grid.shape}, output {args.grid.output}", flush=True)
    if not args.screen_only:
        size = 8 * args.draws * np.prod(args.grid.output) * len(cases) / 1e9
        print(f"Paired arrays before compression: {size:.2f} GB across all cases.", flush=True)
    site, predict, model, reference = load_assets(args)
    study_hash = plan_run(out, args, model, cases)
    if args.screen_only:
        return screen(out, site, cases, reference, args)
    for pos, case in enumerate(cases, 1):
        folder = out/case["name"]
        print(f"[{pos}/{len(cases)}] {case['name']}", flush=True)
        complete = all((folder/name).is_file() for name in RESULTS)
        if complete and all((folder/"draws"/f"{i:07d}.npz").is_file()
                            for i in range(0, args.draws, CHUNK)):
            print("  already complete", flush=True)
            continue
        sampler = ConditionalGaussian(*site, lengths_m=(case["row_m"], case["col_m"]))
        arrays = infer(folder, case, sampler, predict, args.draws, args.seed, study_hash,
                       args.grid, args.sampling)
        report = summarize(folder, case, sampler, *arrays, reference, args.grid)
        del arrays
        publish(out, cases)
        print(f"  ESS {report['ess']:.1f} / {args.draws}" +
              ("  WARNING: low effective sample size" if report["low_ess"] else ""), flush=True)
        for area in report["full"]["areas"]:
            if area["edge_probability"] > 0:
                print(f"  {area['threshold_C']} C plume touches the full grid boundary in "
                      f"{area['edge_probability']:.1%} of weighted draws. Areas are window-limited.",
                      flush=True)
    publish(out, cases)
    from examples.paired_pce_5080.gaussian_report import plot
    plot(out, cases)
    dest = out/"review.zip"
    with zipfile.ZipFile(dest.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("study.json", "comparison.csv", "overview.png"):
            z.write(out/name, name)
        for case in cases:
            for name in RESULTS:
                path = out/case["name"]/name
                z.write(path, path.relative_to(out))
    dest.with_suffix(".tmp").replace(dest)
    print(f"Completed. Review {dest}", flush=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--asset-root", type=Path, default=ROOT)
    cli.add_argument("--manifest", type=Path, help="Override the registered 55-well RUN_4 manifest")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--shape", nargs=2, type=int, default=kl.SHAPE, metavar=("ROWS", "COLS"),
                     help="5080 grid in 5 m cells. Extend downstream and symmetrically across flow.")
    cli.add_argument("--sample-shape", nargs=2, type=int, metavar=("ROWS", "COLS"),
                     help="Common sampling grid for paired size comparisons (defaults to --shape)")
    cli.add_argument("--screen-only", action="store_true", help="Compare inputs with RUN_1 without inference")
    cli.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--draws", type=int, default=1000, help="Independent draws per scenario")
    cli.add_argument("--seed", type=int, default=508013)
    cli.add_argument("--lengths-m", type=float, nargs="+", default=LENGTHS)
    cli.add_argument("--directions", nargs="+", choices=DIRECTIONS, default=DIRECTIONS)
    cli.add_argument("--ratio", type=float, default=3., help="Major/minor length, at fixed geometric mean")
    args = cli.parse_args(argv)
    with threadpool_limits(max(1, args.threads)):
        try:
            args.grid = kl.SiteGrid(tuple(args.shape))
            args.sampling = kl.SiteGrid(tuple(args.sample_shape or args.shape))
            args.grid.window_in(args.sampling)
            if args.out is None:
                name = "gaussian_screen" if args.screen_only else "gaussian_5080"
                if args.grid.shape != kl.SHAPE or args.sampling.shape != kl.SHAPE:
                    name += f"_{args.shape[0]}x{args.shape[1]}"
                args.out = ROOT/"run_output"/name
            run(args)
        except (FileNotFoundError, ValueError) as exc:
            cli.error(str(exc))


if __name__ == "__main__":
    main()
