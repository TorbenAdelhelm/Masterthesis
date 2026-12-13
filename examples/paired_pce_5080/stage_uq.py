"""Replay a Gaussian 5080 study and measure uncertainty through the frozen network."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
import time

from filelock import FileLock, Timeout
import numpy as np
import scipy
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from examples.paired_pce_5080 import (gaussian_study as gs, stage_metrics as metrics,
                                      stage_replay as replay, stage_report as report)
from examples.paired_pce_5080.coupling_inputs import sha


def code_hashes():
    from examples.paired_pce_5080 import error_model
    from subsurface_uq.sampling import bounded_kl, conditional_gaussian, separable_gaussian
    from subsurface_uq.surrogates import (bounded_streamlines, frozen_temperature,
                                          inference_device, release25, release25_runtime)

    modules = (gs, gs.kl, gs.kl.domain, metrics, replay, report, metrics.gm, metrics.stats,
               error_model, bounded_kl, conditional_gaussian, separable_gaussian,
               bounded_streamlines, frozen_temperature, inference_device, release25, release25_runtime)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return {f.name: sha(f) for f in paths}


def start(out, plan):
    path = out/"replay.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(plan)):
            raise ValueError("Source, selection, assets, device or code changed. Choose a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use a new output directory or an existing stage replay")
    else:
        gs.write_json(path, plan)
    return sha(path)


def checkpoint(path, identity, acc, records, sections, errors):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, identity=identity, records=json.dumps(records, allow_nan=False),
                 sections=sections[:len(records)], errors=errors[:len(records)], **vars(acc))
    tmp.replace(path)


def restore(path, identity, grid, weights):
    records = []
    errors = np.empty(len(weights))
    sections = np.empty((len(weights), 2, grid.output[0]))
    acc = metrics.Moments(grid.output)
    if path.exists():
        with np.load(path, allow_pickle=False) as rec:
            if rec["identity"].item() != identity:
                raise ValueError(f"Unmatched checkpoint {path}")
            records = json.loads(rec["records"].item())
            n = len(records)
            acc.mass = float(rec["mass"].item())
            if not 0 < n <= len(weights) or not np.isclose(acc.mass, weights[:n].sum()):
                raise ValueError(f"Invalid checkpoint progress {path}")
            for name in ("mean", "m2", "cross", "counts"):
                a = rec[name]
                if a.shape != getattr(acc, name).shape or not np.isfinite(a).all():
                    raise ValueError(f"Invalid checkpoint {name} in {path}")
                setattr(acc, name, a)
            sections[:n], errors[:n] = rec["sections"], rec["errors"]
    return acc, records, sections, errors


def process(out, identity, case, grid, sampling, seed, site, predict, chunks, weights,
            hashes, interval):
    folder = out/case["name"]
    folder.mkdir(exist_ok=True)
    done = folder/"complete.json"
    path = folder/"progress.npz"
    if done.exists():
        record = json.loads(done.read_text(encoding="utf-8"))
        if record["identity"] != identity or report.checksums(folder) != record["sha256"]:
            raise ValueError(f"Completed results changed in {folder}. Use a fresh output directory.")
        print("  verified completed results", flush=True)
        return
    acc, records, sections, errors = restore(path, identity, grid, weights)
    sampler = gs.ConditionalGaussian(*site, lengths_m=(case["row_m"], case["col_m"]))
    n = len(weights)
    first = len(records)
    t0 = time.monotonic()
    if first:
        print(f"  resuming after {first}/{n} draws", flush=True)
    with (folder/"inference.log").open("a", encoding="utf-8") as log:
        for i in range(first, n):
            if i == first or i % gs.CHUNK == 0:
                pos = i//gs.CHUNK
                rec = replay.load_chunk(chunks[pos], hashes[pos])
            with contextlib.redirect_stderr(log):
                fields, errors[i] = replay.replay(case, seed, i, rec, sampler, predict, grid, sampling)
            acc.add(fields, weights[i])
            measures, sections[i] = metrics.measure(fields, grid)
            records.append({k: float(v) for k, v in measures.items()})
            if (i+1) % interval == 0 or i+1 == n:
                checkpoint(path, identity, acc, records, sections, errors)
            if (i+1) % gs.CHUNK == 0 or i+1 == n:
                print(f"  {i+1}/{n}, maximum replay error {max(errors[:i+1]):.3g} C, "
                      f"{time.monotonic()-t0:.1f} s this session", flush=True)
    report.finish(folder, case, grid, acc, weights, records, sections, errors)
    gs.write_json(done, dict(identity=identity, sha256=report.checksums(folder)))
    path.unlink()


def run(args):
    src, out = args.source.resolve(), args.out.resolve()
    if src == out or src in out.parents or out in src.parents:
        raise ValueError("Use a separate --out outside the source tree")
    if args.checkpoint_every < 1:
        raise ValueError("Checkpoint interval must be positive")
    plan, digest, grid, sampling, n, cases = replay.read_plan(src, args.case, args.draws)
    print(f"{len(cases)} cases, {len(cases)*n} replays. Checking source chunks...", flush=True)
    inputs, fingerprints = {}, {}
    for case in cases:
        key = case["name"]
        paths, w = replay.chunks(src, case, plan, digest, n)
        inputs[key] = (paths, w)
        fingerprints[key] = [sha(p) for p in paths]
        print(f"  {key}: {n} draws, ESS {1/(w@w):.1f}", flush=True)
    with threadpool_limits(plan["threads"]):
        site, predict, device = replay.prepare(args.asset_root.resolve(), args.manifest, plan,
                                              grid, sampling, args.device)
        if args.check_only:
            print("Source headers and assets checked. No draw regenerated or model prediction made.")
            return
        settings = dict(schema=1, source_study_sha256=digest, source_chunks_sha256=fingerprints,
                        source_code_sha256=plan["code_sha256"],
                        code_sha256=code_hashes(),
                        numpy=np.__version__, scipy=scipy.__version__, device=device,
                        source_device=plan["model"]["device"]["selected"],
                        sampling_shape_rc=sampling.shape, shape_rc=grid.shape,
                        velocity_shape_rc=[dim-188 for dim in grid.shape],
                        velocity_origin_rc=[94, 94], native_output_rc=grid.output,
                        output_origin_rc=[166, 166], pumps_output_rc=grid.output_pumps,
                        input_origin_global_rc=grid.origin, cell_m=plan["cell_m"], years=plan["years"],
                        thresholds_C=plan["thresholds_C"], temperature_tolerance_C=replay.ATOL_C,
                        seed=plan["seed"], draws=n, cases=cases, threads=plan["threads"])
        out.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(out)+".lock", timeout=0):
            out.mkdir(exist_ok=True)
            identity = start(out, settings)
            for i, case in enumerate(cases, 1):
                key = case["name"]
                print(f"[{i}/{len(cases)}] {key}", flush=True)
                process(out, identity+":"+key, case, grid, sampling, plan["seed"], site, predict,
                        *inputs[key], fingerprints[key], args.checkpoint_every)
            report.publish(out, cases)
        print(f"Completed. Review {out/'stage_review.zip'}", flush=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True, help="Original Gaussian run with draws/")
    cli.add_argument("--asset-root", type=Path, default=ROOT)
    cli.add_argument("--manifest", type=Path, help="Same registered 55-well manifest as the source")
    cli.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    cli.add_argument("--case", nargs="+", help="Exact case names from study.json, default all")
    cli.add_argument("--draws", type=int, help="Replay a prefix of each case, default all")
    cli.add_argument("--checkpoint-every", type=int, default=50, help="Draws between rolling checkpoints")
    cli.add_argument("--out", type=Path, default=ROOT/"run_output"/"stage-5080")
    cli.add_argument("--check-only", action="store_true", help="Verify headers and assets without inference")
    try:
        run(cli.parse_args(argv))
    except Timeout:
        cli.error("Another stage replay is writing that output directory")
    except (FileNotFoundError, KeyError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
