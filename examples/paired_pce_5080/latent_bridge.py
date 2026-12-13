"""Train two field codecs, bridge their latent spaces and evaluate permeability UQ."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from examples.paired_pce_5080 import latent_baseline, temperature_stats as stats
from examples.paired_pce_5080.coupling_inputs import DIM, ROI, load_samples, sha
from examples.paired_pce_5080.permeability_uq import matched_design
from subsurface_uq.surrogates.kernel_divergence import bandwidth, geometry, kernel_kl
from subsurface_uq.surrogates.latent_bridge import LatentBridge, Pairs, Settings, fit_bridges

LIMITS = (11.1, 11.6)


def context(k, pump):
    """The upstream pump's permeability is available from the input ROI alone."""
    return k[:, 8, 32, None].log10() if pump else k.new_empty((len(k), 0))


def _pairs(k, t, w, device, pump):
    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    field = tensor(k)
    return Pairs(field, tensor(t), context(field, pump), tensor(w))


def load_data(pilot, root, device, pump):
    from examples.paired_pce_5080 import conditional_kl as kl

    plan, package = load_samples(root)
    start = len(plan["tasks"])
    x = package["coordinates"][start:]
    w = package["ensemble_weights"]
    spec, generator, design = matched_design(pilot, plan, x, w)
    train_x, val_x = (design[key][0][:, :DIM] for key in ("train", "validation"))
    rows = np.vstack((train_x, val_x, x, package["coordinates"][:start]))
    if len(np.unique(rows, axis=0)) != len(rows):
        raise ValueError("Require disjoint training, validation, task and propagation inputs")

    def pilot_pairs(split):
        coords, weights = design[split]
        inputs = []
        for i, z in enumerate(coords):
            parent = generator.generate(z[:DIM]).astype(np.float32)
            path = pilot / "predictions" / f"{split}-{DIM}-{i}.npz"
            with np.load(path, allow_pickle=False) as rec:
                if rec["sha256"].item() != kl.domain.digest(parent):
                    raise ValueError(f"Unmatched permeability at {split} row {i}")
            inputs.append(kl.domain.regions(parent)["roi"].copy())
        t = kl.read_predictions(pilot, split, DIM, len(coords))
        return _pairs(np.stack(inputs), t, weights, device, pump)

    k = package["permeability_m2"][start:]
    for i, row in enumerate(x):
        parent = generator.generate(row).astype(np.float32)
        if not np.array_equal(k[i], kl.domain.regions(parent)["roi"]):
            raise ValueError(f"Unmatched propagation input at row {i}")
    test = _pairs(k, package["lgcnn_C"][start:], w, device, pump)
    # Average latent field direction in the fixed 5080 pump window.
    r, c = plan["pumps_rc"][0]
    row = generator.rows[r-8:r+72].mean(0)
    col = generator.cols[c-32:c+32].mean(0)
    axis = np.kron(row, col) @ generator.modes[:, :DIM]
    axis /= np.linalg.norm(axis)
    source = dict(pilot_seed=spec["seed"], first_propagation_row=start,
                  **{k: plan[k] for k in ("seed", "generator_sha256", "samples_sha256",
                     "pressure_sha256", "model_file_hashes", "source_manifest_sha256",
                     "years", "cell_m", "pumps_rc", "roi_rc")})
    return pilot_pairs("train"), pilot_pairs("validation"), test, train_x, x, axis, source


def write_fields(out, name, t, weights, cell_m, limits=LIMITS):
    maps, samples = stats.fields(t, weights, limits, cell_m)
    np.savez_compressed(out / f"{name}_uq.npz", temperature_C=t, **maps, **samples)
    return maps, samples


def score(t, pred, direct, approx):
    maps, ref = direct
    other, samples = approx
    w = ref["weights"]
    report = stats.comparison(t, pred, maps, other, w)
    distances = [float(wasserstein_distance(a, b, w, w)) for a, b in zip(
        np.column_stack((ref["peak_C"], ref["area_m2"])).T,
        np.column_stack((samples["peak_C"], samples["area_m2"])).T)]
    sd = np.sqrt(maps["variance_C2"].mean())
    prob = maps["probability_gt"]
    pscale = np.mean(prob * (1 - prob))**.5
    q = np.column_stack((ref["peak_C"], ref["area_m2"]))
    scales = np.sqrt(w @ (q - w @ q)**2)
    # Same five blocks as the distribution-aware PCE and kernel experiments.
    combined = None
    if min(sd, pscale, *scales) > 0:
        qloss = distances / scales
        combined = float(np.mean([report["mean_map_rmse_C"] / sd,
                         stats.rms(maps["sd_C"] - other["sd_C"]) / sd,
                         stats.rms(prob - other["probability_gt"]) / pscale,
                         qloss[0], qloss[1:].mean()]))
    return dict(**report, peak_W1_C=distances[0], area_W1_m2=distances[1:],
                uq_score=combined, summary=stats.summary(other, samples))


@torch.no_grad()
def diagnostics(model, data, width):
    """Target encoding is reserved for diagnostics, after making predictions."""
    a, b = model.permeability, model.temperature
    c = model.context(data.context)
    log_k = data.k.log10()
    zk = a.encode(a.project(log_k), c)[0]
    zt = b.encode(b.project(data.t), c)[0]
    mapped = model.mapper(zk)
    w = data.weights

    def rmse(pred, target):
        return float((w @ (pred - target.flatten(1)).square().mean(1)).sqrt())

    # Preserve the physical context to check if the decoder ignores the mapping.
    shuffled = b.lift(b.decode(mapped.roll(1, dims=0), c))
    return dict(latent_kkl=max(0., float(kernel_kl(zt, mapped, w, width, model.cfg.alpha))),
                input_vs_target=geometry(zk, zt, w, model.cfg.alpha),
                mapped_vs_target=geometry(mapped, zt, w, model.cfg.alpha),
                rolled_latent_rmse_C=rmse(shuffled, data.t),
                log10_k_reconstruction_rmse=rmse(a.lift(a.decode(zk, c)), log_k),
                temperature_reconstruction_rmse_C=rmse(b.lift(b.decode(zt, c)), data.t))


def study(pilot, root, out, cfg, device="cpu", pump=True):
    train, val, test, x, z, axis, source = load_data(pilot, root, device, pump)
    models, logs = fit_bridges(train, val, cfg)
    baselines = latent_baseline.fit(x, train.t.cpu().numpy(), train.weights.cpu().numpy(), axis)
    t = test.t.cpu().numpy()
    w = test.weights.cpu().numpy()
    direct = write_fields(out, "direct", t, w, source["cell_m"])
    result = dict(schema=1, config=asdict(cfg), device=str(device), source=source,
                  context="pump" if pump else "none", direct=stats.summary(*direct),
                  sizes=dict(train=len(x), validation=len(val.k), test=len(w)),
                  ess=float(1 / (w @ w)), training=logs, models={})
    width = bandwidth(train.t.flatten(1))
    result["output_width_C"] = width

    @torch.no_grad()
    def record(name, prediction):
        fields = write_fields(out, name, prediction, w, source["cell_m"])
        metrics = score(t, prediction, direct, fields)
        output = torch.as_tensor(prediction, device=device).flatten(1)
        loss = kernel_kl(test.t.flatten(1), output, test.weights, width, cfg.alpha)
        result["models"][name] = dict(output_kkl=max(0., float(loss)), **metrics)
        print(f"{name:10}  RMSE {metrics['rmse_C']:.5f} C  UQ {metrics['uq_score']}")

    for name, baseline in baselines.items():
        np.savez_compressed(out / f"{name}.npz", **baseline)
        record(name, latent_baseline.predict(baseline, z, ROI))
    for name, model in models.items():
        path = out / f"{name}.pt"
        model.save(path)
        # Score the exported checkpoint, using no temperature inputs.
        restored = LatentBridge.load(path, device)
        with torch.no_grad():
            pred = restored(test.k, test.context).cpu().numpy()
        record(name, pred)
        h = logs[name]["mapper"]["train_latent_width"]
        result["models"][name]["diagnostics"] = diagnostics(restored, test, h)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    return result


def predict(checkpoint, inputs, out, device):
    model = LatentBridge.load(checkpoint, device)
    with np.load(inputs, allow_pickle=False) as a:
        k = torch.as_tensor(a["permeability_m2"], device=device, dtype=torch.float64)
        weights = a["weights"]
    if tuple(k.shape[1:]) != ROI or len(model.c_mean) not in (0, 1) or model.t_shape != ROI:
        raise ValueError("Need a 5080 bridge and permeability shape (n,80,64)")
    with torch.no_grad():
        t = model(k, context(k, bool(len(model.c_mean)))).cpu().numpy()
    write_fields(out, "prediction", t, weights, 5.)
    (out / "source.json").write_text(json.dumps(dict(checkpoint=sha(checkpoint),
                                      inputs=sha(inputs)), indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    fit = modes.add_parser("fit", help="Fit on cached pilot data and compare on propagation draws")
    fit.add_argument("--pilot", type=Path, default=Path("run_output/kl_pilot"))
    fit.add_argument("--root", type=Path, default=Path("run_output/error_coupling"))
    fit.add_argument("--context", choices=("pump", "none"), default="pump")
    for key, default in asdict(Settings()).items():
        fit.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    run = modes.add_parser("predict", help="Propagate a new weighted set of permeability fields")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--inputs", type=Path, required=True)
    for parser in (fit, run):
        parser.add_argument("--out", type=Path, help="New directory for this run")
        parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
        parser.add_argument("--threads", type=int, default=1)
    args = cli.parse_args(argv)
    if args.threads < 1:
        cli.error("--threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is unavailable, choose --device cpu")
    if args.out:
        out = args.out
        out.mkdir(parents=True, exist_ok=False)
    else:
        folder = Path("run_output/latent_bridge")
        folder.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=args.action+"-", dir=folder))
    torch.set_num_threads(args.threads)
    with threadpool_limits(args.threads):
        if args.action == "fit":
            cfg = Settings(**{k: getattr(args, k) for k in asdict(Settings())})
            study(args.pilot, args.root, out, cfg, args.device, args.context == "pump")
        else:
            predict(args.checkpoint, args.inputs, out, args.device)
    print(out.resolve())


if __name__ == "__main__":
    main()
