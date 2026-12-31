"""Do the permeability fields of a prior look like the fields LGCNN 5080 was trained on? (no LGCNN needed)

    python examples/qrf_5080/prior_support_check.py --training-data PATH/dataset_giant_100hp_varyK \
        --prior configs/priors/thesis_5080.yaml configs/priors/training_5080.yaml --out run_output/prior_support

5080 was trained on 256 x 256 patches of one field (RUN_1); RUN_2 was used for validation and RUN_4
for testing. Every patch is reduced to eight numbers (``FEATURES``). Its distance to the training
field is the Mahalanobis distance to the RUN_1 patches. New fields from the generator of the
training data (Perlin noise, ``subsurface_uq.sampling.perlin``) set the limit: 5 % of their
patches lie beyond it. A prior inside the training distribution should therefore also have
about 5 % of its patches beyond the limit. The interval resamples whole fields.

Needs the extras ``perlin`` and h5py. Writes ``prior_support.json`` and ``prior_support.png``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from subsurface_uq.sampling.perlin import (RELEASE25_PERLIN_DOMAIN_SIZE_M, RELEASE25_PERLIN_FREQUENCY,
                                           RELEASE25_PERLIN_K_MAX, RELEASE25_PERLIN_K_MIN,
                                           historical_perlin_v2_field)
from subsurface_uq.sampling.prior import PermeabilityPrior

CELL, NATIVE, BOX, SHAPE = 5.0, (2560, 2560), 256, (576, 544)
FEATURES = ("mean log10 k", "SD log10 k", "min log10 k", "max log10 k", "log10 of mean k",
            "mean gradient (per km)", "SD of 320 m block means", "SD of 80 m Laplacian")


def features(p):
    blocks = p.reshape(4, BOX // 4, 4, BOX // 4).mean((1, 3))
    slope = np.hypot(*np.gradient(p[::4, ::4], 4 * CELL)).mean() * 1e3
    q = p[::16, ::16]
    laplacian = q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2] - 4 * q[1:-1, 1:-1]
    return [p.mean(), p.std(), p.min(), p.max(), np.log10(np.mean(10.0 ** p)), slope, blocks.std(), laplacian.std()]


def patches(field, stride):
    rows, cols = (range(0, n - BOX + 1, stride) for n in field.shape)
    return np.array([features(field[r:r + BOX, c:c + BOX]) for r in rows for c in cols])


def read_run(root, run):
    with h5py.File(root / run / "interim_permeability_field.h5", "r") as f:
        return np.log10(f["Permeability"][:].reshape(NATIVE))


def perlin_field(seed):
    offset = np.random.RandomState(seed).rand(3) * 4242.0
    return np.log10(historical_perlin_v2_field(
        shape=NATIVE, domain_size_m=RELEASE25_PERLIN_DOMAIN_SIZE_M, k_min=RELEASE25_PERLIN_K_MIN,
        k_max=RELEASE25_PERLIN_K_MAX, frequency=RELEASE25_PERLIN_FREQUENCY, offset=offset))


def autocorrelation(field, lags):
    z = (field - field.mean()) / field.std()
    return [1.0] + [0.5 * float(np.mean(z[h:] * z[:-h]) + np.mean(z[:, h:] * z[:, :-h])) for h in lags[1:]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--training-data", type=Path, required=True, help="Folder with RUN_1, RUN_2 and RUN_4 of DaRUS-5080")
    p.add_argument("--prior", type=Path, nargs="+", required=True, help="Prior YAML files, see configs/priors/")
    p.add_argument("--fields", type=int, default=100, help="Fields per prior")
    p.add_argument("--perlin-fields", type=int, default=4, help="New generator fields that set the 95 %% limit")
    p.add_argument("--out", type=Path, default=Path("run_output/prior_support"))
    args = p.parse_args(argv)

    runs = {name: read_run(args.training_data, name) for name in ("RUN_1", "RUN_2", "RUN_4")}
    train = patches(runs["RUN_1"], 64)
    centre, precision = train.mean(0), np.linalg.inv(np.cov(train.T))

    def distance(f):
        return np.sqrt(np.einsum("ij,jk,ik->i", f - centre, precision, f - centre))

    limit = float(np.quantile(np.concatenate([distance(patches(perlin_field(9000 + s), 128))
                                              for s in range(args.perlin_fields)]), 0.95))
    groups = {f"{r} (held out)": [patches(runs[r], 128)] for r in ("RUN_2", "RUN_4")}
    priors = {path.stem: PermeabilityPrior.from_yaml(path) for path in args.prior}
    for name, prior in priors.items():
        draw = prior.latent_sampler(SHAPE, CELL)
        groups[name] = [patches(np.log10(prior.to_permeability(draw(1000 + i))), 288) for i in range(args.fields)]
    rng, report = np.random.default_rng(0), {"limit": limit, "features": FEATURES, "groups": {}}
    for name, fields in groups.items():
        share = np.array([np.mean(distance(f) > limit) for f in fields])
        entry = {"n_fields": len(fields), "share_beyond_limit": float(share.mean()),
                 "feature_mean": np.concatenate(fields).mean(0).tolist(),
                 "feature_sd": np.concatenate(fields).std(0).tolist()}
        if len(fields) > 1:
            boot = rng.choice(share, (2000, len(share))).mean(1)
            entry["interval_95"] = np.quantile(boot, [0.025, 0.975]).tolist()
        report["groups"][name] = entry
        print(f"{name:28s} {100 * entry['share_beyond_limit']:5.1f} % of patches beyond the 95 % limit", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lags = np.arange(0, 241, 6)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    measured = np.mean([autocorrelation(f, lags) for f in runs.values()], axis=0)
    axes[0].plot(lags * CELL, measured, "k", lw=2.5, label="5080 data")
    axes[1].hist(train[:, 0], bins=25, density=True, color="0.75", label="RUN_1 (training)")
    axes[2].bar(range(len(groups)), [100 * g["share_beyond_limit"] for g in report["groups"].values()],
                color=["0.6"] * 2 + [f"C{i}" for i in range(len(priors))])
    axes[2].axhline(5, color="k", ls="--", lw=1)
    axes[2].set_xticks(range(len(groups)), [g.replace(" (", "\n(") for g in groups], fontsize=7)
    for i, (name, prior) in enumerate(priors.items()):
        axes[0].plot(lags * CELL, prior.correlation(lags * CELL, 0.0), color=f"C{i}", label=name)
        axes[1].hist(np.concatenate(groups[name])[:, 0], bins=25, density=True, histtype="step", lw=2, color=f"C{i}",
                     label=name)
    axes[0].axhline(0, color="0.5", lw=0.6)
    axes[0].set(xlabel="distance [m]", ylabel="correlation of log10 k", title="Spatial correlation")
    axes[1].set(xlabel="mean log10 k of a 1.28 km patch", ylabel="density", title="Patch means")
    axes[2].set(ylabel="patches beyond the limit [%]", title="Distance to the training patches")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "prior_support.png", dpi=180)
    (args.out / "prior_support.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("Written to", args.out)


if __name__ == "__main__":
    main()
