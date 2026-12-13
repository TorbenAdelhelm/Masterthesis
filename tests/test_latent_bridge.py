"""Numerics, paired inputs, training isolation and deployment of the 5080 bridge."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.paired_pce_5080 import conditional_kl as kl
from examples.paired_pce_5080 import latent_bridge as run
from examples.paired_pce_5080.coupling_inputs import axis_design
from subsurface_uq.surrogates.kernel_divergence import geometry, kernel_kl
from subsurface_uq.surrogates.latent_bridge import LatentBridge, Pairs, Settings, fit_bridges


def test_kkl_discrete_limit_and_autograd():
    t = torch.eye(4, dtype=torch.double)
    p = (t + .3).requires_grad_()
    w = torch.tensor([.1, .2, .3, .4], dtype=torch.double)
    assert abs(kernel_kl(t, t, w, 1.).item()) < 1.e-8
    assert kernel_kl(t, -t, w, .01).item() == pytest.approx(-np.log(.1), abs=1.e-7)
    assert torch.autograd.gradcheck(lambda z: kernel_kl(t, z, w, 1.), (p,))
    # Duplicated atoms and zero weights create repeated zero eigenvalues.
    q = torch.zeros_like(p, requires_grad=True)
    loss = kernel_kl(t, q, torch.tensor([1., 1., 1., 0.]), 1.)
    loss.backward()
    assert torch.isfinite(q.grad).all()
    with pytest.raises(ValueError):
        kernel_kl(t, t, -w, 1.)


def test_pair_geometry_differs_from_distribution_matching():
    x = torch.tensor([[0.], [.1], [1.], [2.]], dtype=torch.double)
    y = x.roll(1, dims=0)
    w = torch.ones(4)
    assert abs(kernel_kl(x, y, w, 1.).item()) < 1.e-8
    assert geometry(x, y, w)["cka"] < .95
    assert geometry(x, y, w)["matrix_divergence"] > 0
    z = torch.cat((x, x * 0), 1)
    assert geometry(x, z, w)["cka"] == pytest.approx(1.)
    assert geometry(x, x * 0, w)["cka"] is None


def toy(n, seed):
    rng = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 3, 5, generator=rng, dtype=torch.double) + .1
    w = torch.arange(1, n + 1, dtype=torch.double)
    return Pairs(x * 1.e-10, 11 + x[:, :2].square(), x[:, 0, :1], w / w.sum())


def test_fit_invariants_and_temperature_free_prediction(tmp_path):
    train, val = toy(16, 5), toy(5, 6)
    cfg = Settings(components=5, k_dim=2, t_dim=3, epochs=6, hidden=12)
    models, logs = fit_bridges(train, val, cfg)
    ae, base, reg = (models[k] for k in ("ae", "cvae", "cvae_kkl"))
    assert logs["cvae"]["mapper"]["kkl_weight"] == 0.
    assert logs["cvae_kkl"]["mapper"]["kkl_weight"] == cfg.kkl_weight
    for name in ("permeability", "temperature"):
        a, b = getattr(base, name), getattr(reg, name)
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
        assert not any(parameter.requires_grad for parameter in b.parameters())
    assert any(not torch.equal(p, q) for p, q in zip(base.mapper.parameters(), reg.mapper.parameters()))
    torch.testing.assert_close(reg.temperature.center, train.weights @ train.t.flatten(1))
    path = tmp_path / "bridge.pt"
    reg.save(path)
    restored = LatentBridge.load(path)
    pred = restored(val.k, val.context)
    assert pred.shape == val.t.shape
    torch.testing.assert_close(pred, reg(val.k, val.context))
    eps = torch.ones(len(val.k), cfg.k_dim)
    assert not torch.equal(pred, restored(val.k, val.context, noise=eps))
    with pytest.raises(ValueError):
        ae(val.k, val.context, noise=eps)
    with pytest.raises(ValueError):
        restored(-val.k, val.context)


def _cached_study(folder):
    """Small real generator with synthetic temperature labels. No model or solver files."""
    pilot, root = folder / "pilot", folder / "coupling"
    (pilot / "predictions").mkdir(parents=True)
    root.mkdir()
    gen = kl.BoundedKL.fit(np.arange(576) * 5., np.arange(544) * 5.,
                           [[1., 1.], [90., 40.]], [-10., -9.5], order=10)
    design = kl.make_design(pilot, gen, SimpleNamespace(train=10, validation=4, seed=4))
    geometry = dict(shape_rc=[576, 544], roi_rc=[80, 64], pumps_rc=[[278, 272], [298, 272]],
                    years=27.5, cell_m=5)
    spec = dict(**geometry, dimensions=[10], seed=4, manifest_sha256="wells", train=10, validation=4)
    (pilot / "study.json").write_text(json.dumps(spec))
    (pilot / "model.json").write_text(json.dumps(dict(pressure_sha256="p", files_sha256={"m": "abc"})))

    def response(x):
        return 11.4 + .4 * np.tanh(x[0]) + np.linspace(-.8, .8, 5120).reshape(80, 64)

    for split, (x, _) in design.items():
        for i, row in enumerate(x):
            k = gen.generate(row[:10]).astype(np.float32)
            np.savez(pilot / "predictions" / f"{split}-10-{i}.npz",
                     temperature_C=response(row), sha256=kl.domain.digest(k))
    x, w = gen.sample(7, np.random.SeedSequence(8).spawn(2)[1])
    coords = np.vstack([axis_design([1], 1.), np.zeros((2, 10)) + np.array([[2.], [3.]]), x[:, :10]])
    tasks = [dict(field=f"fields/{i}.npy", scenario="coupling", draw=i,
                  role="fit" if i < 3 else "validation", sha256=str(i)) for i in range(5)]
    np.savez(root / "samples.npz", coordinates=coords, validation_weights=[.5, .5], ensemble_weights=w,
             lgcnn_C=np.stack([response(z) for z in coords]),
             permeability_m2=np.stack([kl.domain.regions(gen.generate(z).astype(np.float32))["roi"]
                                       for z in coords]))
    plan = dict(**geometry, seed=8, source_manifest_sha256="wells", model_file_hashes=["abc"],
                pressure_sha256="p", generator_sha256=run.sha(pilot / "generator.npz"),
                schema=1, modes=[1], step=1., validation=2, draws=7, tasks=tasks,
                samples_sha256=run.sha(root / "samples.npz"))
    (root / "coupling.json").write_text(json.dumps(plan))
    return pilot, root


def test_cache_to_checkpoint_to_weighted_uq(tmp_path):
    pilot, root = _cached_study(tmp_path)
    out = tmp_path / "fit"
    run.main(["fit", "--pilot", str(pilot), "--root", str(root), "--epochs", "3",
              "--components", "4", "--out", str(out), "--context", "none"])
    info = json.loads((out / "metrics.json").read_text())
    assert info["sizes"] == dict(train=10, validation=4, test=7)
    assert set(info["models"]) == {"ridge", "ridge_kkl", "ae", "cvae", "cvae_kkl"}
    with np.load(root / "samples.npz") as a:
        np.savez(tmp_path / "unlabeled.npz", permeability_m2=a["permeability_m2"][5:],
                 weights=a["ensemble_weights"])
    dest = tmp_path / "predict"
    run.main(["predict", "--inputs", str(tmp_path / "unlabeled.npz"),
              "--checkpoint", str(out / "cvae_kkl.pt"), "--out", str(dest)])
    with np.load(dest / "prediction_uq.npz") as pred, np.load(out / "cvae_kkl_uq.npz") as fitted:
        for key in ("temperature_C", "weights", "q95_C", "area_m2", "probability_gt"):
            np.testing.assert_allclose(pred[key], fitted[key])
        assert pred["temperature_C"].shape == (7, 80, 64)
    with pytest.raises(FileExistsError):
        run.main(["fit", "--out", str(out)])
    np.savez(pilot / "predictions" / "train-10-0.npz", sha256="wrong")
    with pytest.raises(ValueError, match="Unmatched permeability"):
        run.load_data(pilot, root, "cpu", False)
