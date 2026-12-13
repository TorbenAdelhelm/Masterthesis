"""Two field autoencoders and a supervised map into the temperature latent space."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .kernel_divergence import bandwidth, kernel_kl


@dataclass(frozen=True)
class Settings:
    components: int = 24
    k_dim: int = 6
    t_dim: int = 8
    hidden: int = 64
    epochs: int = 300
    lr: float = .003
    beta: float = .002
    field_weight: float = 1.
    kkl_weight: float = .25
    alpha: float = .1
    seed: int = 5080

    def __post_init__(self):
        if (min(self.components, self.k_dim, self.t_dim, self.hidden, self.epochs) < 1
                or self.seed < 0 or not 0 < self.alpha < 1
                or not all(0 < v < np.inf for v in
                           (self.lr, self.beta, self.field_weight, self.kkl_weight))):
            raise ValueError("Invalid architecture or training settings")


@dataclass(frozen=True)
class Pairs:
    """K in m², temperature in °C, contexts available at prediction time."""
    k: Tensor
    t: Tensor
    context: Tensor
    weights: Tensor

    def __post_init__(self):
        for field in ("k", "t", "context", "weights"):
            value = getattr(self, field)
            object.__setattr__(self, field, value.detach().to(device=self.k.device, dtype=torch.float64))
        n = len(self.k)
        if (n < 2 or self.k.ndim != 3 or self.t.ndim != 3 or len(self.t) != n
                or self.context.ndim != 2 or len(self.context) != n
                or self.weights.shape != (n,) or (self.k <= 0).any()
                or (self.weights < 0).any() or abs(float(self.weights.sum()) - 1) > 1.e-6
                or any(not torch.isfinite(v).all() for v in
                       (self.k, self.t, self.context, self.weights))):
            raise ValueError("Need aligned finite fields, positive K and normalized weights")
        object.__setattr__(self, "weights", self.weights / self.weights.sum())


def _mlp(n, out, width):
    return nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, out))


class FieldCodec(nn.Module):
    """Weighted spatial projection followed by a conditional AE or diagonal Gaussian VAE."""

    def __init__(self, cells, context_dim, latent, cfg, variational):
        super().__init__()
        self.variational = variational
        self.register_buffer("center", torch.zeros(cells))
        self.register_buffer("basis", torch.empty(cfg.components, cells))
        self.register_buffer("scale", torch.ones(()))
        self.encoder = _mlp(cfg.components + context_dim, latent * (2 if variational else 1), cfg.hidden)
        self.decoder = _mlp(latent + context_dim, cfg.components, cfg.hidden)

    @torch.no_grad()
    def fit_basis(self, fields, weights):
        x = fields.flatten(1)
        self.center.copy_(weights @ x)
        weighted = (x - self.center) * weights.sqrt()[:, None]
        if len(self.basis) > min(weighted.shape) or weighted.norm() < 1.e-12:
            raise ValueError("Insufficient samples, cells or variance for spatial projection")
        self.scale.copy_(weighted.norm())
        _, s, axes = torch.linalg.svd(weighted, full_matrices=False)
        self.basis.copy_(axes[:len(self.basis)])
        return float(s[:len(self.basis)].square().sum() / self.scale.square())

    def project(self, fields):
        return ((fields.flatten(1) - self.center) @ self.basis.T) / self.scale

    def lift(self, scores):
        return self.center + self.scale * (scores @ self.basis)

    def encode(self, scores, context):
        params = self.encoder(torch.cat((scores, context), dim=-1))
        if not self.variational:
            return params, None
        mu, logvar = params.chunk(2, dim=-1)
        return mu, logvar.clamp(-12., 6.)

    def decode(self, z, context):
        return self.decoder(torch.cat((z, context), dim=-1))

    def loss(self, scores, context, beta, sample):
        z, lv = self.encode(scores, context)
        penalty = 0.
        if sample and lv is not None:
            penalty = .5 * beta * (z.square() + lv.exp() - lv - 1).sum(1)
            z = z + torch.randn_like(z) * (.5 * lv).exp()
        return (self.decode(z, context) - scores).square().sum(1) + penalty


class LatentBridge(nn.Module):
    """Forward uses only permeability and the supplied physical context."""

    def __init__(self, k_shape, t_shape, context_dim, cfg, variational):
        super().__init__()
        self.cfg = cfg
        self.k_shape, self.t_shape = tuple(k_shape), tuple(t_shape)
        self.variational = variational
        self.register_buffer("c_mean", torch.zeros(context_dim))
        self.register_buffer("c_scale", torch.ones(context_dim))
        self.permeability = FieldCodec(int(np.prod(k_shape)), context_dim, cfg.k_dim, cfg, variational)
        self.temperature = FieldCodec(int(np.prod(t_shape)), context_dim, cfg.t_dim, cfg, variational)
        self.mapper = _mlp(cfg.k_dim, cfg.t_dim, cfg.hidden)
        self.double()

    def context(self, c):
        return (c - self.c_mean) / self.c_scale

    def forward(self, k, context, *, noise=None):
        """Posterior mean codes by default. Optional standard-normal encoder noise."""
        if (tuple(k.shape[1:]) != self.k_shape or context.shape != (len(k), len(self.c_mean))
                or (k <= 0).any() or not torch.isfinite(k).all() or not torch.isfinite(context).all()):
            raise ValueError("Invalid permeability or context")
        c = self.context(context.double())
        z, lv = self.permeability.encode(self.permeability.project(k.double().log10()), c)
        if noise is not None:
            if lv is None or noise.shape != z.shape or not torch.isfinite(noise).all():
                raise ValueError("Need one finite noise vector per variational input")
            z = z + (.5 * lv).exp() * noise
        scores = self.temperature.decode(self.mapper(z), c)
        return self.temperature.lift(scores).reshape(len(k), *self.t_shape)

    def save(self, path: Path):
        torch.save(dict(schema=1, config=asdict(self.cfg), k_shape=self.k_shape, t_shape=self.t_shape,
                        context_dim=len(self.c_mean), variational=self.variational,
                        state=self.state_dict()), path)

    @classmethod
    def load(cls, path: Path, device="cpu"):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["schema"] != 1:
            raise ValueError("Unsupported bridge checkpoint")
        model = cls(data["k_shape"], data["t_shape"], data["context_dim"],
                    Settings(**data["config"]), data["variational"])
        model.load_state_dict(data["state"])
        return model.to(device).eval()


def _optimize(module, cfg, objective, validation):
    """Full-batch training. Select the epoch on validation reconstruction or prediction."""
    optimizer = torch.optim.AdamW(module.parameters(), lr=cfg.lr, weight_decay=1.e-4)
    best = float("inf")
    for step in range(1, cfg.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step % 10 == 0 or step == cfg.epochs:
            with torch.no_grad():
                score = float(validation())
            if not np.isfinite(score):
                raise ValueError("Nonfinite validation loss")
            if score < best:
                best, epoch, state = score, step, deepcopy(module.state_dict())
    module.load_state_dict(state)
    return dict(epoch=epoch, validation_loss=best)


def _codes(model, data):
    c = model.context(data.context)
    a, b = model.permeability, model.temperature
    kt, tt = a.project(data.k.log10()), b.project(data.t)
    return a.encode(kt, c)[0], b.encode(tt, c)[0], tt, c


def _fit_pair(train, valid, cfg, variational):
    model = LatentBridge(train.k.shape[1:], train.t.shape[1:], train.context.shape[1],
                         cfg, variational).to(train.k.device)
    w = train.weights
    model.c_mean.copy_(w @ train.context)
    model.c_scale.copy_((w @ (train.context - model.c_mean).square()).sqrt().clamp_min(1.e-10))
    log = {}
    for key, codec, a, b in (
        ("log10_k", model.permeability, train.k.log10(), valid.k.log10()),
        ("temperature", model.temperature, train.t, valid.t),
    ):
        fraction = codec.fit_basis(a, w)
        x, y = codec.project(a), codec.project(b)
        ct, cv = model.context(train.context), model.context(valid.context)
        info = _optimize(codec, cfg, lambda: w @ codec.loss(x, ct, cfg.beta, True),
                         lambda: valid.weights @ codec.loss(y, cv, cfg.beta, False))
        log[key] = dict(retained_energy=fraction, **info)
        codec.requires_grad_(False)
    return model, log


def _fit_mapper(model, train, valid, penalty):
    # Both targets are detached. Decoder parameters stay frozen but its Jacobian
    # must propagate the physical reconstruction error back to the mapper.
    cfg = model.cfg
    with torch.no_grad():
        zk, zt, scores, context = _codes(model, train)
        vk, _, vs, vc = _codes(model, valid)
        width = bandwidth(zt)
        variance = train.weights @ (zt - train.weights @ zt).square().sum(1)
        if variance < 1.e-12:
            raise ValueError("Collapsed temperature encoder")
        # A distant random offset can put every cross-kernel entry below machine
        # precision. Start both mapper variants at the same target centroid.
        model.mapper[-1].bias.add_(train.weights @ (zt - model.mapper(zk)))

    def objective():
        mapped = model.mapper(zk)
        decoded = model.temperature.decode(mapped, context)
        latent = (mapped - zt).square().sum(1) / variance
        # The omitted orthogonal residual is constant in the mapper parameters.
        field = (decoded - scores).square().sum(1)
        loss = train.weights @ (latent + cfg.field_weight * field)
        if penalty:
            loss = loss + penalty * kernel_kl(zt, mapped, train.weights, width, cfg.alpha)
        return loss

    def validation():
        y = model.temperature.decode(model.mapper(vk), vc)
        return valid.weights @ (y - vs).square().sum(1)

    info = _optimize(model.mapper, cfg, objective, validation)
    return dict(kkl_weight=penalty, train_latent_width=width, **info)


def fit_bridges(train: Pairs, valid: Pairs, cfg: Settings):
    """Fit the three neural ablations. The CVAE runs share initial states and frozen codecs."""
    if any(a.shape[1:] != b.shape[1:] for a, b in
           ((train.k, valid.k), (train.t, valid.t), (train.context, valid.context))):
        raise ValueError("Training and validation shapes differ")
    models, logs = {}, {}
    for variational in (False, True):
        torch.manual_seed(cfg.seed)
        pair, enc = _fit_pair(train, valid, cfg, variational)
        for name, penalty in ([("cvae", 0.), ("cvae_kkl", cfg.kkl_weight)]
                              if variational else [("ae", 0.)]):
            model = deepcopy(pair)
            logs[name] = dict(encoders=enc, mapper=_fit_mapper(model, train, valid, penalty))
            models[name] = model.eval()
    return models, logs
