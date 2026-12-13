"""Weighted Gaussian-kernel comparisons for paired representations.

The empirical KKL uses the pooled Gram matrix (Chazal, Korba & Bach,
NeurIPS 2024, eqs. 2 and 7). The two within-domain Gram matrices alone
support similarity comparisons, not distributional KKL.
"""
from __future__ import annotations

import torch
from torch import Tensor


def _weights(weights: Tensor, n: int) -> Tensor:
    w = weights.double()
    if (w.shape != (n,) or not torch.isfinite(w).all() or (w < 0).any()
            or not torch.isfinite(w.sum()) or w.sum() <= 0):
        raise ValueError("Expected finite nonnegative weights with positive mass")
    return w / w.sum()


def bandwidth(x: Tensor) -> float:
    """Median off-diagonal distance. Use a fixed scale for a constant representation."""
    d = torch.pdist(x.detach().double())
    if not d.numel() or not torch.isfinite(d).all():
        raise ValueError("Need at least two finite observations")
    h = float(torch.quantile(d, .5))
    return h or float(d.max()) or 1.


def gram(x: Tensor, h: float) -> Tensor:
    if x.ndim != 2 or not torch.isfinite(x).all() or not 0 < h < float("inf"):
        raise ValueError("Expected a finite sample matrix and positive kernel width")
    v = (x.double() - x[0].double()) / h
    r = v.square().sum(1)
    return torch.exp(-(r[:, None] + r[None, :] - 2 * (v @ v.T)).clamp_min(0))


class _ReferenceTrace(torch.autograd.Function):
    """tr(D f(G)) with D selecting reference rows and f(t)=t log t.

    Use the divided difference of f instead of differentiating eigenvectors.
    The latter is singular for repeated eigenvalues, common for paired data.
    """

    @staticmethod
    def forward(ctx, g, n, alpha):
        d, u = torch.linalg.eigh(g)
        d = d.clamp_min(0) + 1.e-12
        selector = u[:n].T @ u[:n] / alpha
        f = d * d.log()
        ctx.save_for_backward(d, u, selector, f)
        return selector.diag() @ f

    @staticmethod
    def backward(ctx, grad):
        d, u, selector, f = ctx.saved_tensors
        diff = d[:, None] - d[None, :]
        mid = (d[:, None] + d[None, :]) / 2
        close = diff.abs() <= 1.e-6 * mid
        quotient = (f[:, None] - f[None, :]) / diff.masked_fill(close, 1)
        slope = torch.where(close, mid.log() + 1, quotient)
        return grad * (u @ (selector * slope) @ u.T), None, None


def kernel_kl(reference: Tensor, prediction: Tensor, weights: Tensor,
              width: float, alpha: float = .1) -> Tensor:
    """Directed regularized KKL for two clouds in one space, with common row masses."""
    if reference.shape != prediction.shape or reference.ndim != 2 or not 0 < alpha < 1:
        raise ValueError("Require matching sample shapes and 0 < alpha < 1")
    n = len(reference)
    w = _weights(weights, n)
    k = gram(torch.cat((reference, prediction)), width)
    s = torch.cat((alpha * w, (1 - alpha) * w)).sqrt()
    g = k * s[:, None] * s[None, :]
    d = torch.linalg.eigvalsh(g[:n, :n] / alpha).clamp_min(0) + 1.e-12
    return d @ d.log() - _ReferenceTrace.apply(g, n, alpha)


@torch.no_grad()
def geometry(x: Tensor, y: Tensor, weights: Tensor, alpha: float = .1) -> dict:
    """Weighted centered alignment and relative entropy on common sample indices."""
    if len(x) != len(y) or not 0 < alpha < 1:
        raise ValueError("Need paired samples and 0 < alpha < 1")
    w = _weights(weights, len(x))
    root = w.sqrt()
    mass = root[:, None] * root[None, :]

    def matrices(z):
        k = gram(z, bandwidth(z))
        m = k @ w
        return mass * k, mass * (k - m[:, None] - m[None, :] + w @ m)

    a, ac = matrices(x)
    b, bc = matrices(y)
    scale = ac.norm() * bc.norm()
    cka = float((ac * bc).sum() / scale) if scale > 1.e-14 else None
    d = torch.linalg.eigvalsh(a).clamp_min(1.e-14)
    v, u = torch.linalg.eigh(alpha * a + (1 - alpha) * b)
    relative = d @ d.log() - ((a @ u) * u).sum(0) @ v.clamp_min(1.e-14).log()
    return dict(cka=cka, matrix_divergence=max(0., float(relative)))
