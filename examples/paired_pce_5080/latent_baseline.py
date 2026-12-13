"""Reproduce the 80-run KL kernel ridge comparison with its original fixed settings."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist, squareform
import torch

from subsurface_uq.surrogates.kernel_divergence import kernel_kl


def _inputs(x, axis):
    return np.column_stack((x @ axis, .02 * x))


def fit(x, fields, w, axis):
    """Weighted Gaussian ridge, then output KKL in the full training response span."""
    centers = _inputs(x, axis)
    kernel = np.exp(-squareform(pdist(centers, "sqeuclidean")) / .5**2)
    d, u = np.linalg.eigh(kernel)
    keep = d > d.max() * 1.e-12
    d, u = d[keep], u[:, keep]
    basis = np.column_stack((np.ones(len(w)), u * np.sqrt(d)))
    penalty = np.diag(np.r_[0., np.full(len(d), .001)])
    root = np.linalg.cholesky((basis.T * w) @ basis + penalty)
    # Whiten the quadratic objective. A squared parameter step then equals
    # the increase in penalized least squares from the ridge optimum.
    b = solve_triangular(root, basis.T, lower=True).T
    y = fields.reshape(len(w), -1).astype(float)
    mean = w @ y
    left, s, right = np.linalg.svd(y - mean, full_matrices=False)
    scores = left * s
    initial = (b.T * w) @ scores
    energy = w @ np.sum(scores**2, axis=1)
    h = float(np.median(pdist(scores)))
    if h <= 0 or energy <= 0:
        raise ValueError("Degenerate temperature training fields")

    def objective(step):
        p = torch.tensor(b @ (initial + step.reshape(initial.shape)), requires_grad=True)
        loss = kernel_kl(torch.from_numpy(scores), p, torch.from_numpy(w), h)
        loss.backward()
        grad = 2 * step / energy + (b.T @ p.grad.numpy()).ravel()
        return step @ step / energy + loss.item(), grad

    result = minimize(objective, np.zeros(initial.size), method="L-BFGS-B", jac=True,
                      options=dict(maxiter=1200, ftol=1.e-11, gtol=1.e-7, maxls=40))
    if not result.success:
        raise RuntimeError(f"Kernel baseline failed to converge: {result.message}")

    def export(coef):
        theta = solve_triangular(root.T, coef @ right)
        return dict(axis=axis, centers=centers, bias=mean + theta[0],
                    dual=(u / np.sqrt(d)) @ theta[1:])

    return {"ridge": export(initial), "ridge_kkl": export(initial + result.x.reshape(initial.shape))}


def predict(model, x, shape):
    inputs = _inputs(x, model["axis"])
    kernel = np.exp(-cdist(inputs, model["centers"], "sqeuclidean") / .5**2)
    return (model["bias"] + kernel @ model["dual"]).reshape(len(x), *shape)
