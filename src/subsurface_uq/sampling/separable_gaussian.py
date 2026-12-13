"""Native Gaussian covariance factors for long, grid-aligned spatial length scales."""
from __future__ import annotations

import numpy as np


def gaussian_factor(n, spacing, length, tolerance):
    """Pivoted Cholesky with a uniform residual-diagonal bound on all grid cells."""
    return gaussian_factor_at(np.arange(n)*spacing, length, tolerance)


def gaussian_factor_at(coord, length, tolerance):
    """Include irregular exterior well coordinates without extending the entire grid."""
    coord = np.asarray(coord, dtype=float)
    if (coord.ndim != 1 or not coord.size or not np.isfinite(coord).all()
            or not 0 < length < np.inf or not 0 < tolerance < 1):
        raise ValueError("Expected finite coordinates, positive length and tolerance in (0,1)")
    n = len(coord)
    diag=np.ones(n)
    columns=[]
    for _ in range(n):
        j=int(np.argmax(diag))
        if diag[j]<=tolerance:
            break
        column=np.exp(-.5*((coord-coord[j])/length)**2)
        if columns:
            prior=np.column_stack(columns)
            column-=prior@prior[j]
        column/=np.sqrt(diag[j])
        columns.append(column)
        diag-=column**2
        diag[j]=0.
    factor=np.column_stack(columns)
    # Check every native lag/cell pair independently of the stopping criterion.
    worst=0.
    for i in range(0,n,128):
        target=np.exp(-.5*((coord[i:i+128,None]-coord[None,:])/length)**2)
        worst=max(worst,float(np.max(abs(target-factor[i:i+128]@factor.T))))
    if worst>2*tolerance:
        raise ArithmeticError("Native Gaussian covariance error exceeded tolerance")
    return factor,worst


class SeparableGaussianSampler:
    def __init__(self,spec,shape,*,cell_size_m,workers):
        if spec.family!="gaussian" or spec.sigma_R!=1. or (spec.angle_deg!=0. and spec.ell_row_m!=spec.ell_col_m):
            raise ValueError("A unit, separable Gaussian kernel is required")
        self.r,er=gaussian_factor(shape[0],cell_size_m,spec.ell_row_m,1e-12)
        self.c,ec=gaussian_factor(shape[1],cell_size_m,spec.ell_col_m,1e-12)
        self.metadata=dict(backend="native separable Gaussian / pivoted Cholesky",
                           spec=spec.metadata(),native_shape=list(shape),ranks=[self.r.shape[1],self.c.shape[1]],
                           full_grid_max_covariance_error_bound=er+ec+er*ec)

    def sample_residual(self,seed):
        noise=np.random.default_rng(seed).standard_normal((self.r.shape[1],self.c.shape[1]))
        return (self.r@noise)@self.c.T
