"""Null realisations and injections.

gaussian_mocks : r = L z, draws from the full covariance (the "ordinary LCDM flows" null).
shuffle_mocks  : permute residuals within redshift bins, moving duplicate SNe as one unit
                 (the "no spatial structure" null; the original method). Survey-preserving
                 shuffles conflict with duplicate grouping; refine later if needed.
"""
import numpy as np


def gaussian_mocks(scanner, n, rng):
    """Whitened Gaussian mocks are just standard normals: L^-1 (L z) = z. Returns (Rw, R)."""
    Z = rng.standard_normal((scanner.N, n))
    return Z, scanner.L @ Z


def shuffle_mocks(resid, z, group, n, rng, n_zbins=6):
    """Permute residual GROUPS among groups in the same redshift bin.
    Duplicates of one SN share a group label and move together, with their own residuals."""
    groups = np.unique(group)
    gz = np.array([z[group == g].mean() for g in groups])
    edges = np.quantile(gz, np.linspace(0, 1, n_zbins + 1))
    gbin = np.clip(np.searchsorted(edges, gz, side='right') - 1, 0, n_zbins - 1)
    members = [np.where(group == g)[0] for g in groups]
    out = np.empty((len(resid), n))
    for k in range(n):
        r = resid.copy()
        for b in range(n_zbins):
            gi = np.where(gbin == b)[0]
            perm = rng.permutation(gi)
            # assign group-mean residual offsets: each target group receives the source group's
            # mean residual, keeping within-group differences (duplicates agree up to noise)
            for tgt, src in zip(gi, perm):
                r[members[tgt]] = resid[members[tgt]] - resid[members[tgt]].mean() + resid[members[src]].mean()
        out[:, k] = r
    return out
