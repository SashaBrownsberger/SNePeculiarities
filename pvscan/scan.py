"""Analytic-amplitude template scan.

For residuals r, covariance C and a template t (delta-mu per unit amplitude):
    b      = t^T C^-1 t          sigma_A = b^-1/2   (depends only on geometry and errors)
    a      = t^T C^-1 r
    A_best = a / b               dchi2   = a^2 / b
Whitening with the Cholesky factor L (C = L L^T) turns every operation into
dot products, so many residual sets (mocks, shuffles) are one matrix product.
"""
import numpy as np
from scipy import linalg


class Scanner:
    def __init__(self, C):
        self.L = linalg.cholesky(C, lower=True)
        self.N = C.shape[0]

    def whiten(self, X):
        """L^-1 X for X of shape (N,) or (N, K)."""
        return linalg.solve_triangular(self.L, X, lower=True)

    def scan(self, T, R=None, Rw=None):
        """T: (M, N) templates. R: (N,) or (N, K) residual sets (or pre-whitened Rw).
        Returns sigma_A (M,), A_best (M, K), dchi2 (M, K)."""
        Tw = self.whiten(T.T)                  # (N, M)
        b = (Tw ** 2).sum(0)
        sigma_A = 1.0 / np.sqrt(b)
        if R is None and Rw is None:
            return sigma_A, None, None
        if Rw is None:
            Rw = self.whiten(R if R.ndim == 2 else R[:, None])
        a = Tw.T @ Rw                          # (M, K)
        return sigma_A, a / b[:, None], a ** 2 / b[:, None]


def scan_in_chunks(scanner, make_templates, centers, R=None, Rw=None, chunk=2000):
    """Run a scan over many centres without building all templates at once.
    make_templates(centers_chunk) -> (m, N). Returns concatenated sigma_A, A_best, dchi2."""
    if Rw is None and R is not None:
        Rw = scanner.whiten(R if R.ndim == 2 else R[:, None])
    out_s, out_A, out_d = [], [], []
    for s in range(0, len(centers), chunk):
        T = make_templates(centers[s:s + chunk])
        sA, A, d = scanner.scan(T, Rw=Rw) if Rw is not None else scanner.scan(T)
        out_s.append(sA)
        if A is not None:
            out_A.append(A)
            out_d.append(d)
    sA = np.concatenate(out_s)
    if not out_A:
        return sA, None, None
    return sA, np.concatenate(out_A), np.concatenate(out_d)
