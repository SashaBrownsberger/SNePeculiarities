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


def detection_probability(A, sigma_A, dchi2_threshold):
    """Approximate probability that a structure of amplitude A (local uncertainty sigma_A)
    exceeds the GLOBAL threshold at its own template: the measured amplitude is
    ~ N(A, sigma_A), and detection needs |A_hat| / sigma_A > sqrt(threshold)."""
    from scipy.stats import norm
    s = np.abs(A) / sigma_A
    t = np.sqrt(dchi2_threshold)
    return norm.cdf(s - t) + norm.cdf(-s - t)


def amplitude_for_probability(p, sigma_A, dchi2_threshold):
    """|A| needed for detection probability p (ignoring the negligible opposite-sign tail)."""
    from scipy.stats import norm
    return (np.sqrt(dchi2_threshold) + norm.ppf(p)) * sigma_A


def full_scan(scanner, make_templates_by_scale, grids, Rw, chunk=4000):
    """Scan whitened residual sets Rw (N, K) over every scale and centre.

    make_templates_by_scale: dict key -> f(centres) -> (m, N) templates
    grids:                   dict key -> (M, 3) centres (if a key is absent, its R = key[0] is used)
    key: a scale R, or a tuple (R, label, ...) for a template bank (e.g. nonlinear (R, A_bank)).
    Returns dict with, per column: best dchi2, its R, bank key index, centre, fitted amplitude;
    plus the max dchi2 per key.
    """
    K = Rw.shape[1]
    out = dict(dchi2=np.full(K, -np.inf), R=np.zeros(K), key=np.full(K, -1), center=np.zeros((K, 3)),
               A=np.zeros(K), max_by_scale={}, keys=list(make_templates_by_scale))
    for ki, (key, make) in enumerate(make_templates_by_scale.items()):
        R = key[0] if isinstance(key, tuple) else key
        g = grids[key] if key in grids else grids[R]
        best_d = np.full(K, -np.inf)
        best_j = np.zeros(K, int)
        best_A = np.zeros(K)
        for s in range(0, len(g), chunk):
            Tw = scanner.whiten(make(g[s:s + chunk]).T)            # (N, m)
            b = np.maximum((Tw ** 2).sum(0), 1e-300)     # zero templates -> dchi2 = 0
            a = Tw.T @ Rw                                          # (m, K)
            d = a ** 2 / b[:, None]
            j = d.argmax(0)
            dj = d[j, np.arange(K)]
            upd = dj > best_d
            best_d[upd] = dj[upd]
            best_j[upd] = s + j[upd]
            best_A[upd] = (a[j, np.arange(K)] / b[j])[upd]
        out['max_by_scale'][key] = best_d
        upd = best_d > out['dchi2']
        out['dchi2'][upd] = best_d[upd]
        out['R'][upd] = R
        out['key'][upd] = ki
        out['center'][upd] = g[best_j[upd]]
        out['A'][upd] = best_A[upd]
    return out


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
