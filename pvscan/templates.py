"""Predicted delta-mu patterns (per unit amplitude) for trial structures.

LINEAR templates: SN positions come from their observed redshifts and delta-mu is linear
in v. This is fine for FINDING and RANKING candidates. The self-consistent-position
treatment (design G1) belongs in the full candidate fit (TODO).
"""
import numpy as np

from .cosmology import C_KMS
from .profiles import radial_velocity_per_amp, EXTENT


def center_grid(sn_pos, R, spacing=None, min_sn=3, cosmo=None, profile='exp_void', chi_max=None):
    """Cartesian grid of trial centres (comoving, Mpc) where at least min_sn SNe lie
    within EXTENT*R (i.e. where a structure could produce any signal)."""
    spacing = spacing or R / 2.0
    reach = EXTENT[profile] * R if np.isfinite(EXTENT[profile]) else 3.0 * R
    lo = sn_pos.min(0) - reach
    hi = sn_pos.max(0) + reach
    axes = [np.arange(l, h + spacing, spacing) for l, h in zip(lo, hi)]
    g = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    if chi_max is not None:
        g = g[np.linalg.norm(g, axis=1) < chi_max]
    # keep centres whose min_sn-th nearest SN lies within reach (KD-tree; brute force was O(grid x SN))
    from scipy.spatial import cKDTree
    dk, _ = cKDTree(sn_pos).query(g, k=min_sn, distance_upper_bound=reach, workers=-1)
    dk = dk if dk.ndim == 1 else dk[:, -1]
    return g[np.isfinite(dk)]


def mu_templates(centers, R, sn_pos, sn_nhat, sn_z, cosmo, profile='exp_void'):
    """(M, N) delta-mu per unit amplitude for M trial centres and N SNe."""
    centers = np.atleast_2d(centers)
    z_c = cosmo.z_of_chi(np.linalg.norm(centers, axis=1))
    d = sn_pos[None, :, :] - centers[:, None, :]
    x = np.linalg.norm(d, axis=-1)
    xs = np.maximum(x, 1e-9)
    vr = radial_velocity_per_amp(x, R, z_c[:, None], cosmo, profile)
    u = vr * (d * sn_nhat[None, :, :]).sum(-1) / xs           # LOS component, km/s
    kappa = cosmo.dmu_dzpec(sn_z) / C_KMS
    return u * kappa[None, :]


def mean_enclosed_overdensity(centers, R, sn_pos, amp, profile='exp_void'):
    """dbar(<x) at each SN for given amplitude(s): the linearity diagnostic (design G2)."""
    from .profiles import PROFILES
    x = np.linalg.norm(sn_pos[None, :, :] - np.atleast_2d(centers)[:, None, :], axis=-1)
    return np.atleast_1d(amp)[:, None] * PROFILES[profile](x, R)



def exact_templates(centers, R, A, sn_z, sn_nhat, cosmo, profile='exp_void', dynamics=None,
                    n_iter=60, damp=0.7, tol=1e-10, margin=50.0, sn_tree=None):
    """Batched EXACT signals (not per unit A) for many centres at fixed (R, A):
    self-consistent cosmological redshifts (design G1) and exact delta-mu, with linear
    (dynamics=None) or nonlinear (SphericalCollapse) velocities. Same physics as
    injection.exact_signal, vectorised over (centre, SN) PAIRS within EXTENT*R + margin
    (margin [Mpc] bounds the real-vs-apparent displacement, ~v/H; all other SNe have no signal).

    Solving: damped fixed-point iteration; pairs that do not converge (multi-valued region
    inside turnaround) are solved on a line-of-sight grid, taking the root nearest the
    observed-redshift position (a fixed convention: which of several true positions an SN
    occupies is not knowable from its redshift).
    chi(z_cos) uses a 2nd-order Taylor expansion about z_obs (relative error ~1e-6).
    Returns (dmu (m, N), n_multi (m,): number of SNe per centre with more than one solution).
    """
    from scipy.spatial import cKDTree
    from .profiles import PROFILES
    centers = np.atleast_2d(np.asarray(centers, dtype=float))
    m, N = len(centers), len(sn_z)
    z_all = np.asarray(sn_z, dtype=float)
    chi_all = cosmo.chi(z_all)
    if sn_tree is None:
        sn_tree = cKDTree(chi_all[:, None] * sn_nhat)
    reach = (EXTENT[profile] if np.isfinite(EXTENT[profile]) else 3.0) * R + margin
    lists = sn_tree.query_ball_point(centers, reach, workers=-1)
    lens = np.array([len(l) for l in lists])
    out = np.zeros((m, N))
    n_multi = np.zeros(m, int)
    if lens.sum() == 0:
        return out, n_multi
    ci = np.repeat(np.arange(m), lens)
    si = np.concatenate([np.asarray(l, int) for l in lists])

    zc = cosmo.z_of_chi(np.linalg.norm(centers, axis=1))
    pre = (cosmo.H(zc) / (1.0 + zc))[ci]
    fz = cosmo.f(zc)[ci]
    zcp = zc[ci]
    z_obs = z_all[si]
    chi0 = chi_all[si]
    chi1 = C_KMS / cosmo.H(z_obs)
    chi2 = -chi1 * 1.5 * cosmo.Om * (1.0 + z_obs) ** 2 / cosmo.E(z_obs) ** 2
    cp = (centers[ci] * sn_nhat[si]).sum(1)
    c2 = (centers[ci] ** 2).sum(1)
    shape = PROFILES[profile]

    def zpec_at(chi, idx):
        x = np.sqrt(np.maximum(chi ** 2 - 2 * chi * cp[idx] + c2[idx], 1e-18))
        mu_ = (chi - cp[idx]) / x
        dbar = A * shape(x, R)
        g = -fz[idx] / 3.0 * dbar if dynamics is None else dynamics.g(dbar, zcp[idx])
        return g * pre[idx] * x * mu_ / C_KMS

    allp = np.arange(len(si))
    z_cos = z_obs.copy()
    step = np.zeros_like(z_cos)
    for _ in range(n_iter):
        dz = z_cos - z_obs
        chi = chi0 + chi1 * dz + 0.5 * chi2 * dz ** 2
        step = (1.0 + z_obs) / (1.0 + zpec_at(chi, allp)) - 1.0 - z_cos
        z_cos += damp * step
        if np.abs(step).max() < tol:
            break
    bad = np.where(np.abs(step) > 1e-8)[0]
    if len(bad):
        # grid in true comoving distance along the sightline; root of F(chi) = 0 nearest chi_obs
        offs = np.linspace(-margin, margin, 801)
        chig = chi0[bad, None] + offs[None, :]
        zg = cosmo.z_of_chi(np.maximum(chig, 1e-3))
        idx = np.broadcast_to(bad[:, None], chig.shape)
        F = (1.0 + zg) * (1.0 + zpec_at(chig, idx)) - (1.0 + z_obs[bad, None])
        sc = np.signbit(F[:, :-1]) != np.signbit(F[:, 1:])
        nroots = sc.sum(1)
        cand = np.where(sc, np.abs(offs[None, :-1]), np.inf)
        k = cand.argmin(1)
        r = np.arange(len(bad))
        t = F[r, k] / (F[r, k] - F[r, k + 1])
        z_root = zg[r, k] + t * (zg[r, k + 1] - zg[r, k])
        z_cos[bad] = np.where(nroots > 0, z_root, z_cos[bad])
        np.add.at(n_multi, ci[bad], nroots > 1)
    # an SN cannot sit at or behind the observer: clamp, and use the exact chi(z) for the output
    z_cos = np.maximum(z_cos, 1e-4)
    z_pec = (1.0 + z_obs) / (1.0 + z_cos) - 1.0
    dmu = 5.0 * np.log10((1.0 + z_pec) * cosmo.chi(z_cos) / chi0)
    out[ci, si] = np.where(np.isfinite(dmu), dmu, 0.0)
    return out, n_multi
