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
    # count SNe within reach, in chunks
    keep = np.zeros(len(g), bool)
    for s in range(0, len(g), 20000):
        d2 = ((g[s:s + 20000, None, :] - sn_pos[None, :, :]) ** 2).sum(-1)
        keep[s:s + 20000] = (d2 < reach ** 2).sum(1) >= min_sn
    return g[keep]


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
