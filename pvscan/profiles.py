"""Spherical density profiles, in linear theory.

Each profile gives the MEAN ENCLOSED overdensity per unit amplitude, dbar(<x)/A, as a
function of comoving distance x from the centre, for scale radius R. The amplitude A is
the central density contrast and enters LINEARLY, which is what makes the analytic scan
possible. Linear-theory radial velocity (comoving x, km/s):

    v_r(x) = -(1/3) f(z_c) a(z_c) H(z_c) dbar(<x) x

(equivalently -a H f dM / (4 pi rho_m,com x^2)).

Profiles
  exp_void    delta(x) = A (1 - 2x^2/3R^2) exp(-x^2/R^2); dbar = A exp(-x^2/R^2).
              Compensated (net mass -> 0). A < 0: void with ridge; A > 0: overdensity with trough.
  comp_tophat delta = A for x < R; shell R < x < 2R with delta = -A/7 (exact compensation);
              0 beyond. A cross-check with a different shape.
  tophat      uniform, UNCOMPENSATED (dbar = A R^3/x^3 outside). Test case only.

TODO (design notes G3): Hamaus-Sutter-Wandelt (2014) void profile, once its form and
coefficients have been checked against the paper.
"""
import numpy as np


def dbar_exp_void(x, R):
    return np.exp(-(x / R) ** 2)


def dbar_comp_tophat(x, R):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    shell = (x >= R) & (x < 2 * R)
    out[shell] = (R ** 3 - (x[shell] ** 3 - R ** 3) / 7.0) / x[shell] ** 3
    out[x >= 2 * R] = 0.0
    return out


def dbar_tophat(x, R):
    x = np.asarray(x, dtype=float)
    return np.where(x < R, 1.0, (R / np.maximum(x, 1e-12)) ** 3)


PROFILES = {'exp_void': dbar_exp_void, 'comp_tophat': dbar_comp_tophat, 'tophat': dbar_tophat}

# Radius at which each profile's velocity signal effectively vanishes (for locality cuts)
EXTENT = {'exp_void': 3.0, 'comp_tophat': 2.0, 'tophat': np.inf}


def radial_velocity_per_amp(x, R, z_c, cosmo, profile='exp_void'):
    """v_r [km/s] per unit amplitude A at comoving distance x from a centre at z_c."""
    pre = cosmo.f(z_c) * cosmo.H(z_c) / (1.0 + z_c) / 3.0
    return -pre * PROFILES[profile](x, R) * x
