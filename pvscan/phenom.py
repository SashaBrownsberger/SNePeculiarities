"""Phenomenological ("glitch") templates for the high-z search, and their translation
into equivalent peculiar velocities and LCDM rarity.

At z >~ 0.15 a realistic LCDM velocity signal is far below the per-SN scatter, so the high-z
search does not use physical velocity templates. Instead it looks for LOCALISED departures
of mu(z) from a smooth relation, of the kinds a structure (or beyond-LCDM physics) might make.
Every template is per unit amplitude A, where A is the PEAK delta-mu [mag]:

  blip     A * exp(-|x - c|^2 / 2R^2)
           a coherent offset of all SNe in a region (single sign; A > 0 = too faint).
  wiggle   A * [-(s/R) e^{1/2}] * exp(-|x - c|^2 / 2R^2),  s = (x - c) . c_hat (line of sight)
           a sign change along the line of sight. A > 0 = VOID-LIKE (+dmu on the near side,
           -dmu on the far side, i.e. high -> low with increasing z); A < 0 = overdensity-like.
  gblip, gwiggle
           the same in comoving distance only (s = chi_SN - chi_c), over the WHOLE sky:
           a glitch in the global mu(z) relation (e.g. a transition in the expansion history,
           or a structure centred on us).

x are SN comoving positions from observed redshifts; R is a comoving scale [Mpc].
Templates are zeroed beyond REACH * R (contributions there are < 1e-2 of peak).

Velocity equivalent: the line-of-sight velocity that would produce the same peak delta-mu,
v = A / kappa(z_c), with kappa = d mu / d v (cosmology.dmu_dzpec / c). kappa -> 0 near
z ~ 1.5 (the redshift and beaming terms cancel), where no velocity can produce a glitch.

LCDM rarity (order-of-magnitude yardsticks, linear theory at z_c):
  blip     |v| / sigma_bulk(R, z)       rms LOS bulk velocity of a Gaussian sphere of radius R
  wiggle   |dbar| / sigma_tophat(R, z)  dbar = enclosed linear contrast whose outflow/infall
                                        speed at radius R equals |v| (v = (1/3) f a H |dbar| R)
  gblip, gwiggle
           |v| / sigma_mono(chi_c, R, z) rms radial (monopole) velocity of a shell at chi_c,
                                        smoothed radially over R
"""
import numpy as np
from scipy import integrate, special
from scipy.spatial import cKDTree

from .cosmology import C_KMS

FAMILIES = ('blip', 'wiggle', 'gblip', 'gwiggle')
GLOBAL = ('gblip', 'gwiggle')
REACH = 3.0          # templates zeroed beyond REACH * R
COUNT_REACH = 1.5    # grids: a centre needs min_sn SNe within COUNT_REACH * R
_EH = np.exp(0.5)


def templates(centers, R, family, sn_pos):
    """(M, N) delta-mu per unit PEAK amplitude [mag] for M centres and N SNe."""
    centers = np.atleast_2d(np.asarray(centers, dtype=float))
    chi_c = np.linalg.norm(centers, axis=1)
    if family in GLOBAL:
        sn_chi = np.linalg.norm(sn_pos, axis=1)
        s = sn_chi[None, :] - chi_c[:, None]
        d2 = s ** 2
    elif family in ('blip', 'wiggle'):
        chat = centers / np.maximum(chi_c, 1e-9)[:, None]
        d = sn_pos[None, :, :] - centers[:, None, :]
        s = (d * chat[:, None, :]).sum(-1)
        d2 = (d ** 2).sum(-1)
    else:
        raise ValueError(family)
    env = np.exp(-0.5 * d2 / R ** 2)
    env[d2 > (REACH * R) ** 2] = 0.0
    if family in ('blip', 'gblip'):
        return env
    return -(s / R) * _EH * env


def local_grid(sn_pos, R, spacing=None, min_sn=5):
    """Trial centres on a cubic lattice (spacing default R/2), built only around SNe
    (pencil-beam fields make a full box lattice prohibitively large), keeping centres with
    >= min_sn SNe within COUNT_REACH * R."""
    spacing = spacing or R / 2.0
    reach = COUNT_REACH * R
    n = int(np.ceil(reach / spacing))
    off = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3, indexing='ij'), -1).reshape(-1, 3)
    cells = np.unique((np.round(sn_pos / spacing).astype(np.int64)[:, None, :] + off[None]).reshape(-1, 3), axis=0)
    g = cells * spacing
    cnt = np.array([len(l) for l in cKDTree(sn_pos).query_ball_point(g, reach, workers=-1)])
    return g[cnt >= min_sn].astype(float)


def global_grid(sn_pos, R, spacing=None, min_sn=5):
    """Trial shells at comoving distance chi_c (stored as centres (chi_c, 0, 0))."""
    spacing = spacing or R / 2.0
    chi = np.linalg.norm(sn_pos, axis=1)
    cs = np.arange(max(chi.min() - R, spacing), chi.max() + R + spacing, spacing)
    cnt = (np.abs(chi[None, :] - cs[:, None]) < COUNT_REACH * R).sum(1)
    cs = cs[cnt >= min_sn]
    return np.stack([cs, np.zeros_like(cs), np.zeros_like(cs)], -1)


def grid(sn_pos, R, family, spacing=None, min_sn=5):
    return (global_grid if family in GLOBAL else local_grid)(sn_pos, R, spacing, min_sn)


def velocity_equivalent(A, z_c, cosmo):
    """Line-of-sight velocity [km/s] giving the same peak delta-mu A at z_c (+ = away from us).
    For a wiggle with A > 0 (void-like) this is the near-side velocity, i.e. -v is the
    outflow speed."""
    kappa = cosmo.dmu_dzpec(np.asarray(z_c, dtype=float)) / C_KMS
    with np.errstate(divide='ignore'):
        return np.asarray(A, dtype=float) / kappa


class LCDMRarity:
    """LCDM rms yardsticks for the velocity equivalents (linear theory)."""

    def __init__(self, cosmo, power, kmin=1e-5, kmax=10.0, nk=20000):
        self.cosmo = cosmo
        self.power = power
        self.k = np.logspace(np.log10(kmin), np.log10(kmax), nk)
        self.Pk = power(self.k)

    def sigma_bulk(self, R, z):
        """rms LOS velocity of a Gaussian-smoothed sphere of radius R [km/s]."""
        W2 = np.exp(-(self.k * R) ** 2)
        I = integrate.simpson(self.Pk * W2, x=self.k) / (6 * np.pi ** 2)
        return self.cosmo.velocity_prefactor(z) * np.sqrt(I)

    def sigma_tophat(self, R, z):
        """rms linear contrast in a top-hat sphere of radius R at z."""
        return self.cosmo.D(z) * self.power.sigma_R(R)

    def sigma_mono(self, chi_c, R, z):
        """rms radial (monopole) velocity of a shell of radius chi_c, smoothed over R [km/s].
        u_mono(k) = g delta_k j1(k chi)/k  =>  <u^2> = g^2/(2 pi^2) int P j1^2 W^2 dk."""
        W2 = np.exp(-(self.k * R) ** 2)
        chi_c = np.atleast_1d(np.asarray(chi_c, dtype=float))
        I = np.array([integrate.simpson(self.Pk * special.spherical_jn(1, self.k * x) ** 2 * W2, x=self.k)
                      for x in chi_c])
        out = self.cosmo.velocity_prefactor(z) * np.sqrt(I / (2 * np.pi ** 2))
        return out if out.size > 1 else float(out[0])

    def wiggle_contrast(self, v, R, z):
        """Enclosed linear contrast whose radial speed at radius R is |v|:
        v_r = -(1/3) f a H dbar R  =>  dbar = -3 v_r (1+z) / (f H R). v_r = outflow speed."""
        c = self.cosmo
        return -3.0 * np.asarray(v) * (1.0 + z) / (c.f(z) * c.H(z) * R)

    def nsigma(self, A, R, family, z_c, chi_c):
        """LCDM rarity of a glitch of peak amplitude A [mag]: (v_equiv, nsigma)."""
        v = velocity_equivalent(A, z_c, self.cosmo)
        if family == 'blip':
            return v, np.abs(v) / self.sigma_bulk(R, z_c)
        if family == 'wiggle':
            dbar = self.wiggle_contrast(-v, R, z_c)          # outflow speed = -v (near side)
            return v, np.abs(dbar) / self.sigma_tophat(R, z_c)
        return v, np.abs(v) / self.sigma_mono(chi_c, R, z_c)
