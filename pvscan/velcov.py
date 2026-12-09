"""LCDM covariance of line-of-sight peculiar velocities, and its delta-mu form.

For SNe i, j at comoving positions r_i, r_j (unit vectors n_i, n_j), separation
A = |r_i - r_j|, and cos(alpha) = n_i . n_j (Gorski 1988; Ma, Gordon & Feldman 2011):

  <u_i u_j> = g_i g_j / (2 pi^2) [ cos(alpha) I_A(A) + (r_i r_j sin^2(alpha) / A^2) I_B(A) ]
  I_A(A) = int dk P(k) [j0(kA) - 2 j2(kA)] / 3
  I_B(A) = int dk P(k) j2(kA)

with P(k) the z = 0 linear power and g = f a H D (cosmology.velocity_prefactor).
Unequal-time correlations are approximated by g_i g_j (standard at low z).
"""
import numpy as np
from scipy import integrate, interpolate, special

from .cosmology import C_KMS


class VelocityCovariance:
    def __init__(self, cosmo, power, A_max=4000.0, nA=4001, k_max=2.0, nk=40001):
        self.cosmo, self.power = cosmo, power
        k = np.linspace(1e-6, k_max, nk)
        Pk = power(k)
        A = np.linspace(0.0, A_max, nA)
        IA = np.empty(nA)
        IB = np.empty(nA)
        for i, a in enumerate(A):
            x = k * a
            j0 = special.spherical_jn(0, x)
            j2 = special.spherical_jn(2, x)
            IA[i] = integrate.simpson(Pk * (j0 - 2.0 * j2) / 3.0, x=k)
            IB[i] = integrate.simpson(Pk * j2, x=k)
        # I_B / A^2 is finite as A -> 0 (j2(x) ~ x^2 / 15).
        IB_over_A2 = np.empty(nA)
        IB_over_A2[1:] = IB[1:] / A[1:] ** 2
        IB_over_A2[0] = integrate.simpson(Pk * k ** 2 / 15.0, x=k)
        self._IA = interpolate.CubicSpline(A, IA)
        self._IBA2 = interpolate.CubicSpline(A, IB_over_A2)
        self.A_max = A_max

    def sigma_1d(self, z=0.0):
        """1D (line-of-sight) rms linear velocity [km/s]."""
        return float(self.cosmo.velocity_prefactor(z) * np.sqrt(self._IA(0.0) / (2 * np.pi ** 2)))

    def velocity_cov(self, z, nhat):
        """<u_i u_j> [km^2/s^2] for SNe with redshifts z (positions from chi(z)) and unit vectors nhat (N,3)."""
        z = np.asarray(z, dtype=float)
        r = self.cosmo.chi(z)
        pos = r[:, None] * nhat
        cosa = np.clip(nhat @ nhat.T, -1.0, 1.0)
        sin2 = 1.0 - cosa ** 2
        A = np.sqrt(np.maximum(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1), 0.0))
        if A.max() > self.A_max:
            raise ValueError('separation beyond tabulated range; increase A_max')
        kern = cosa * self._IA(A) + np.outer(r, r) * sin2 * self._IBA2(A)
        g = self.cosmo.velocity_prefactor(z)
        return np.outer(g, g) * kern / (2 * np.pi ** 2)

    def mu_cov(self, z, nhat):
        """Covariance of delta-mu induced by LCDM velocities [mag^2] (linear response)."""
        kappa = self.cosmo.dmu_dzpec(z) / C_KMS
        return np.outer(kappa, kappa) * self.velocity_cov(z, nhat)
