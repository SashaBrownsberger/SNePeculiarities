"""Flat LCDM background: distances, growth, and the peculiar-velocity -> delta-mu relations."""
import numpy as np
from scipy import integrate, interpolate

C_KMS = 299792.458


class FlatLCDM:
    """Flat LCDM (radiation neglected). Distances in Mpc, H in km/s/Mpc.

    Growth D(z) is normalised to D(0) = 1, and f(z) = dlnD/dlna. Both come from
    a numerical solution of the linear growth ODE, not a fitting formula.
    """

    def __init__(self, Om=0.3, H0=70.0, Ob=0.049, ns=0.965, sigma8=0.81, zmax=3.0, nz=30001):
        self.Om, self.H0, self.Ob, self.ns, self.sigma8 = Om, H0, Ob, ns, sigma8
        self.h = H0 / 100.0
        zs = np.linspace(0.0, zmax, nz)
        chi = C_KMS / H0 * integrate.cumulative_trapezoid(1.0 / self.E(zs), zs, initial=0.0)
        self._chi = interpolate.CubicSpline(zs, chi)
        self._z_of_chi = interpolate.CubicSpline(chi, zs)
        self._zmax = zmax

        # Linear growth: D'' + (2 + dlnH/dlna) D' = 1.5 Om(a) D, with ' = d/dlna
        def rhs(lna, y):
            a = np.exp(lna)
            om_a = self.Om * a ** -3 / self.E(1.0 / a - 1.0) ** 2
            return [y[1], -(2.0 - 1.5 * om_a) * y[1] + 1.5 * om_a * y[0]]
        a0 = 1e-3
        sol = integrate.solve_ivp(rhs, [np.log(a0), 0.0], [a0, a0], dense_output=True, rtol=1e-10, atol=1e-13)
        lna = np.log(1.0 / (1.0 + zs))
        D, dD = sol.sol(lna)
        self._D = interpolate.CubicSpline(zs, D / sol.sol(0.0)[0])
        self._f = interpolate.CubicSpline(zs, dD / D)

    # --- background -------------------------------------------------------
    def E(self, z):
        z = np.asarray(z, dtype=float)
        return np.sqrt(self.Om * (1.0 + z) ** 3 + 1.0 - self.Om)

    def H(self, z):
        return self.H0 * self.E(z)

    def chi(self, z):
        """Comoving distance [Mpc]."""
        return self._chi(np.asarray(z, dtype=float))

    def z_of_chi(self, chi):
        return self._z_of_chi(np.asarray(chi, dtype=float))

    def D(self, z):
        return self._D(np.asarray(z, dtype=float))

    def f(self, z):
        return self._f(np.asarray(z, dtype=float))

    def mu(self, z_cos, z_hel=None):
        """Distance modulus. Pantheon+ convention: dL = (1 + z_hel) chi(z_cos)."""
        z_cos = np.asarray(z_cos, dtype=float)
        z_hel = z_cos if z_hel is None else np.asarray(z_hel, dtype=float)
        return 5.0 * np.log10((1.0 + z_hel) * self.chi(z_cos)) + 25.0

    # --- peculiar velocities -> delta mu ------------------------------------
    def velocity_prefactor(self, z):
        """g(z) = f a H D [km/s/Mpc], so that linear velocities at z are g(z) times
        z=0-normalised density-field integrals."""
        z = np.asarray(z, dtype=float)
        return self.f(z) * self.H(z) / (1.0 + z) * self.D(z)

    def dmu_dzpec(self, z):
        """Linear response of mu to a peculiar redshift z_pec at observed z:
        dmu = (5/ln10) z_pec [1 - (1+z) c / (H(z) chi(z))]  (Hui & Greene 2006)."""
        z = np.asarray(z, dtype=float)
        return 5.0 / np.log(10.0) * (1.0 - (1.0 + z) * C_KMS / (self.H(z) * self.chi(z)))

    def dmu_exact(self, z_obs, z_pec):
        """Exact delta-mu (true minus model evaluated at z_obs) for a peculiar redshift:
        dL_true = (1+z_obs)(1+z_pec) chi(z_cos), with 1+z_obs = (1+z_cos)(1+z_pec)."""
        z_obs = np.asarray(z_obs, dtype=float)
        z_pec = np.asarray(z_pec, dtype=float)
        z_cos = (1.0 + z_obs) / (1.0 + z_pec) - 1.0
        return 5.0 * np.log10((1.0 + z_pec) * self.chi(z_cos) / self.chi(z_obs))


def unit_vectors(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
