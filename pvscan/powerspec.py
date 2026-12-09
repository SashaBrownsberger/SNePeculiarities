"""Linear matter power spectrum at z = 0: Eisenstein & Hu (1998) no-wiggle transfer
function, normalised to sigma8. k in 1/Mpc, P in Mpc^3.

The no-wiggle form omits baryon acoustic oscillations, which have a negligible
effect on velocity covariances (integrals of P(k) weighted toward low k).
Cross-check against CAMB later if precision demands it.
"""
import numpy as np
from scipy import integrate


def eh_nowiggle_transfer(k, Om, Ob, h, Tcmb=2.7255):
    theta = Tcmb / 2.7
    omh2, obh2, fb = Om * h * h, Ob * h * h, Ob / Om
    s = 44.5 * np.log(9.83 / omh2) / np.sqrt(1.0 + 10.0 * obh2 ** 0.75)          # Mpc
    alpha = 1.0 - 0.328 * np.log(431.0 * omh2) * fb + 0.38 * np.log(22.3 * omh2) * fb ** 2
    gamma_eff = Om * h * (alpha + (1.0 - alpha) / (1.0 + (0.43 * k * s) ** 4))
    q = (k / h) * theta ** 2 / gamma_eff
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * q * q)


def tophat_window(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    m = x > 1e-4
    out[m] = 3.0 * (np.sin(x[m]) - x[m] * np.cos(x[m])) / x[m] ** 3
    return out


class LinearPower:
    def __init__(self, cosmo):
        self.cosmo = cosmo
        self._amp = 1.0
        R8 = 8.0 / cosmo.h
        k = np.logspace(-5, 2, 20000)
        s2 = integrate.simpson(k ** 2 * self._unnormed(k) * tophat_window(k * R8) ** 2, x=k) / (2 * np.pi ** 2)
        self._amp = cosmo.sigma8 ** 2 / s2

    def _unnormed(self, k):
        c = self.cosmo
        return k ** c.ns * eh_nowiggle_transfer(k, c.Om, c.Ob, c.h) ** 2

    def __call__(self, k):
        k = np.asarray(k, dtype=float)
        return self._amp * self._unnormed(k)

    def sigma_R(self, R):
        k = np.logspace(-5, 2, 20000)
        return np.sqrt(integrate.simpson(k ** 2 * self(k) * tophat_window(k * R) ** 2, x=k) / (2 * np.pi ** 2))
