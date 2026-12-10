"""Nonlinear spherical dynamics: peculiar velocity vs present-day (nonlinear) enclosed density.

Spherical collapse in flat LCDM. Each mass shell (Lagrangian comoving radius q, enclosing
mass M = rho_m,com (4pi/3) q^3) obeys, in physical radius r,

    d^2 r / dt^2 = -G M / r^2 + (Lambda / 3) r,

i.e. with H0 = 1 and q = 1:  r'' = -(Om/2) / r^2 + (1 - Om) r.
It starts in the linear growing mode at a_i = 1e-4. At a later scale factor a:

    1 + dbar_nl(<x) = (a q / r)^3              (mass conservation; x = r/a comoving)
    g = v_pec / (H r) = (dr/dt) / (H r) - 1    (v_pec = g H(z) a x, km/s for x in Mpc)

The shell's velocity depends only on the mass inside it (Birkhoff), so for any spherical
profile v(x) = g(dbar_nl(<x), z) H(z)/(1+z) x. This is exact until SHELL CROSSING.
Linear limit: g -> -(1/3) f(z) dbar.

Regimes (flat LCDM, Om = 0.3, z = 0; see tests for the EdS checks):
  dbar -> -1      empty void: free (coasting) expansion, outflow faster than linear theory
  g = -1          TURNAROUND: shell at rest in physical coordinates (dr/dt = 0); beyond
                  it the redshift-distance relation is triple-valued along a sightline
  dbar > DELTA_VIR  treated as VIRIALISED: stable clustering, g = -1 (no net motion,
                  random virial motions belong in the noise model, not in g)

Not modelled: shell crossing in voids (ridge formation; Sheth & van de Weygaert 2004 give
an interior contrast of about -0.8 at shell crossing), asphericity, tidal fields.
"""
import numpy as np
from scipy import integrate

DELTA_VIR = 200.0      # mean enclosed contrast (w.r.t. mean matter density) taken as virialised
RHO_CRIT0_H2 = 2.775e11  # critical density today [h^2 Msun / Mpc^3]


class SphericalCollapse:
    """Tabulated g(dbar_nl, z) for a FlatLCDM cosmology.

    zmax: largest structure redshift tabulated.
    """

    def __init__(self, cosmo, zmax=0.3, nz=16, a_init=1e-4):
        self.cosmo = cosmo
        Om, OL = cosmo.Om, 1.0 - cosmo.Om
        self.z_tab = np.linspace(0.0, zmax, nz)
        a_tab = 1.0 / (1.0 + self.z_tab)
        E = lambda a: np.sqrt(Om * a ** -3 + OL)

        def rhs(lna, y):
            a = np.exp(lna)
            r, u = y
            h = E(a)
            return [u / h, (-0.5 * Om / r ** 2 + OL * r) / h]

        def crunch(lna, y):
            return y[0] - 1e-3 * np.exp(lna)
        crunch.terminal = True

        # initial linear contrast delta_i = s * a_i (growing mode); s spans deep voids to collapse
        s_grid = np.concatenate([-np.logspace(2.5, -4, 260), np.logspace(-4, np.log10(4.0), 260)])
        lna_out = np.sort(np.log(a_tab))
        rows = []
        for s in s_grid:
            d_i = s * a_init
            r_i = a_init * (1.0 + d_i) ** (-1.0 / 3.0)
            u_i = E(a_init) * r_i * (1.0 - d_i / 3.0)
            sol = integrate.solve_ivp(rhs, [np.log(a_init), 0.0], [r_i, u_i], t_eval=lna_out, events=crunch,
                                      rtol=1e-10, atol=1e-14, method='DOP853')
            row = np.full((len(lna_out), 2), np.nan)
            if sol.status == -1:
                raise RuntimeError(f"shell ODE failed for s={s}: {sol.message}")
            n = len(sol.t)
            for k in range(n):
                a = np.exp(sol.t[k])
                r, u = sol.y[:, k]
                row[k] = [(a / r) ** 3 - 1.0, u / (E(a) * r) - 1.0]
            rows.append(row)
        rows = np.array(rows)                       # (n_s, n_a, 2), lna_out ascending = z descending
        rows = rows[:, ::-1, :]                     # -> z ascending, matching z_tab

        # common grid in y = log(1 + dbar)
        self.y_tab = np.linspace(np.log(1e-3), np.log(1.0 + DELTA_VIR), 1200)
        G = np.empty((nz, len(self.y_tab)))
        self.turnaround = np.empty(nz)
        for j in range(nz):
            d, g = rows[:, j, 0], rows[:, j, 1]
            ok = np.isfinite(d) & (d < 1.5 * DELTA_VIR)
            d, g = d[ok], g[ok]
            o = np.argsort(d)
            d, g = d[o], g[o]
            y = np.log1p(d)
            if self.y_tab[0] < y[0]:
                raise ValueError(f'void table does not reach 1+dbar = {np.exp(self.y_tab[0]):.1e}')
            G[j] = np.interp(self.y_tab, y, g / d)          # g/dbar is smooth through dbar = 0
            k = np.where(np.diff(np.sign(g + 1.0)) != 0)[0]
            self.turnaround[j] = np.expm1(np.interp(-1.0, g[k[0] + 1:k[0] - 1:-1], y[k[0] + 1:k[0] - 1:-1])) \
                if len(k) else np.nan
        self._G = G                                     # g / dbar on the (z_tab, y_tab) grid
        self._dz = self.z_tab[1] - self.z_tab[0]
        self._dy = self.y_tab[1] - self.y_tab[0]

    def g(self, dbar_nl, z):
        """v_pec / (H r) for nonlinear mean enclosed contrast dbar_nl at redshift z (broadcast).
        Bilinear interpolation on the uniform (z, log(1+dbar)) table; vectorised for large arrays."""
        dbar_nl = np.asarray(dbar_nl, dtype=float)
        dmin = np.expm1(self.y_tab[0])
        dc = np.maximum(dbar_nl, dmin)
        y = np.minimum(np.log1p(dc), self.y_tab[-1])
        fy = (y - self.y_tab[0]) / self._dy
        iy = np.clip(fy.astype(int), 0, len(self.y_tab) - 2)
        ty = fy - iy
        fz = np.clip(np.asarray(z, dtype=float), 0.0, self.z_tab[-1]) / self._dz
        iz = np.clip(fz.astype(int), 0, len(self.z_tab) - 2)
        tz = fz - iz
        G = self._G
        r = ((1 - tz) * ((1 - ty) * G[iz, iy] + ty * G[iz, iy + 1])
             + tz * ((1 - ty) * G[iz + 1, iy] + ty * G[iz + 1, iy + 1]))
        return np.where(dbar_nl > DELTA_VIR, -1.0, r * dc)

    def turnaround_contrast(self, z=0.0):
        return float(np.interp(z, self.z_tab, self.turnaround))


def rho_m_com(cosmo):
    """Mean comoving matter density [Msun / Mpc^3] (H0 in km/s/Mpc, so h = H0/100)."""
    return cosmo.Om * RHO_CRIT0_H2 * cosmo.h ** 2
