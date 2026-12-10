"""Pantheon+ loading, Hubble residuals, and total covariance assembly.

Covariance (design notes, G4-G6):
  C_total = C_pantheon(stat+sys) - diag(MUERR_VPEC^2)     [G5: remove independent velocity noise]
          + C_v (LCDM velocity covariance)                [G4]
          + diag(kappa^2 (sigma_nl / c)^2)                [small-scale random motions, ~150 km/s]
          + sum_k sigma_k^2 t_k t_k^T                      [nuisance modes, marginalised: G6 + global]
A nuisance mode with prior width sigma_k is exactly equivalent to a free linear parameter
with that Gaussian prior, marginalised analytically. sigma_k -> large == fully free.
"""
import os
import numpy as np

from .cosmology import C_KMS, unit_vectors

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, '..', 'OriginalSNDataFiles')
LCPARAM = os.path.join(DATA_DIR, 'Pantheon+SH0ES_122221.lcparam')
COVFILE = os.path.join(DATA_DIR, 'Pantheon+SH0ES_122221_1.cov')

FREE = 10.0  # mag; prior width treated as "free" (>> any real offset, still well-conditioned)


class SNSample:
    """A selected set of SNe with residuals and covariance pieces."""

    def __init__(self, cosmo, zmin=0.01, zmax=0.15, z_col='zCMB', exclude_calibrators=True,
                 lcparam=LCPARAM, covfile=COVFILE):
        d = np.genfromtxt(lcparam, names=True, dtype=None, encoding=None)
        n_all = len(d)
        C_all = np.loadtxt(covfile, skiprows=1)
        if C_all.size != n_all ** 2:
            raise ValueError('covariance size does not match lcparam rows')
        C_all = C_all.reshape(n_all, n_all)

        z = d[z_col].astype(float)
        sel = (z > zmin) & (z < zmax)
        if exclude_calibrators:
            sel &= d['IS_CALIBRATOR'] == 0
        self.idx = np.where(sel)[0]
        self.cosmo = cosmo
        self.z_col = z_col
        self.cid = d['CID'][sel]
        self.survey = d['IDSURVEY'][sel].astype(int)
        self.z = z[sel]
        self.zhel = d['zHEL'][sel].astype(float)
        self.ra = d['RA'][sel].astype(float)
        self.dec = d['DEC'][sel].astype(float)
        self.mb = d['m_b_corr'][sel].astype(float)
        self.vpec_err_mu = d['MUERR_VPEC'][sel].astype(float)
        self.C_pantheon = C_all[np.ix_(self.idx, self.idx)]
        self.nhat = unit_vectors(self.ra, self.dec)
        self.pos = cosmo.chi(self.z)[:, None] * self.nhat
        self.N = len(self.z)
        # Residual w.r.t. fiducial cosmology; the absolute offset (M_B, H0) is marginalised
        # via the global-offset nuisance mode, so the constant here is irrelevant.
        self.mu_model = cosmo.mu(self.z, self.zhel)
        self.resid = self.mb - self.mu_model
        self.resid -= np.median(self.resid)
        # Duplicate SNe (same CID, several surveys): group labels, for shuffles.
        _, self.group = np.unique(self.cid, return_inverse=True)

    # ------------------------------------------------------------------
    def kappa(self):
        """d(mu)/d(v_los) [mag per km/s] at each SN."""
        return self.cosmo.dmu_dzpec(self.z) / C_KMS

    def measurement_cov(self, remove_vpec=True):
        C = self.C_pantheon.copy()
        if remove_vpec:
            C[np.diag_indices(self.N)] -= self.vpec_err_mu ** 2
            if np.any(np.diag(C) <= 0):
                raise ValueError('non-positive variance after removing MUERR_VPEC')
        return C

    def nuisance_modes(self, survey_offsets='nominal', inflated_sigma=0.025, Om_mode=True, poly_deg=0):
        """List of (template, prior_sigma). Global offset always free.

        poly_deg: if > 0, FREE Legendre polynomials in z of degree 1..poly_deg (over the
                  sample's z range). Used by the high-z phenomenological search, which looks
                  for LOCALISED glitches relative to any smooth mu(z).

        survey_offsets: 'nominal'  - rely on the Pantheon+ systematic covariance (no extra modes)
                        'inflated' - extra per-survey gray offsets with prior inflated_sigma [mag]
                        'free'     - per-survey offsets fully free
        """
        modes = [(np.ones(self.N), FREE)]
        if Om_mode:  # residual shape from Om uncertainty; small at low z, marginalised anyway
            from .cosmology import FlatLCDM
            c2 = FlatLCDM(Om=self.cosmo.Om + 0.01, H0=self.cosmo.H0)
            t = (c2.mu(self.z, self.zhel) - self.mu_model) / 0.01
            modes.append((t, 0.05))
        if poly_deg:
            from numpy.polynomial import legendre
            u = 2.0 * (self.z - self.z.min()) / (self.z.max() - self.z.min()) - 1.0
            for d in range(1, poly_deg + 1):
                modes.append((legendre.legval(u, np.eye(d + 1)[d]), FREE))
        if survey_offsets in ('inflated', 'free'):
            sig = inflated_sigma if survey_offsets == 'inflated' else FREE
            for s in np.unique(self.survey):
                modes.append(((self.survey == s).astype(float), sig))
        elif survey_offsets != 'nominal':
            raise ValueError(survey_offsets)
        return modes

    def total_cov(self, velcov=None, sigma_nl=150.0, survey_offsets='nominal', remove_vpec=True,
                  inflated_sigma=0.025, Om_mode=True, poly_deg=0):
        C = self.measurement_cov(remove_vpec=remove_vpec)
        k = self.kappa()
        if velcov is not None:
            C = C + velcov.mu_cov(self.z, self.nhat)
        if sigma_nl:
            C[np.diag_indices(self.N)] += (k * sigma_nl) ** 2
        for t, s in self.nuisance_modes(survey_offsets, inflated_sigma, Om_mode, poly_deg):
            C = C + s ** 2 * np.outer(t, t)
        return C
