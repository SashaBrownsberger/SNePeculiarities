"""Injected signals.

linear_signal : A * template (what the scan assumes).
exact_signal  : the realistic version (design G1 + exact delta-mu):
    - SN observed redshifts are the catalogue values (that is what we measure);
    - each SN's cosmological redshift z_cos is solved self-consistently,
          (1 + z_obs) = (1 + z_cos)(1 + v_los(r(z_cos)) / c),
      by fixed-point iteration, with the velocity evaluated at the TRUE position;
    - delta-mu = 5 log10[(1 + z_pec) chi(z_cos) / chi(z_obs)] (exact, Davis+2011).
    The scan still uses templates at the OBSERVED positions, exactly as with real data.
"""
import numpy as np

from .cosmology import C_KMS
from .profiles import radial_velocity


def los_velocity(center, R, A, profile, pos, nhat, cosmo, dynamics=None):
    z_c = float(cosmo.z_of_chi(np.linalg.norm(center)))
    d = pos - center[None, :]
    x = np.linalg.norm(d, axis=1)
    vr = radial_velocity(x, R, A, z_c, cosmo, profile, dynamics)
    return vr * (d * nhat).sum(1) / np.maximum(x, 1e-9)


def linear_signal(center, R, A, profile, S, cosmo):
    from .templates import mu_templates
    return A * mu_templates(center[None, :], R, S.pos, S.nhat, S.z, cosmo, profile)[0]


def exact_signal(center, R, A, profile, S, cosmo, n_iter=300, tol=1e-9, dynamics=None):
    """Returns (delta_mu, z_cos, converged_mask). dynamics: None (linear velocities) or a
    nonlinear.SphericalCollapse (A is then the nonlinear contrast scale). Inside turnaround
    the solution can be multi-valued; the damped iteration picks one, and non-convergence
    is reported in the mask."""
    z_obs = S.z
    z_cos = z_obs.copy()
    converged = np.zeros(len(z_obs), bool)
    for _ in range(n_iter):
        pos_true = cosmo.chi(z_cos)[:, None] * S.nhat
        z_pec = los_velocity(center, R, A, profile, pos_true, S.nhat, cosmo, dynamics) / C_KMS
        z_new = (1.0 + z_obs) / (1.0 + z_pec) - 1.0
        # damped update for stability near steep velocity gradients
        step = z_new - z_cos
        converged = np.abs(step) < tol
        z_cos = z_cos + 0.7 * step
        if converged.all():
            break
    z_pec = (1.0 + z_obs) / (1.0 + z_cos) - 1.0
    dmu = 5.0 * np.log10((1.0 + z_pec) * cosmo.chi(z_cos) / cosmo.chi(z_obs))
    return dmu, z_cos, converged
