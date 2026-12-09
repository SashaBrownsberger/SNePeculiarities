"""
Regression tests for the peculiar-velocity structure physics in
makePlotOfPS1MDFieldsClass / CosmicDensityProfilesForSNePerturbationsClass.

Each test compares the code against an independent calculation. Background:
notes/physics_review_2026-12-09.txt.

Run (from the project root), with pytest or directly:
    PYTHONPATH="../general_purpose:$PYTHONPATH" .venv/bin/python -m pytest tests/
    PYTHONPATH="../general_purpose:$PYTHONPATH" .venv/bin/python tests/test_pv_physics.py
"""
import os
import sys
import numpy as np
from scipy import integrate

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import makePlotOfPS1MDFieldsClass as mpfc
import CosmicDensityProfilesForSNePerturbationsClass as cdp
import cantrips as can
from AstronomicalParameterArchive import AstronomicalParameterArchive

OM, H0 = 0.3, 70.0
G_SI, MSUN_KG, MPC_M = 6.674e-11, 1.98847e30, 3.086e22


def make_manager(profile='point'):
    """Build a PanStarsFieldManager with only the attributes the physics needs,
    bypassing the heavy data-loading constructor."""
    o = mpfc.PanStarsFieldManager.__new__(mpfc.PanStarsFieldManager)
    o.OmM, o.OmL, o.OmR, o.H0 = OM, 1.0 - OM, 0.0, H0
    o.astro_arch = AstronomicalParameterArchive()
    o.initialize_r_of_z_interp([0.0, 2.0, 4001])
    o.resid_profile_funct = profile
    o.radial_mass_funct = cdp.CosmicDensityProfile(profile).radial_mass_funct
    return o


def E(z):
    return np.sqrt(OM * (1 + z) ** 3 + 1 - OM)


def growth_rate_f(z):
    """f = dlnD/dlna from a direct numerical solution of the linear growth ODE."""
    def rhs(lna, y):
        a = np.exp(lna)
        om_a = OM * a ** -3 / E(1 / a - 1) ** 2
        D, dD = y
        return [dD, -(2.0 - 1.5 * om_a) * dD + 1.5 * om_a * D]
    sol = integrate.solve_ivp(rhs, [np.log(1e-3), 0.0], [1e-3, 1e-3], dense_output=True, rtol=1e-9, atol=1e-12)
    D, dD = sol.sol(np.log(1.0 / (1.0 + z)))
    return dD / D


def v_linear_kms(dM_msun, r_com_mpc, z):
    """Independent linear-theory radial velocity: v = -(2 f / (3 H Om(z))) G dM / R_phys^2."""
    H = H0 * E(z) * 1e3 / MPC_M
    om_z = OM * (1 + z) ** 3 / E(z) ** 2
    r_phys = r_com_mpc * MPC_M / (1 + z)
    return -2.0 * growth_rate_f(z) / (3.0 * H * om_z) * G_SI * dM_msun * MSUN_KG / r_phys ** 2 / 1e3


def z_at_comoving_distance(o, r):
    zs = np.linspace(0, 2, 40001)
    return float(np.interp(r, o.r_of_z_interp(zs), zs))


def code_los_velocity_kms(o, z_center, sep_mpc, mass_param=np.log10(2.0)):
    """LOS velocity from the code for an SN directly behind (sep>0) or in front of (sep<0)
    a point mass. mass_param = log10(2) corresponds to 1e15 Msun (1000 x 10^12 Msun)."""
    r_c = float(o.r_of_z_interp(z_center))
    z_sn = z_at_comoving_distance(o, r_c + sep_mpc)
    beta, cos = o.getVelocityField([z_sn], [10.0], [20.0], [z_center, 10.0, 20.0], 0.0, 0.0, [mass_param])
    return float(np.ravel(beta)[0] * np.ravel(cos)[0]) * o.astro_arch.getc()


def test_critical_density():
    o = make_manager()
    # rho_crit,0 = 2.775e11 h^2 Msun/Mpc^3 -> 0.1360 x 10^12 Msun/Mpc^3 for h = 0.7
    assert abs(o.crit_density(0.0) - 0.1360) < 0.0005


def test_angular_separation():
    assert abs(can.measureAngularSeparationOnSky([0, 0], [90, 0]) - 90.0) < 1e-10
    assert abs(can.measureAngularSeparationOnSky([10, 89], [190, 89]) - 2.0) < 1e-8
    assert abs(can.measureAngularSeparationOnSky([150, 2.2], [150.001, 2.2]) - 0.001 * np.cos(np.radians(2.2))) < 1e-9
    assert abs(can.measureAngularSeparationOnSky([0, 0], [180, 0], return_radian=1) - np.pi) < 1e-10


def test_velocity_amplitude_matches_linear_theory():
    """Physics review E1: velocities were low by (1+z)^3 E^2."""
    o = make_manager()
    for z_c in [0.01, 0.03, 0.1, 0.3, 0.5]:
        v_code = code_los_velocity_kms(o, z_c, 10.0)
        v_ind = v_linear_kms(1e15, 10.0, z_c)  # radial (outward) velocity; SN behind => LOS = radial
        assert abs(v_code / v_ind - 1.0) < 0.01, (z_c, v_code, v_ind)


def test_velocity_sign():
    """Infall: an SN behind an overdensity moves toward us, one in front moves away."""
    o = make_manager()
    assert code_los_velocity_kms(o, 0.05, +10.0) < 0
    assert code_los_velocity_kms(o, 0.05, -10.0) > 0
    assert code_los_velocity_kms(o, 0.05, +10.0, mass_param=-np.log10(2.0)) > 0  # underdensity: outflow


def test_delta_mu_matches_linear_theory():
    """Physics review E2: dL = (1+z_obs)(1+z_pec) r(z_cos);
    linear theory: dmu = 5/ln10 * z_pec * [1 - (1+z) c / (H(z) r)]."""
    o = make_manager()
    c = o.astro_arch.getc()
    chi = lambda z: c / H0 * integrate.quad(lambda zz: 1.0 / E(zz), 0, z, epsabs=1e-13, epsrel=1e-12)[0]
    for z in [0.02, 0.05, 0.1, 0.3, 0.5]:
        # Exact, with an independent distance integral (no interpolation): v = 300 km/s
        z_pec = 300.0 / c
        z_cos = (1 + z) / (1 + z_pec) - 1
        dmu_exact = 5.0 * np.log10((1 + z_pec) * chi(z_cos) / chi(z))
        dmu_code = float(np.ravel(o.getErroneousRedshiftPlot([z_pec], [z])[0])[0])
        assert abs(dmu_code / dmu_exact - 1.0) < 0.002, (z, dmu_code, dmu_exact)
        # Linear limit (v = 10 km/s), Hui & Greene / Bonvin et al.
        z_pec = 10.0 / c
        dmu_code = float(np.ravel(o.getErroneousRedshiftPlot([z_pec], [z])[0])[0])
        dmu_lin = 5.0 / np.log(10) * z_pec * (1.0 - (1 + z) * c / (H0 * E(z) * chi(z)))
        assert abs(dmu_code / dmu_lin - 1.0) < 0.005, (z, dmu_code, dmu_lin)


def test_nfw_truncation():
    """r_cutoff now truncates the NFW profile (it was previously ignored)."""
    prof = cdp.CosmicDensityProfile('nfw')
    params = [np.log10(2.0), 1.0, 1.5]  # 1e15 Msun normalization, r_s = 10 Mpc, r_c = 10^1.5 Mpc
    m = np.array(prof.radial_mass_funct(np.array([5.0, 30.0, 100.0, 1000.0]), params))
    assert m[0] < m[1] < m[2]
    assert m[2] == m[3]  # constant beyond r_cutoff = 31.6 Mpc
    params_other_cut = [np.log10(2.0), 1.0, 2.0]
    assert prof.radial_mass_funct(np.array([1000.0]), params_other_cut)[0] != m[3]


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print('PASS', t.__name__)
    print('All %d tests passed.' % len(tests))
