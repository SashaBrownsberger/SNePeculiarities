"""Tests for the pvscan package (independent checks wherever possible).

Run:  .venv/bin/python -m pytest tests/test_pvscan.py   or   .venv/bin/python tests/test_pvscan.py
"""
import os
import sys
import numpy as np
from scipy import linalg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pvscan.cosmology import FlatLCDM, C_KMS, unit_vectors
from pvscan.powerspec import LinearPower
from pvscan.velcov import VelocityCovariance
from pvscan import profiles, templates, scan, mocks

G_SI, MSUN_KG, MPC_M = 6.674e-11, 1.98847e30, 3.0857e22

_CACHE = {}


def setup():
    if not _CACHE:
        c = FlatLCDM()
        P = LinearPower(c)
        _CACHE.update(c=c, P=P, V=VelocityCovariance(c, P, A_max=1500.0, nA=751))
    return _CACHE['c'], _CACHE['P'], _CACHE['V']


def test_background_and_growth():
    c, P, _ = setup()
    assert abs(P.sigma_R(8 / c.h) - 0.81) < 1e-3
    assert abs(c.f(0.0) - 0.3 ** 0.55) < 0.005          # Linder approximation, ~0.5%
    assert abs(c.D(1.0) - 0.612) < 0.003                # standard flat LCDM value for Om = 0.3


def test_dmu_linear_limit():
    c, _, _ = setup()
    for z in [0.02, 0.1, 0.5]:
        zp = 1.0 / C_KMS   # 1 km/s
        assert abs(c.dmu_exact(z, zp) / (c.dmu_dzpec(z) * zp) - 1) < 1e-3


def test_velocity_dispersion_and_psd():
    c, _, V = setup()
    assert 270 < V.sigma_1d(0.0) < 330                   # linear LCDM 1D rms ~ 300 km/s
    rng = np.random.default_rng(1)
    n = 200
    nhat = unit_vectors(rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n))))
    z = rng.uniform(0.01, 0.1, n)
    Cmu = V.mu_cov(z, nhat)
    assert np.allclose(Cmu, Cmu.T)
    assert np.linalg.eigvalsh(Cmu).min() > -1e-10 * np.abs(Cmu).max()


def test_profile_velocity_matches_newtonian_linear_theory():
    """Uncompensated top hat, outside R: v = -(2f/(3 H Om(z))) G dM / R_phys^2 with
    dM = (4 pi/3) rho_m,com A R^3 (comoving)."""
    c, _, _ = setup()
    rho_c0 = 3 * (c.H0 * 1e3 / MPC_M) ** 2 / (8 * np.pi * G_SI) / MSUN_KG * MPC_M ** 3  # Msun/Mpc^3
    A, R = 0.5, 20.0
    for z_c in [0.02, 0.1, 0.3]:
        x = 50.0
        v_code = profiles.radial_velocity_per_amp(np.array([x]), R, z_c, c, 'tophat')[0] * A
        dM = 4 * np.pi / 3 * c.Om * rho_c0 * A * R ** 3
        E = c.E(z_c)
        Omz = c.Om * (1 + z_c) ** 3 / E ** 2
        r_phys = x * MPC_M / (1 + z_c)
        v_ind = -2 * c.f(z_c) / (3 * c.H(z_c) * 1e3 / MPC_M * Omz) * G_SI * dM * MSUN_KG / r_phys ** 2 / 1e3
        assert abs(v_code / v_ind - 1) < 2e-3, (z_c, v_code, v_ind)


def test_compensation():
    x = np.array([0.5, 1.5, 2.5, 3.5]) * 10.0
    assert profiles.dbar_comp_tophat(x, 10.0)[-2:].tolist() == [0.0, 0.0]
    assert profiles.dbar_exp_void(np.array([60.0]), 10.0)[0] < 1e-15


def test_template_sign():
    """SN behind a void (A < 0) moves away (outflow): redshifted -> appears farther in z
    than its distance -> negative delta-mu (true mu < model mu at observed z)."""
    c, _, _ = setup()
    zc = 0.05
    center = c.chi(zc) * np.array([[1.0, 0, 0]])
    zsn = c.z_of_chi(c.chi(zc) + 15.0)
    pos = c.chi(zsn) * np.array([[1.0, 0, 0]])
    T = templates.mu_templates(center, 20.0, pos, np.array([[1.0, 0, 0]]), np.array([zsn]), c)
    assert -1.0 * T[0, 0] < 0     # amplitude -1 (void)


def test_scan_matches_brute_force_gls():
    rng = np.random.default_rng(2)
    N, M, K = 60, 7, 3
    B = rng.standard_normal((N, N))
    C = B @ B.T / N + np.eye(N) * 0.1
    T = rng.standard_normal((M, N))
    R = rng.standard_normal((N, K))
    s = scan.Scanner(C)
    sA, A, d = s.scan(T, R)
    Ci = np.linalg.inv(C)
    for m in range(M):
        t = T[m]
        b = t @ Ci @ t
        assert abs(sA[m] - b ** -0.5) < 1e-10
        for k in range(K):
            A_gls = (t @ Ci @ R[:, k]) / b
            chi0 = R[:, k] @ Ci @ R[:, k]
            chi1 = (R[:, k] - A_gls * t) @ Ci @ (R[:, k] - A_gls * t)
            assert abs(A[m, k] - A_gls) < 1e-9
            assert abs(d[m, k] - (chi0 - chi1)) < 1e-8


def test_gaussian_mocks_have_right_covariance():
    rng = np.random.default_rng(3)
    N = 5
    B = rng.standard_normal((N, N))
    C = B @ B.T + np.eye(N)
    s = scan.Scanner(C)
    _, R = mocks.gaussian_mocks(s, 200000, rng)
    assert np.allclose(np.cov(R), C, rtol=0.03, atol=0.03 * np.abs(C).max())


def test_shuffle_keeps_duplicates_together_and_values():
    rng = np.random.default_rng(4)
    resid = np.array([0.1, 0.12, -0.3, 0.5, 0.0, -0.1])
    z = np.array([0.02, 0.02, 0.03, 0.05, 0.06, 0.07])
    group = np.array([0, 0, 1, 2, 3, 4])          # SNe 0 and 1 are duplicates
    out = mocks.shuffle_mocks(resid, z, group, 50, rng, n_zbins=1)
    for k in range(50):
        assert abs((out[0, k] - out[1, k]) - (resid[0] - resid[1])) < 1e-12


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print('PASS', t.__name__)
    print('All %d tests passed.' % len(tests))
