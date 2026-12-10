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


def test_exact_signal_reduces_to_linear():
    """Small amplitude: self-consistent exact delta-mu -> A * template."""
    from pvscan.data import SNSample
    from pvscan import injection
    c, _, _ = setup()
    S = SNSample(c)
    ctr = S.pos[np.argmin(np.abs(np.linalg.norm(S.pos, axis=1) - 200))] + np.array([30.0, 0, 0])
    for prof in ['exp_void', 'comp_tophat']:
        lin = injection.linear_signal(ctr, 60.0, -1e-3, prof, S, c)
        ex, _, conv = injection.exact_signal(ctr, 60.0, -1e-3, prof, S, c)
        assert conv.all()
        m = np.abs(lin) > 1e-3 * np.abs(lin).max()
        assert np.allclose(ex[m], lin[m], rtol=2e-2, atol=1e-7), prof


def test_detection_probability_formula():
    from pvscan.scan import detection_probability, amplitude_for_probability
    assert abs(detection_probability(5.0, 1.0, 25.0) - 0.5) < 1e-6
    assert abs(detection_probability(amplitude_for_probability(0.9, 0.3, 27.0), 0.3, 27.0) - 0.9) < 1e-4


def test_full_scan_matches_single_scans():
    rng = np.random.default_rng(5)
    N = 40
    B = rng.standard_normal((N, N))
    C = B @ B.T / N + np.eye(N) * 0.2
    sc_ = scan.Scanner(C)
    T1, T2 = rng.standard_normal((30, N)), rng.standard_normal((20, N))
    grids = {1.0: np.arange(30)[:, None] * np.ones(3), 2.0: np.arange(20)[:, None] * np.ones(3)}
    makers = {1.0: lambda cs: T1[cs[:, 0].astype(int)], 2.0: lambda cs: T2[cs[:, 0].astype(int)]}
    Rw = rng.standard_normal((N, 6))
    out = scan.full_scan(sc_, makers, grids, Rw, chunk=7)
    _, A1, d1 = sc_.scan(T1, Rw=Rw)
    _, A2, d2 = sc_.scan(T2, Rw=Rw)
    dall = np.vstack([d1, d2])
    assert np.allclose(out['dchi2'], dall.max(0))
    assert np.allclose(out['max_by_scale'][1.0], d1.max(0))


def test_spherical_collapse_limits():
    """Linear limit, EdS turnaround (9 pi^2/16 - 1) and EdS empty-void outflow (H r / 2)."""
    from pvscan.nonlinear import SphericalCollapse
    for Om in [1.0, 0.3]:
        c = FlatLCDM(Om=Om)
        sc_ = SphericalCollapse(c)
        for z in [0.0, 0.1]:
            for d in [1e-3, -1e-3]:
                assert abs(float(sc_.g(d, z)) / (-float(c.f(z)) * d / 3) - 1) < 1e-3
        assert float(sc_.g(10.0, 0.0)) > -float(c.f(0.0)) * 10.0 / 3     # infall slower than linear
        assert float(sc_.g(-0.9, 0.0)) > -float(c.f(0.0)) * -0.9 / 3     # outflow faster than linear
        if Om == 1.0:
            assert abs(sc_.turnaround_contrast(0.0) - (9 * np.pi ** 2 / 16 - 1)) < 0.02
            assert abs(float(sc_.g(-0.999, 0.0)) - 0.5) < 0.01


def test_nonlinear_velocity_and_mass_helpers():
    from pvscan.nonlinear import SphericalCollapse
    c, _, _ = setup()
    sc_ = SphericalCollapse(c)
    x = np.linspace(1, 300, 50)
    for prof in ['exp_void', 'comp_tophat']:
        lin = profiles.radial_velocity(x, 60.0, 1e-4, 0.05, c, prof)
        nl = profiles.radial_velocity(x, 60.0, 1e-4, 0.05, c, prof, dynamics=sc_)
        assert np.allclose(nl, lin, rtol=2e-3, atol=1e-9)
        A = profiles.amplitude_for_mass(1e16, 40.0, prof, c)
        assert abs(profiles.excess_mass(A, 40.0, prof, c) / 1e16 - 1) < 1e-12


def test_batched_exact_templates_match_single():
    from pvscan.data import SNSample
    from pvscan.nonlinear import SphericalCollapse
    from pvscan import injection
    c, _, _ = setup()
    S = SNSample(c)
    sc_ = SphericalCollapse(c)
    rng = np.random.default_rng(2)
    ctrs = S.pos[rng.choice(S.N, 4)] + rng.normal(0, 20, (4, 3))
    for prof, R, A in [('comp_tophat', 20.0, 10.0), ('exp_void', 80.0, -0.9), ('comp_tophat', 40.0, 3.0)]:
        for dyn in [None, sc_]:
            T, nmulti = templates.exact_templates(ctrs, R, A, S.z, S.nhat, c, prof, dyn)
            for i in range(4):
                if nmulti[i]:
                    continue
                ref, _, _ = injection.exact_signal(ctrs[i], R, A, prof, S, c, dynamics=dyn)
                assert np.abs(T[i] - ref).max() < 2e-4, (prof, R, A, np.abs(T[i] - ref).max())


def test_phenom_templates_and_equivalents():
    from pvscan import phenom
    c, P, V = setup()
    rng = np.random.default_rng(5)
    ctr = np.array([800.0, 300.0, 200.0])
    chat = ctr / np.linalg.norm(ctr)
    R = 50.0
    # SNe exactly on the central line of sight: blip peaks at 1 at the centre, wiggle is
    # +1 at s = -R (near side, void-like for A > 0) and -1 at s = +R
    s = np.array([-R, 0.0, R])
    pos = ctr + s[:, None] * chat
    assert np.allclose(phenom.templates(ctr, R, 'blip', pos)[0], np.exp(-0.5 * (s / R) ** 2))
    assert np.allclose(phenom.templates(ctr, R, 'wiggle', pos)[0], [1.0, 0.0, -1.0])
    # global templates depend only on comoving distance; zero beyond REACH * R
    far = rng.normal(size=(20, 3))
    far = far / np.linalg.norm(far, axis=1)[:, None] * (np.linalg.norm(ctr) + rng.uniform(-200, 200, (20, 1)))
    g = phenom.templates(np.array([np.linalg.norm(ctr), 0, 0]), R, 'gwiggle', far)[0]
    ds = np.linalg.norm(far, axis=1) - np.linalg.norm(ctr)
    ref = -(ds / R) * np.exp(0.5) * np.exp(-0.5 * (ds / R) ** 2) * (np.abs(ds) <= phenom.REACH * R)
    assert np.allclose(g, ref)
    # velocity equivalent inverts the linear response
    for z in [0.2, 0.7]:
        v = phenom.velocity_equivalent(0.01, z, c)
        assert abs(v * c.dmu_dzpec(z) / C_KMS - 0.01) < 1e-12
    # bulk-flow yardstick -> sigma_1d as R -> 0; falls with R; monopole small for large shells
    r = phenom.LCDMRarity(c, P)
    assert abs(r.sigma_bulk(1e-3, 0.0) / V.sigma_1d(0.0) - 1) < 5e-3
    assert r.sigma_bulk(200.0, 0.3) < r.sigma_bulk(50.0, 0.3)
    assert r.sigma_mono(2000.0, 50.0, 0.5) < r.sigma_bulk(50.0, 0.5)
    # wiggle contrast: outflow speed (1/3) f a H |dbar| R
    z, Rw, dbar = 0.3, 100.0, -0.2
    vout = -(1 / 3.0) * c.f(z) * c.H(z) / (1 + z) * dbar * Rw
    assert abs(r.wiggle_contrast(vout, Rw, z) - dbar) < 1e-12


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print('PASS', t.__name__)
    print('All %d tests passed.' % len(tests))
