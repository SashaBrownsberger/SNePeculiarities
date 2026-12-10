"""
Nonlinear template-bank scan vs the linear scan (BLIND: mocks and injections only).

Bank: for each scale R and bank contrast A_k (nonlinear, present-day), the template is the
EXACT signal of a spherical-collapse structure (self-consistent z, exact delta-mu) at every
grid centre; each template gets a free amplitude multiplier beta (analytic, as in the linear
scan), so the bank is a set of SHAPES. A_fit = beta * A_k; beta ~ 1 means the shape and the
amplitude agree. Bank contrasts are limited to excess mass <= 5e17 Msun inside R.

Standard process:
  1. LCDM Gaussian null (nmock whitened mocks) through BOTH detectors -> global 99.7% thresholds
     (the bank has more trials, so its threshold is higher).
  2. Injection-recovery with REALISTIC (nonlinear-dynamics, exact-kinematics) structures, the
     same scenarios, positions and noise draws as scripts/nonlinear_injection_study.py.
  3. Compare detection rates (global threshold + centre within R_true + R_rec).

Run: .venv/bin/python scripts/run_nonlinear_bank.py [--profiles comp_tophat,exp_void]
"""
import argparse
import os
import re
import sys
import time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pvscan.cosmology import FlatLCDM
from pvscan.powerspec import LinearPower
from pvscan.velcov import VelocityCovariance
from pvscan.data import SNSample
from pvscan.scan import Scanner, full_scan
from pvscan.nonlinear import SphericalCollapse
from pvscan import templates, injection, profiles

p = argparse.ArgumentParser()
p.add_argument('--profiles', default='comp_tophat,exp_void')
p.add_argument('--nmock', type=int, default=1000)
p.add_argument('--npos', type=int, default=40)
p.add_argument('--bank_A', default='-0.95,-0.8,-0.5,0.5,1,3,10,30')
p.add_argument('--max_mass', type=float, default=5e17)
p.add_argument('--seed', type=int, default=11)
args = p.parse_args()
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'pvscan')
MAPDIR = os.path.join(BASE, 'sensmap')
T0 = time.time()
lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


cosmo = FlatLCDM()
V = VelocityCovariance(cosmo, LinearPower(cosmo), A_max=1500.0, nA=1501)
S = SNSample(cosmo)
SC = SphericalCollapse(cosmo)
chi_max = float(cosmo.chi(0.15)) + 50.0
scales = [10.0, 20.0, 40.0, 80.0, 160.0]
bankA = [float(a) for a in args.bank_A.split(',')]
tree_obs = cKDTree(cosmo.chi(S.z)[:, None] * S.nhat)
SCEN = [('void A=-0.8', 80.0, 'A', -0.8), ('void A=-0.8', 160.0, 'A', -0.8), ('void A=-0.95', 160.0, 'A', -0.95),
        ('M=1e15', 10.0, 'M', 1e15), ('M=3e15', 10.0, 'M', 3e15),
        ('M=3e15', 20.0, 'M', 3e15), ('M=1e16', 20.0, 'M', 1e16),
        ('M=1e16', 40.0, 'M', 1e16), ('M=3e16', 40.0, 'M', 3e16), ('M=1e17', 40.0, 'M', 1e17),
        ('M=3e16', 80.0, 'M', 3e16), ('M=1e17', 80.0, 'M', 1e17)]

for prof in args.profiles.split(','):
    sc = Scanner(S.total_cov(V, survey_offsets='nominal'))
    grids = {R: templates.center_grid(S.pos, R, min_sn=3, profile=prof, chi_max=chi_max) for R in scales}
    lin_makers = {R: (lambda cs, R=R: templates.mu_templates(cs, R, S.pos, S.nhat, S.z, cosmo, prof)) for R in scales}
    multi = {}

    def make_bank(cs, R, A):
        T, nm = templates.exact_templates(cs, R, A, S.z, S.nhat, cosmo, prof, SC, sn_tree=tree_obs)
        multi[(R, A)] = multi.get((R, A), 0) + int((nm > 0).sum())
        return T
    bank = {(R, A): (lambda cs, R=R, A=A: make_bank(cs, R, A)) for R in scales for A in bankA
            if abs(profiles.excess_mass(A, R, prof, cosmo)) <= args.max_mass}
    n_templates = sum(len(grids[k[0]]) for k in bank)

    # columns: null mocks, then nonlinear injections (same draws as nonlinear_injection_study.py)
    d = np.loadtxt(os.path.join(MAPDIR, f'sensmap_{prof}_nominal.csv.gz'), delimiter=',')
    mapR, mapXYZ, mapD, mapS = d[:, 9], d[:, 0:3], d[:, 3], d[:, 12]
    rng = np.random.default_rng(args.seed)
    cols, meta = [], []
    for si, (lab, R, kind, val) in enumerate(SCEN):
        A = val if kind == 'A' else profiles.amplitude_for_mass(val, R, prof, cosmo)
        m = (mapR == R) & np.isfinite(mapS)
        best = np.where(m & (mapS <= np.quantile(mapS[m], 0.02)))[0]
        typ = np.where(m & (mapD < 150.0))[0]
        for pos_type, pool in [('best', best), ('typical', typ)]:
            for idx in rng.choice(pool, args.npos):
                c = mapXYZ[idx] + rng.uniform(-12.5, 12.5, 3)
                noise = rng.standard_normal(S.N)
                sig, _, _ = injection.exact_signal(c, R, A, prof, S, cosmo, dynamics=SC)
                cols.append(noise + sc.whiten(sig))
                meta.append((si, pos_type, A, c, R))
    nrng = np.random.default_rng(args.seed + 1000)
    Rw = np.column_stack([nrng.standard_normal((S.N, args.nmock))] + [np.column_stack(cols)])
    say(f'\n=== {prof}: bank of {len(bank)} (R, A) shapes, {n_templates} templates '
        f'(linear scan: {sum(len(g) for g in grids.values())}); {args.nmock} mocks + {len(cols)} injections ===')

    res = {}
    for name, makers in [('linear', lin_makers), ('bank', bank)]:
        t = time.time()
        res[name] = full_scan(sc, makers, grids, Rw)
        glob = res[name]['dchi2'][:args.nmock]
        res[name]['thr'] = np.quantile(glob, 0.997)
        say(f'{name:>6}: null max dchi2 median {np.median(glob):.1f}, 95% {np.quantile(glob, .95):.1f}, '
            f'99.7% {res[name]["thr"]:.1f}  ({time.time() - t:.0f}s)')
    say('bank shapes with multi-valued SNe (centres): ' +
        ', '.join(f'R={k[0]:.0f},A={k[1]:+g}: {v}' for k, v in multi.items() if v))

    mc = np.array([m[3] for m in meta]); mRt = np.array([m[4] for m in meta])
    det = {}
    for name in res:
        r = res[name]
        dd, cc, RR = r['dchi2'][args.nmock:], r['center'][args.nmock:], r['R'][args.nmock:]
        det[name] = (dd > r['thr']) & (np.linalg.norm(cc - mc, axis=1) < mRt + RR)
    kb = res['bank']['key'][args.nmock:]
    keys = res['bank']['keys']
    say(f'{"structure":>14} {"R":>4} {"A_true":>7} {"pos":>8} {"linear":>7} {"bank":>6}   '
        f'bank recovered (median R, A_bank, A_fit) when detected')
    for si, (lab, R, kind, val) in enumerate(SCEN):
        for pos_type in ['best', 'typical']:
            sel = np.array([(m[0] == si) and (m[1] == pos_type) for m in meta])
            A = meta[np.where(sel)[0][0]][2]
            hit = sel & det['bank']
            rec = ''
            if hit.any():
                vals, cnt = np.unique(kb[hit], return_counts=True)
                Rm, Am = keys[vals[cnt.argmax()]]
                beta = res['bank']['A'][args.nmock:][hit]
                Ab = np.array([keys[k][1] for k in kb[hit]])
                rec = (f'most common shape R {Rm:.0f}, A_bank {Am:+g} ({cnt.max()}/{hit.sum()}); '
                       f'median A_fit {np.median(beta * Ab):+.2f}')
            say(f'{lab:>14} {R:4.0f} {A:+7.2f} {pos_type:>8} {det["linear"][sel].mean():7.2f} '
                f'{det["bank"][sel].mean():6.2f}   {rec}')
    say(f'[{time.time() - T0:.0f}s] {prof} done')

say('\nDetection: global max dchi2 > own 99.7% null threshold AND recovered centre within R_true + R_rec.')
say('Injections: nonlinear (spherical-collapse) dynamics, exact kinematics; A_true is the nonlinear contrast.')
open(os.path.join(BASE, 'nonlinear_bank_results.txt'), 'w').write('\n'.join(lines) + '\n')
