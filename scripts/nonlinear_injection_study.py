"""
How much does NONLINEAR dynamics change what the (linear-template) scan can detect?

For realistic structures -- voids at A = -0.8 / -0.95 and overdensities specified by MASS
(cluster to supercluster scales) -- inject the exact kinematic signal (self-consistent z,
exact delta-mu) twice with the SAME noise draw:
    lin : velocities from linear theory, A taken as the linear contrast
    nl  : velocities from spherical collapse, A taken as the present-day nonlinear contrast
          (which is what a galaxy survey or a mass estimate would quote)
and run both through the full linear multi-scale scan (low-z Pantheon+, nominal offsets).

Positions: 'best'    = drawn from the 2% most sensitive map points at that scale
           'typical' = drawn uniformly from map points within 150 Mpc having SNe in reach
Detection: global max dchi2 > 99.7% null threshold AND recovered centre within R_true + R_rec.

Requires the map CSVs and summaries from scripts/build_sensitivity_map.py.
Run: .venv/bin/python scripts/nonlinear_injection_study.py [--npos 40]
"""
import argparse
import os
import re
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pvscan.cosmology import FlatLCDM
from pvscan.powerspec import LinearPower
from pvscan.velcov import VelocityCovariance
from pvscan.data import SNSample
from pvscan.scan import Scanner, full_scan, detection_probability
from pvscan.nonlinear import SphericalCollapse
from pvscan import templates, injection, profiles

p = argparse.ArgumentParser()
p.add_argument('--profiles', default='comp_tophat,exp_void')
p.add_argument('--npos', type=int, default=40)
p.add_argument('--seed', type=int, default=11)
args = p.parse_args()
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'pvscan')
MAPDIR = os.path.join(BASE, 'sensmap')
T0 = time.time()

cosmo = FlatLCDM()
V = VelocityCovariance(cosmo, LinearPower(cosmo), A_max=1500.0, nA=1501)
S = SNSample(cosmo)
SC = SphericalCollapse(cosmo)
chi_max = float(cosmo.chi(0.15)) + 50.0
scales = [10.0, 20.0, 40.0, 80.0, 160.0]

# (label, R, kind, value): kind 'A' = contrast, 'M' = excess mass inside R [Msun]
SCEN = [('void A=-0.8', 80.0, 'A', -0.8), ('void A=-0.8', 160.0, 'A', -0.8), ('void A=-0.95', 160.0, 'A', -0.95),
        ('M=1e15', 10.0, 'M', 1e15), ('M=3e15', 10.0, 'M', 3e15),
        ('M=3e15', 20.0, 'M', 3e15), ('M=1e16', 20.0, 'M', 1e16),
        ('M=1e16', 40.0, 'M', 1e16), ('M=3e16', 40.0, 'M', 3e16), ('M=1e17', 40.0, 'M', 1e17),
        ('M=3e16', 80.0, 'M', 3e16), ('M=1e17', 80.0, 'M', 1e17)]

lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


for prof in args.profiles.split(','):
    summ = open(os.path.join(MAPDIR, f'summary_{prof}_nominal.txt')).read()
    thr = float(re.search(r'99\.7% ([\d.]+)', summ).group(1))
    d = np.loadtxt(os.path.join(MAPDIR, f'sensmap_{prof}_nominal.csv.gz'), delimiter=',')
    mapR, mapXYZ, mapD, mapS = d[:, 9], d[:, 0:3], d[:, 3], d[:, 12]
    sc = Scanner(S.total_cov(V, survey_offsets='nominal'))
    makers = {R: (lambda cs, R=R: templates.mu_templates(cs, R, S.pos, S.nhat, S.z, cosmo, prof)) for R in scales}
    grids = {R: templates.center_grid(S.pos, R, min_sn=3, profile=prof, chi_max=chi_max) for R in scales}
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
                for dyn, dobj in [('lin', None), ('nl', SC)]:
                    sig, _, conv = injection.exact_signal(c, R, A, prof, S, cosmo, dynamics=dobj)
                    cols.append(noise + sc.whiten(sig))
                    meta.append((si, pos_type, dyn, A, c, R, mapS[idx], conv.mean()))
    print(f'[{time.time() - T0:.0f}s] {prof}: {len(cols)} injections built', flush=True)
    res = full_scan(sc, makers, grids, np.column_stack(cols))
    det = res['dchi2'] > thr
    mc = np.array([m[4] for m in meta]); mRt = np.array([m[5] for m in meta])
    ok = det & (np.linalg.norm(res['center'] - mc, axis=1) < mRt + res['R'])
    say(f'\n=== scan profile {prof}, nominal offsets, threshold dchi2 > {thr:.1f}; {args.npos} positions each ===')
    say(f'{"structure":>14} {"R":>4} {"A":>7} {"pos":>8} {"P_pred(lin)":>11} {"det lin":>8} {"det nl":>7} '
        f'{"A_rec lin":>9} {"A_rec nl":>9} {"conv nl":>7}')
    for si, (lab, R, kind, val) in enumerate(SCEN):
        for pos_type in ['best', 'typical']:
            sel = {dyn: np.array([(m[0] == si) and (m[1] == pos_type) and (m[2] == dyn) for m in meta])
                   for dyn in ['lin', 'nl']}
            A = meta[np.where(sel['lin'])[0][0]][3]
            sA = np.array([m[6] for m, s in zip(meta, sel['lin']) if s])
            ppred = detection_probability(A, sA, thr).mean()
            arec = {dyn: (np.median(res['A'][sel[dyn] & ok & (res['R'] == R)])
                          if (sel[dyn] & ok & (res['R'] == R)).any() else np.nan) for dyn in sel}
            conv = np.mean([m[7] for m, s in zip(meta, sel['nl']) if s])
            say(f'{lab:>14} {R:4.0f} {A:+7.2f} {pos_type:>8} {ppred:11.2f} {ok[sel["lin"]].mean():8.2f} '
                f'{ok[sel["nl"]].mean():7.2f} {arec["lin"]:+9.2f} {arec["nl"]:+9.2f} {conv:7.3f}')
    print(f'[{time.time() - T0:.0f}s] {prof} done', flush=True)

say('\nP_pred(lin): analytic prediction for a LINEAR-dynamics structure of contrast A at those positions.')
say('det: fraction detected (global threshold) with centre within R_true + R_rec; same noise for lin and nl.')
say('A_rec: median recovered linear-template amplitude when detected at the true scale.')
say('conv nl: fraction of SNe whose self-consistent redshift solution converged (nonlinear injection).')
open(os.path.join(BASE, 'nonlinear_injection_study.txt'), 'w').write('\n'.join(lines) + '\n')
