"""
First pvscan test on the low-z Pantheon+ footprint (0.01 < zCMB < 0.15).

BLIND: the real residuals are NOT scanned here. Everything uses SN positions and
errors only (sensitivity), or LCDM Gaussian mocks (null and injection-recovery).

Outputs (plots/pvscan/):
  sensitivity_<profile>.pdf   3-sigma detectable |A| vs distance, per scale R
  null_maxdchi2.pdf           distribution of the max dchi2 over the full scan, per R and global
  summary_<profile>.txt       numbers

Run:  .venv/bin/python scripts/run_sensitivity_and_injection.py [--profile exp_void] [--nmock 500]
"""
import argparse
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pvscan.cosmology import FlatLCDM
from pvscan.powerspec import LinearPower
from pvscan.velcov import VelocityCovariance
from pvscan.data import SNSample
from pvscan.scan import Scanner, scan_in_chunks
from pvscan import templates, mocks

p = argparse.ArgumentParser()
p.add_argument('--profile', default='exp_void')
p.add_argument('--nmock', type=int, default=500)
p.add_argument('--offsets', default='nominal', choices=['nominal', 'inflated', 'free'])
p.add_argument('--scales', default='10,20,40,80,160')
p.add_argument('--seed', type=int, default=20261209)
args = p.parse_args()

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'pvscan')
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(args.seed)
scales = [float(s) for s in args.scales.split(',')]
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


t0 = time.time()
cosmo = FlatLCDM()
V = VelocityCovariance(cosmo, LinearPower(cosmo), A_max=1500.0, nA=1501)
S = SNSample(cosmo)
C = S.total_cov(V, survey_offsets=args.offsets)
sc = Scanner(C)
chi_max = float(cosmo.chi(0.15)) + 50.0
say(f'profile={args.profile} offsets={args.offsets} N={S.N} (unique {len(np.unique(S.cid))}) nmock={args.nmock}')

make = {R: (lambda cs, R=R: templates.mu_templates(cs, R, S.pos, S.nhat, S.z, cosmo, args.profile)) for R in scales}
grids = {}
for R in scales:
    grids[R] = templates.center_grid(S.pos, R, min_sn=3, profile=args.profile, chi_max=chi_max)
    say(f'R={R:5.0f} Mpc: {len(grids[R])} trial centres (spacing R/2)')

# ---------------------------------------------------------------- 1. sensitivity
say('\n=== 1. Sensitivity (data-independent): 3-sigma detectable |A| ===')
say('A = central density contrast; physical voids need A >= -1; linear theory needs |A| <~ 1.')
sens = {}
dist_edges = np.array([0, 100, 200, 300, 400, 500, 700])
fig, ax = plt.subplots(figsize=(7, 4.5))
for R in scales:
    sA, _, _ = scan_in_chunks(sc, make[R], grids[R])
    sens[R] = sA
    dist = np.linalg.norm(grids[R], axis=1)
    best = [np.min(3 * sA[(dist >= a) & (dist < b)]) if np.any((dist >= a) & (dist < b)) else np.nan
            for a, b in zip(dist_edges[:-1], dist_edges[1:])]
    frac = {thr: np.mean(3 * sA < thr) for thr in [1.0, 0.5, 0.3]}
    say(f'R={R:5.0f}: best 3sig|A|={np.min(3*sA):.3f}, median={np.median(3*sA):.2f}; '
        f'fraction of trial centres with 3sig|A|<1: {frac[1.0]:.3f}, <0.5: {frac[0.5]:.3f}, <0.3: {frac[0.3]:.3f}')
    say('        best 3sig|A| by centre distance [Mpc] ' +
        ', '.join(f'{a}-{b}: {v:.2f}' for a, b, v in zip(dist_edges[:-1], dist_edges[1:], best)))
    mids = 0.5 * (dist_edges[:-1] + dist_edges[1:])
    ax.plot(mids, best, 'o-', label=f'R = {R:.0f} Mpc')
ax.axhline(1.0, color='k', ls='--', lw=1)
ax.text(10, 1.05, 'empty void (A = -1)', fontsize=8)
ax.set_yscale('log')
ax.set_xlabel('distance of structure centre [comoving Mpc]')
ax.set_ylabel(r'best 3$\sigma$ detectable $|A|$ (central $\delta$)')
ax.set_title(f'Pantheon+ low-z sensitivity ({args.profile}, offsets {args.offsets})')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, f'sensitivity_{args.profile}_{args.offsets}.pdf'))

# ---------------------------------------------------------------- 2+3. null and injections, one pass
# All residual sets (null mocks + every injection case) are scanned together, so each
# template is built once.
Zw, _ = mocks.gaussian_mocks(sc, args.nmock, rng)           # whitened LCDM mocks
n_inj = min(200, args.nmock)
cases = []                                                   # (R_true, nsig, ctr, A_true, column slice)
blocks = [Zw]
col = args.nmock
for R_true in [s_ for s_ in scales if s_ >= 40]:
    i_best = np.argmin(sens[R_true])
    ctr = grids[R_true][i_best]
    t_true_w = sc.whiten(make[R_true](ctr[None, :])[0])
    for nsig in [5.0, 8.0]:
        A_true = -nsig * sens[R_true][i_best]
        blocks.append(Zw[:, :n_inj] + t_true_w[:, None] * A_true)
        cases.append((R_true, nsig, ctr, A_true, slice(col, col + n_inj)))
        col += n_inj
Rw_all = np.hstack(blocks)
K = Rw_all.shape[1]
best_d = np.full(K, -np.inf)
best_R = np.zeros(K)
best_c = np.zeros((K, 3))
best_A = np.zeros(K)
maxd = {}
for R in scales:
    _, A, d = scan_in_chunks(sc, make[R], grids[R], Rw=Rw_all)
    j = d.argmax(0)
    dj = d[j, np.arange(K)]
    maxd[R] = dj[:args.nmock]
    upd = dj > best_d
    best_d[upd], best_R[upd] = dj[upd], R
    best_c[upd] = grids[R][j[upd]]
    best_A[upd] = A[j[upd], np.arange(K)[upd]]
    del A, d

say('\n=== 2. LCDM Gaussian null: max dchi2 over the full scan ===')
for R in scales:
    say(f'R={R:5.0f}: max dchi2 median {np.median(maxd[R]):.1f}, 95% {np.quantile(maxd[R], .95):.1f}, '
        f'99% {np.quantile(maxd[R], .99):.1f}  (single-template 3sig = 9)')
glob = best_d[:args.nmock]
thr95, thr997 = np.quantile(glob, 0.95), np.quantile(glob, 0.997)
say(f'GLOBAL max over all scales: median {np.median(glob):.1f}, 95% {thr95:.1f}, 99.7% {thr997:.1f}'
    f'  (=> local significance needed for global 3sig ~ {np.sqrt(thr997):.1f} sigma)')
fig, ax = plt.subplots(figsize=(7, 4.5))
bins = np.linspace(0, max(40, glob.max() + 2), 60)
for R in scales:
    ax.hist(maxd[R], bins, histtype='step', label=f'R = {R:.0f}')
ax.hist(glob, bins, histtype='step', color='k', lw=2, label='global')
ax.axvline(thr95, color='k', ls='--', lw=1)
ax.set_xlabel(r'max $\Delta\chi^2$ over scan')
ax.set_ylabel('mocks')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, f'null_maxdchi2_{args.profile}_{args.offsets}.pdf'))

say('\n=== 3. Injection-recovery (linear injection of a void at the most sensitive spot) ===')
for R_true, nsig, ctr, A_true, sl in cases:
    bR, bc, bA, bd = best_R[sl], best_c[sl], best_A[sl], best_d[sl]
    right = bR == R_true
    say(f'R_true={R_true:.0f} Mpc at {np.linalg.norm(ctr):.0f} Mpc, A_true={A_true:+.2f} ({nsig:.0f} sigma_A): '
        f'detected (global 99.7%) {np.mean(bd > thr997):.2f}; right scale {right.mean():.2f}; '
        f'centre within R_true {np.mean(np.linalg.norm(bc - ctr, axis=1) < R_true):.2f}; '
        f'median A_rec at right scale {np.median(bA[right]) if right.any() else np.nan:+.2f}')

say(f'\nruntime {time.time() - t0:.0f} s')
with open(os.path.join(OUT, f'summary_{args.profile}_{args.offsets}.txt'), 'w') as fh:
    fh.write('\n'.join(log) + '\n')
