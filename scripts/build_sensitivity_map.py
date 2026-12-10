"""
3D sensitivity map + injection validation for the low-z Pantheon+ structure scan.

For each profile and survey-offset treatment:
  1. LCDM Gaussian null (nmock whitened mocks) through the FULL multi-scale scan
     -> global thresholds on max dchi2 (95%, 99.7%).
  2. 3D map on a uniform comoving grid (spacing --spacing Mpc, out to chi(z=0.15)+50 Mpc):
     for each grid point and scale R, sigma_A (data-independent), and from it the
     |A| detectable at 3 sigma locally and at 50% / 90% probability against the GLOBAL
     99.7% threshold (analytic: P = Phi(|A|/sigma_A - sqrt(thr))), and P(detect) for an
     empty void (A = -1) and for |A| = 0.5.
     Grid points with < 3 SNe within the profile's reach are kept, with NaN sensitivity.
  3. Validation (offset treatments in --validate): injections at RANDOM positions
     (uniform in volume, >= 3 SNe within reach), at amplitudes giving predicted P =
     0.1 / 0.5 / 0.9, alternating voids and overdensities, with INDEPENDENT noise draws.
     Three kinds:
        linear   : A * template (same model as the scan)
        exact    : self-consistent z_cos (G1) + exact delta-mu
        mismatch : the OTHER profile shape, scaled to the same predicted P using its own
                   matched sigma_A; scanned with this profile's templates only
     "correct" detection = global max dchi2 > thr99.7 AND recovered centre within R_true.

Outputs (plots/pvscan/sensmap/):
  sensmap_<profile>_<offsets>.csv.gz      one row per (grid point, scale); '#' header
  sensmap_sky_<profile>_<offsets>.png     sky maps of A_50 in distance shells
  validation_<profile>_<offsets>.png/.txt predicted vs observed detection rates
  summary_<profile>_<offsets>.txt

Run: .venv/bin/python scripts/build_sensitivity_map.py
"""
import argparse
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pvscan.cosmology import FlatLCDM
from pvscan.powerspec import LinearPower
from pvscan.velcov import VelocityCovariance
from pvscan.data import SNSample
from pvscan.scan import Scanner, full_scan, detection_probability, amplitude_for_probability
from pvscan import templates, injection
from pvscan.profiles import EXTENT

p = argparse.ArgumentParser()
p.add_argument('--profiles', default='exp_void,comp_tophat')
p.add_argument('--offsets', default='nominal,free')
p.add_argument('--validate', default='nominal', help='offset treatments to run injections for')
p.add_argument('--scales', default='10,20,40,80,160')
p.add_argument('--inj_scales', default='20,40,80,160')
p.add_argument('--nmock', type=int, default=1000)
p.add_argument('--ninj', type=int, default=100, help='random positions per scale (x3 p-levels x3 kinds)')
p.add_argument('--spacing', type=float, default=25.0)
p.add_argument('--seed', type=int, default=20261209)
args = p.parse_args()

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'pvscan', 'sensmap')
os.makedirs(OUT, exist_ok=True)
scales = [float(s) for s in args.scales.split(',')]
inj_scales = [float(s) for s in args.inj_scales.split(',')]
PLEVELS = [0.1, 0.5, 0.9]
KINDS = ['linear', 'mismatch', 'linear_s', 'exact']
OTHER = {'exp_void': 'comp_tophat', 'comp_tophat': 'exp_void'}
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


cosmo = FlatLCDM()
V = VelocityCovariance(cosmo, LinearPower(cosmo), A_max=1500.0, nA=1501)
S = SNSample(cosmo)
tree = cKDTree(S.pos)
chi_max = float(cosmo.chi(0.15)) + 50.0

# ---------------- uniform 3D map grid and its coordinates
ax1 = np.arange(-np.floor(chi_max / args.spacing) * args.spacing, chi_max + 1e-6, args.spacing)
G = np.stack(np.meshgrid(ax1, ax1, ax1, indexing='ij'), -1).reshape(-1, 3)
G = G[np.linalg.norm(G, axis=1) <= chi_max]
G_d = np.linalg.norm(G, axis=1)
G_hat = G / np.maximum(G_d, 1e-9)[:, None]
G_ra = np.degrees(np.arctan2(G_hat[:, 1], G_hat[:, 0])) % 360
G_dec = np.degrees(np.arcsin(np.clip(G_hat[:, 2], -1, 1)))
EQ2GAL = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                   [0.4941094279, -0.4448296300, 0.7469822445],
                   [-0.8676661490, -0.1980763734, 0.4559837762]])
_gc = EQ2GAL @ np.array([np.cos(np.radians(-28.936)) * np.cos(np.radians(266.405)),
                         np.cos(np.radians(-28.936)) * np.sin(np.radians(266.405)), np.sin(np.radians(-28.936))])
assert abs(np.degrees(np.arcsin(_gc[2]))) < 0.1 and abs((np.degrees(np.arctan2(_gc[1], _gc[0])) + 180) % 360 - 180) < 0.1
gal = G_hat @ EQ2GAL.T
G_l = np.degrees(np.arctan2(gal[:, 1], gal[:, 0])) % 360
G_b = np.degrees(np.arcsin(np.clip(gal[:, 2], -1, 1)))
G_z = cosmo.z_of_chi(G_d)
log(f'map grid: {len(G)} points, spacing {args.spacing} Mpc, radius {chi_max:.0f} Mpc')


def sigma_A_at(sc, centers, R, prof, chunk=4000):
    out = np.empty(len(centers))
    for s in range(0, len(centers), chunk):
        T = templates.mu_templates(centers[s:s + chunk], R, S.pos, S.nhat, S.z, cosmo, prof)
        b = (sc.whiten(T.T) ** 2).sum(0)
        with np.errstate(divide='ignore'):
            out[s:s + chunk] = np.where(b > 0, 1.0 / np.sqrt(b), np.inf)
    return out


def random_ball(n, rng):
    pts = rng.uniform(-chi_max, chi_max, (int(n * 2.2) + 10, 3))
    return pts[np.linalg.norm(pts, axis=1) <= chi_max][:n]


def aitoff_xy(ra, dec):
    lon = (np.asarray(ra) + 180.0) % 360.0 - 180.0
    return -np.radians(lon), np.radians(dec)


for prof in args.profiles.split(','):
    makers = {R: (lambda cs, R=R, prof=prof: templates.mu_templates(cs, R, S.pos, S.nhat, S.z, cosmo, prof))
              for R in scales}
    grids = {R: templates.center_grid(S.pos, R, min_sn=3, profile=prof, chi_max=chi_max) for R in scales}
    for off in args.offsets.split(','):
        tag = f'{prof}_{off}'
        summ = [f'profile={prof} offsets={off} N_SN={S.N} nmock={args.nmock} map spacing={args.spacing} Mpc',
                'scan grid centres: ' + ', '.join(f'R={R:.0f}: {len(grids[R])}' for R in scales)]
        sc = Scanner(S.total_cov(V, survey_offsets=off))
        rng = np.random.default_rng(args.seed)

        # ---- 1. null
        res0 = full_scan(sc, makers, grids, rng.standard_normal((S.N, args.nmock)))
        glob = res0['dchi2']
        thr95, thr997 = np.quantile(glob, 0.95), np.quantile(glob, 0.997)
        summ.append(f'NULL global max dchi2: median {np.median(glob):.1f}, 95% {thr95:.1f}, 99.7% {thr997:.1f} '
                    f'(local significance needed for global 3 sigma: {np.sqrt(thr997):.2f} sigma)')
        log(f'{tag}: null done, thr99.7 = {thr997:.1f}')

        # ---- 2. 3D map
        cols, names = [G[:, 0], G[:, 1], G[:, 2], G_d, G_z, G_ra, G_dec, G_l, G_b], \
            ['x_eq_Mpc', 'y_eq_Mpc', 'z_eq_Mpc', 'dist_Mpc', 'z_cos', 'ra_deg', 'dec_deg', 'l_deg', 'b_deg']
        blocks, sA_map = [], {}
        summ.append('\nMAP: fraction of the z<0.15 sphere volume where a structure is detected with P >= 50% '
                    '(global 99.7% threshold)')
        summ.append(f'{"R":>5} {"|A|=1 all":>10} {"|A|=1 <200Mpc":>15} {"|A|=0.5 all":>12} '
                    f'{"best A_50":>10} {"median A_50 (<200 Mpc)":>23}')
        for R in scales:
            sA = sigma_A_at(sc, G, R, prof)
            n_reach = tree.query_ball_point(G, EXTENT[prof] * R, return_length=True, workers=-1)
            n_core = tree.query_ball_point(G, R, return_length=True, workers=-1)
            sA = np.where(n_reach >= 3, sA, np.nan)
            sA_map[R] = sA
            A50 = amplitude_for_probability(0.5, sA, thr997)
            A90 = amplitude_for_probability(0.9, sA, thr997)
            P1 = detection_probability(1.0, sA, thr997)
            P05 = detection_probability(0.5, sA, thr997)
            blocks.append(np.column_stack(cols + [np.full(len(G), R), n_reach, n_core, sA, 3 * sA, A50, A90, P1, P05]))
            near = G_d < 200
            summ.append(f'{R:5.0f} {np.mean(np.nan_to_num(P1) >= .5):10.4f} {np.mean(np.nan_to_num(P1[near]) >= .5):15.4f} '
                        f'{np.mean(np.nan_to_num(P05) >= .5):12.4f} {np.nanmin(A50):10.3f} {np.nanmedian(A50[near]):23.2f}')
            log(f'{tag}: map R={R:.0f} done')
        hdr = '\n'.join([
            f'pvscan 3D sensitivity map, low-z Pantheon+ (zCMB, 0.01<z<0.15, calibrators excluded, N={S.N})',
            f'profile={prof}  survey_offsets={off}  cosmology: flat LCDM Om={cosmo.Om} H0={cosmo.H0}',
            f'covariance: Pantheon+ stat+sys (minus VPEC) + LCDM velocity cov + 150 km/s; nuisance modes marginalised',
            f'global detection threshold (LCDM mocks, max over all positions and scales {args.scales}): '
            f'dchi2 > {thr997:.2f} (99.7%), {thr95:.2f} (95%)',
            'A = central density contrast (exp_void: delta(0)); voids need A >= -1; linear theory ~ |A| < 1',
            'coords: equatorial Cartesian comoving Mpc (x toward RA=0,Dec=0; z toward Dec=+90); z_cos from distance',
            'n_reach: SNe within profile extent (exp_void 3R, comp_tophat 2R); n_core: SNe within R',
            'sigma_A, A_3sig_local=3 sigma_A, A_50/A_90: |A| for 50/90% global detection; P_A1/P_A05: P(detect) at |A|=1, 0.5',
            'NaN = fewer than 3 SNe within reach (no sensitivity). Response is linear: voids and overdensities identical.',
            ','.join(names + ['R_Mpc', 'n_reach', 'n_core', 'sigma_A', 'A_3sig_local', 'A_50', 'A_90', 'P_A1', 'P_A05'])])
        np.savetxt(os.path.join(OUT, f'sensmap_{tag}.csv.gz'), np.vstack(blocks), delimiter=',', header=hdr,
                   fmt=['%.1f'] * 4 + ['%.5f'] + ['%.3f'] * 4 + ['%.0f'] * 3 + ['%.5g'] * 6)

        # sky maps of A_50 in distance shells (best along each sightline within the shell)
        shells = [(0, 150), (150, 300), (300, 450), (450, chi_max)]
        fig, axs = plt.subplots(len(scales), len(shells), figsize=(4.2 * len(shells), 2.4 * len(scales)),
                                subplot_kw=dict(projection='aitoff'))
        lnorm = LogNorm(vmin=0.2, vmax=20)
        for i, R in enumerate(scales):
            A50 = blocks[i][:, names.__len__() + 5]
            for j, (d0, d1) in enumerate(shells):
                ax = axs[i, j]
                m = (G_d >= d0) & (G_d < d1)
                ok = m & np.isfinite(A50)
                x, y = aitoff_xy(G_ra[m & ~np.isfinite(A50)], G_dec[m & ~np.isfinite(A50)])
                ax.scatter(x, y, s=2, color='0.9', rasterized=True)
                o = np.argsort(-A50[ok])
                x, y = aitoff_xy(G_ra[ok][o], G_dec[ok][o])
                im = ax.scatter(x, y, c=A50[ok][o], s=3, cmap='viridis_r', norm=lnorm, rasterized=True)
                ax.set_xticklabels([]); ax.set_yticklabels([])
                ax.grid(True, alpha=0.3)
                if i == 0:
                    ax.set_title(f'{d0:.0f}-{d1:.0f} Mpc (z {float(cosmo.z_of_chi(d0)):.3f}-{float(cosmo.z_of_chi(d1)):.3f})',
                                 fontsize=9)
                if j == 0:
                    ax.text(-0.08, 0.5, f'R = {R:.0f} Mpc', transform=ax.transAxes, rotation=90, va='center', ha='right')
        cb = fig.colorbar(im, ax=axs, orientation='horizontal', fraction=0.025, pad=0.03)
        cb.set_label(r'$|A|$ for 50% global detection  (empty void: $|A|=1$; < 1 = physically reachable)')
        fig.suptitle(f'{prof}, {off} offsets: best sensitivity along each sightline within each distance shell '
                     f'(RA=0 at centre, RA increasing left; grey = no SNe within reach)', fontsize=10)
        fig.savefig(os.path.join(OUT, f'sensmap_sky_{tag}.png'), dpi=110, bbox_inches='tight')
        plt.close(fig)

        # ---- 3. validation injections
        if off in args.validate.split(','):
            irng = np.random.default_rng(args.seed + 1)
            meta, Rw = [], []
            for R in inj_scales:
                # linear / mismatch: uniform random positions (test is amplitude-scale-free)
                cand = random_ball(40 * args.ninj, irng)
                nr = tree.query_ball_point(cand, EXTENT[prof] * R, return_length=True)
                cand_u = cand[nr >= 3][:args.ninj]
                # exact: only where a near-physical amplitude suffices (A_90 <= 1.5); jittered map points
                okp = np.where(amplitude_for_probability(0.9, sA_map[R], thr997) <= 1.5)[0]
                cand_e = (G[irng.choice(okp, args.ninj)] + irng.uniform(-.5, .5, (args.ninj, 3)) * args.spacing
                          if len(okp) else np.zeros((0, 3)))
                for kinds_here, cand in [(['linear', 'mismatch'], cand_u), (['linear_s', 'exact'], cand_e)]:
                  if len(cand) == 0:
                    continue
                  s_self = sigma_A_at(sc, cand, R, prof)
                  s_oth = sigma_A_at(sc, cand, R, OTHER[prof])
                  fin = np.isfinite(s_self) & np.isfinite(s_oth)     # zero-response positions carry no information
                  cand, s_self, s_oth = cand[fin], s_self[fin], s_oth[fin]
                  for i, c in enumerate(cand):
                    for k, pl in enumerate(PLEVELS):
                        sign = -1.0 if (i + k) % 2 == 0 else 1.0
                        for kind in kinds_here:
                            pi = OTHER[prof] if kind == 'mismatch' else prof
                            A = sign * amplitude_for_probability(pl, s_oth[i] if kind == 'mismatch' else s_self[i], thr997)
                            conv = True
                            if kind == 'exact':
                                sig, _, cv = injection.exact_signal(c, R, A, pi, S, cosmo)
                                conv = bool(cv.all())
                            else:
                                sig = injection.linear_signal(c, R, A, pi, S, cosmo)
                            Rw.append(irng.standard_normal(S.N) + sc.whiten(sig))
                            meta.append((R, pl, kind, A, conv, c))
            log(f'{tag}: {len(meta)} injections built')
            res = full_scan(sc, makers, grids, np.column_stack(Rw))
            mR = np.array([m[0] for m in meta]); mp = np.array([m[1] for m in meta])
            mk = np.array([m[2] for m in meta]); mA = np.array([m[3] for m in meta])
            mconv = np.array([m[4] for m in meta]); mc = np.array([m[5] for m in meta])
            det = res['dchi2'] > thr997
            correct = det & (np.linalg.norm(res['center'] - mc, axis=1) < mR)
            right_R = correct & (res['R'] == mR)
            nearby = det & (np.linalg.norm(res['center'] - mc, axis=1) < mR + res['R'])
            vl = [f'validation: {prof} {off}; thr99.7 = {thr997:.1f}; {args.ninj} random positions per scale; '
                  'P_pred from sigma_A at the TRUE (off-grid) position',
                  'P_any: global max > thr anywhere; P_near: centre within R_true+R_rec; P_correct: within R_true. '
                  'A_rec/A for mismatch compares different amplitude definitions (not meaningful)',
                  f'{"kind":>8} {"R":>4} {"P_pred":>6} {"P_any":>6} {"P_near":>6} {"P_correct":>9} {"+-":>5} '
                  f'{"right_R":>7} {"A_rec/A (right R)":>17} {"|A|>1 frac":>10} {"exact conv":>10}']
            fig, axs = plt.subplots(1, len(KINDS), figsize=(5 * len(KINDS), 4.2), sharey=True)
            for j, kind in enumerate(KINDS):
                ax = axs[j]
                for R in inj_scales:
                    xs, ys, es = [], [], []
                    for pl in PLEVELS:
                        m = (mk == kind) & (mR == R) & (mp == pl)
                        n = m.sum()
                        if n == 0:
                            continue
                        pc = correct[m].mean()
                        e = np.sqrt(max(pc * (1 - pc), 1.0 / n) / n)
                        ratio = np.median(res['A'][m & right_R] / mA[m & right_R]) if (m & right_R).any() else np.nan
                        vl.append(f'{kind:>8} {R:4.0f} {pl:6.2f} {det[m].mean():6.2f} {nearby[m].mean():6.2f} {pc:9.2f} {e:5.2f} '
                                  f'{right_R[m].mean():7.2f} {ratio:17.2f} {np.mean(np.abs(mA[m]) > 1):10.2f} '
                                  f'{mconv[m].mean():10.2f}')
                        xs.append(pl); ys.append(pc); es.append(e)
                    ax.errorbar(np.array(xs) + 0.006 * (R / 40 - 2), ys, yerr=es, marker='o', capsize=3, label=f'R={R:.0f}')
                ax.plot([0, 1], [0, 1], 'k:', lw=1)
                ax.set_xlabel('predicted P(detect)  [analytic, from sigma_A]')
                ax.set_title({'linear': 'linear injection (same model as scan)',
                              'exact': 'exact delta-mu + self-consistent z (G1)\n(positions where A_90 <= 1.5)',
                              'mismatch': f'shape mismatch: inject {OTHER[prof]}',
                              'linear_s': 'linear, same positions as exact\n(A_90 <= 1.5)'}[kind], fontsize=10)
                ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            axs[0].set_ylabel('observed fraction detected at correct position')
            axs[0].legend(fontsize=8)
            fig.suptitle(f'Injection validation, scan profile {prof}, {off} offsets', fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, f'validation_{tag}.png'), dpi=120)
            plt.close(fig)
            open(os.path.join(OUT, f'validation_{tag}.txt'), 'w').write('\n'.join(vl) + '\n')
            summ += [''] + vl
            log(f'{tag}: validation done')
        open(os.path.join(OUT, f'summary_{tag}.txt'), 'w').write('\n'.join(summ) + '\n')
        print('\n'.join(summ), flush=True)
log('all done')
