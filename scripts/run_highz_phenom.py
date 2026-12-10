"""
High-z phenomenological ("glitch") search: BLIND setup, null threshold, sensitivity and
injection-recovery. No real-data scan.

Sample: Pantheon+ (zCMB > 0.15, calibrators excluded). Covariance: Pantheon+ stat+sys
(MUERR_VPEC removed) + LCDM velocity covariance + 150 km/s random motions + nuisance modes:
global offset (free), FREE Legendre polynomials in z up to --poly (the search is for
LOCALISED glitches relative to ANY smooth mu(z)), survey offsets (nominal / free).

Templates (pvscan/phenom.py), amplitude A = peak delta-mu [mag], sign free:
  blip, wiggle         localised in 3D (Gaussian, scale R, comoving)
  gblip, gwiggle       whole-sky glitches in mu(z) at comoving distance chi_c, width R
All families and scales form ONE look-elsewhere set with one global threshold.

Steps (per survey-offset treatment):
  1. LCDM Gaussian null (--nmock whitened mocks) -> global 95% / 99.7% thresholds on the
     max dchi2 (plus per-family values, for reference).
  2. Sensitivity of every template: sigma_A, |A| for 50% / 90% detection against the global
     99.7% threshold, the equivalent LOS velocity, and its LCDM rarity (phenom.LCDMRarity).
  3. Injection-recovery (--validate): at random grid templates, amplitudes predicted to give
     P = 0.5 / 0.9, random sign, independent noise. Detection = global max > thr99.7.
     'correct' = also same family and recovered centre within R_true (+ R_rec) of truth.

Outputs (plots/pvscan/highz/):
  highz_sens_<offsets>.csv.gz      one row per template (family, R, centre); '#' header
  highz_summary_<offsets>.txt      thresholds, sensitivity by family/R/z, validation
  highz_overview_<offsets>.png     template shapes, an example injection, A_50 and rarity vs z

Run: .venv/bin/python scripts/run_highz_phenom.py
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
from pvscan.scan import Scanner, full_scan, detection_probability, amplitude_for_probability
from pvscan import phenom

p = argparse.ArgumentParser()
p.add_argument('--families', default='blip,wiggle,gblip,gwiggle')
p.add_argument('--scales', default='25,50,100,200,400')
p.add_argument('--offsets', default='nominal,free')
p.add_argument('--validate', default='nominal')
p.add_argument('--zmin', type=float, default=0.15)
p.add_argument('--poly', type=int, default=3)
p.add_argument('--min_sn', type=int, default=5)
p.add_argument('--nmock', type=int, default=2000)
p.add_argument('--ninj', type=int, default=60, help='injections per (family, R, P level)')
p.add_argument('--seed', type=int, default=20261210)
args = p.parse_args()

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'pvscan', 'highz')
os.makedirs(OUT, exist_ok=True)
FAMS = args.families.split(',')
SCALES = [float(s) for s in args.scales.split(',')]
PLEV = [0.5, 0.9]
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


cosmo = FlatLCDM()
power = LinearPower(cosmo)
S = SNSample(cosmo, zmin=args.zmin, zmax=3.0)
V = VelocityCovariance(cosmo, power, A_max=12000.0, nA=3001)
RAR = phenom.LCDMRarity(cosmo, power)
log(f'sample: N = {S.N}, {S.z.min():.3f} < z < {S.z.max():.3f}')

KEYS = [(R, f) for f in FAMS for R in SCALES]
GRIDS = {k: phenom.grid(S.pos, k[0], k[1], min_sn=args.min_sn) for k in KEYS}
MAKE = {k: (lambda c, R=k[0], f=k[1]: phenom.templates(c, R, f, S.pos)) for k in KEYS}
KEYS = [k for k in KEYS if len(GRIDS[k])]
MAKE = {k: MAKE[k] for k in KEYS}
log('templates: ' + ', '.join(f'{f}{int(R)}:{len(GRIDS[(R, f)])}' for R, f in KEYS)
    + f'  (total {sum(len(GRIDS[k]) for k in KEYS)})')
tree_cnt = __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(S.pos)


def centre_info(c, R, fam):
    d = np.linalg.norm(c, axis=1)
    z = cosmo.z_of_chi(d)
    if fam in phenom.GLOBAL:
        n = (np.abs(np.linalg.norm(S.pos, axis=1)[None, :] - d[:, None]) < phenom.COUNT_REACH * R).sum(1)
        return d, z, np.full(len(c), np.nan), np.full(len(c), np.nan), n
    h = c / d[:, None]
    ra = np.degrees(np.arctan2(h[:, 1], h[:, 0])) % 360
    dec = np.degrees(np.arcsin(np.clip(h[:, 2], -1, 1)))
    n = np.array([len(l) for l in tree_cnt.query_ball_point(c, phenom.COUNT_REACH * R)])
    return d, z, ra, dec, n


def sigma_A(sc, key):
    T = MAKE[key](GRIDS[key])
    b = (sc.whiten(T.T) ** 2).sum(0)
    with np.errstate(divide='ignore'):
        return np.where(b > 0, 1.0 / np.sqrt(b), np.inf)


def zbin_table(rows, col, label, fmt='{:8.3f}'):
    zb = [0.15, 0.3, 0.5, 0.8, 1.2, 2.5]
    out = [f'\n{label}: median (best) per family, R and z bin  [z bins {zb}]']
    out.append(f'  {"family":8s} {"R":>5s}  ' + '  '.join(f'{zb[i]:.2f}-{zb[i+1]:.2f}'.center(19) for i in range(len(zb) - 1)))
    for R, f in KEYS:
        m = (rows['family'] == f) & (rows['R'] == R) & np.isfinite(rows[col])
        cells = []
        for i in range(len(zb) - 1):
            mm = m & (rows['z_c'] >= zb[i]) & (rows['z_c'] < zb[i + 1])
            if mm.sum() == 0:
                cells.append(' ' * 19)
                continue
            v = np.abs(rows[col][mm])
            cells.append((fmt.format(np.median(v)) + ' (' + fmt.format(v.min()).strip() + ')').center(19))
        out.append(f'  {f:8s} {int(R):5d}  ' + '  '.join(cells))
    return out


for off in args.offsets.split(','):
    log(f'=== survey offsets: {off}')
    C = S.total_cov(V, sigma_nl=150.0, survey_offsets=off, Om_mode=False, poly_deg=args.poly)
    sc = Scanner(C)
    rng = np.random.default_rng(args.seed)
    summ = [f'High-z phenomenological search, BLIND (no real-data scan). Pantheon+ zCMB > {args.zmin}, '
            f'N = {S.N}; survey offsets = {off}; free Legendre polynomials in z up to degree {args.poly}; '
            f'min_sn = {args.min_sn}.',
            'Templates: ' + ', '.join(f'{f}{int(R)}:{len(GRIDS[(R, f)])}' for R, f in KEYS)]

    # ---------------- 1. null
    Z = rng.standard_normal((S.N, args.nmock))
    res = full_scan(sc, MAKE, GRIDS, Z)
    thr95, thr997 = np.quantile(res['dchi2'], [0.95, 0.997])
    log(f'null: thr95 = {thr95:.1f}, thr99.7 = {thr997:.1f}')
    summ.append(f'\nNULL ({args.nmock} LCDM Gaussian mocks): global max dchi2 thresholds  95%: {thr95:.2f}   '
                f'99.7%: {thr997:.2f}  (local sqrt: {np.sqrt(thr997):.2f} sigma)')
    for f in FAMS:
        mx = np.max([res['max_by_scale'][k] for k in KEYS if k[1] == f], axis=0)
        summ.append(f'  {f:8s} alone: 99.7% = {np.quantile(mx, 0.997):.2f}; share of mock global maxima: '
                    f'{np.mean(np.array([KEYS[i][1] for i in res["key"]]) == f):.2f}')

    # ---------------- 2. sensitivity table
    cols = {k: [] for k in ['family', 'R', 'x_eq', 'y_eq', 'z_eq', 'dist', 'z_c', 'ra', 'dec', 'n_sn', 'sigma_A',
                            'A_50', 'A_90', 'v_50', 'nsig_50', 'v_90', 'nsig_90']}
    SIG = {}
    for key in KEYS:
        R, f = key
        g = GRIDS[key]
        sA = sigma_A(sc, key)
        SIG[key] = sA
        d, z, ra, dec, n = centre_info(g, R, f)
        A50 = amplitude_for_probability(0.5, sA, thr997)
        A90 = amplitude_for_probability(0.9, sA, thr997)
        v50, n50 = RAR.nsigma(A50, R, f, z, d)
        v90, n90 = RAR.nsigma(A90, R, f, z, d)
        for k_, v_ in zip(cols, [np.full(len(g), f), np.full(len(g), R), g[:, 0], g[:, 1], g[:, 2], d, z, ra, dec,
                                 n, sA, A50, A90, v50, n50, v90, n90]):
            cols[k_].append(np.asarray(v_))
    rows = {k: np.concatenate(v) for k, v in cols.items()}
    hdr = ('# High-z phenomenological search sensitivity (BLIND). One row per template.\n'
           f'# survey offsets = {off}; global thr99.7 = {thr997:.3f}; A in mag = PEAK delta-mu (|A| shown);\n'
           '# x_eq,y_eq,z_eq = equatorial comoving centre [Mpc] (global families: (chi_c,0,0)); n_sn = SNe within 1.5 R;\n'
           '# A_50/A_90 = |A| for 50/90% global detection; v_* = equivalent LOS velocity [km/s] (A/kappa);\n'
           '# nsig_* = LCDM rarity (blip: bulk flow; wiggle: enclosed contrast; global: shell monopole).\n')
    names = list(rows)
    fn = os.path.join(OUT, f'highz_sens_{off}.csv.gz')
    import gzip
    with gzip.open(fn, 'wt') as fh:
        fh.write(hdr + ','.join(names) + '\n')
        for i in range(len(rows['R'])):
            fh.write(','.join(str(rows[k][i]) if k == 'family' else f'{rows[k][i]:.6g}' for k in names) + '\n')
    log(f'wrote {fn} ({len(rows["R"])} rows)')
    summ += zbin_table(rows, 'A_50', '|A_50| [mag]')
    summ += zbin_table(rows, 'v_50', '|v_equiv| at A_50 [km/s]', fmt='{:8.0f}')
    summ.append('  NOTE: v_equiv is the linear-response velocity A/kappa. Values >~ 0.1 c (30000 km/s) mean that\n'
                '  NO peculiar-velocity explanation exists for a glitch of that size (kappa -> 0 near z ~ 1.5):\n'
                '  a detection there would point to something else (calibration, lensing, new physics).')
    summ += zbin_table(rows, 'nsig_50', 'LCDM rarity at A_50 [sigma]', fmt='{:8.1f}')

    # ---------------- 3. injection-recovery
    val_lines, examples = [], []
    if off in args.validate.split(','):
        inj = []
        for key in KEYS:
            ok = np.where(np.isfinite(SIG[key]))[0]
            for pl in PLEV:
                for j in rng.choice(ok, args.ninj, replace=len(ok) < args.ninj):
                    sgn = rng.choice([-1.0, 1.0])
                    inj.append((key, j, pl, sgn * amplitude_for_probability(pl, SIG[key][j], thr997)))
        T = np.stack([MAKE[k](GRIDS[k][j:j + 1])[0] * A for k, j, _, A in inj], -1)    # (N, K)
        Zi = rng.standard_normal((S.N, len(inj)))
        sig_w = sc.whiten(T)
        r = full_scan(sc, MAKE, GRIDS, Zi + sig_w)
        det = r['dchi2'] > thr997
        val_lines.append(f'\nVALIDATION ({len(inj)} injections; random grid templates; independent noise):')
        val_lines.append(f'  {"family":8s} {"R":>5s} {"P_pred":>6s} {"P_any":>6s} {"P_correct":>9s} {"sign_ok":>7s}'
                         f' {"A_fit/A":>8s}   (P_correct: same family, centre within R_true+R_rec)')
        for key in KEYS:
            R, f = key
            for pl in PLEV:
                ii = [i for i, (k, j, p_, A) in enumerate(inj) if k == key and p_ == pl]
                good, sgn_ok, ratio = [], [], []
                for i in ii:
                    k, j, _, A = inj[i]
                    c_true = GRIDS[k][j]
                    rk = KEYS[r['key'][i]]
                    sep = (abs(np.linalg.norm(r['center'][i]) - np.linalg.norm(c_true)) if f in phenom.GLOBAL
                           else np.linalg.norm(r['center'][i] - c_true))
                    corr = det[i] and rk[1] == f and sep < R + rk[0]
                    good.append(corr)
                    if corr:
                        sgn_ok.append(np.sign(r['A'][i]) == np.sign(A))
                        ratio.append(r['A'][i] / A)
                        if pl == 0.9 and f == 'wiggle' and len(examples) < 50:
                            examples.append((i, k, j, A))
                val_lines.append(f'  {f:8s} {int(R):5d} {pl:6.2f} {det[ii].mean():6.2f} {np.mean(good):9.2f} '
                                 f'{(np.mean(sgn_ok) if sgn_ok else np.nan):7.2f} '
                                 f'{(np.median(ratio) if ratio else np.nan):8.2f}')
        log('validation done')
    summ += val_lines
    with open(os.path.join(OUT, f'highz_summary_{off}.txt'), 'w') as fh:
        fh.write('\n'.join(summ) + '\n')
    print('\n'.join(summ))

    # ---------------- 4. overview figure
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(2, 2, 1)
    s_ = np.linspace(-3, 3, 400)
    ax.plot(s_, np.exp(-s_ ** 2 / 2), 'C0', lw=2, label='blip (A > 0: region too faint)')
    ax.plot(s_, -s_ * np.exp(0.5) * np.exp(-s_ ** 2 / 2), 'C3', lw=2, label='wiggle, A > 0: void-like (+ then -)')
    ax.plot(s_, s_ * np.exp(0.5) * np.exp(-s_ ** 2 / 2), 'C3', lw=1.5, ls='--', label='wiggle, A < 0: overdensity-like')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('line-of-sight offset from centre  s / R   (near side < 0 < far side)')
    ax.set_ylabel(r'$\Delta\mu$ / A')
    ax.set_title('(a) template shapes along the line of sight through the centre')
    ax.legend(fontsize=9)

    ax = fig.add_subplot(2, 2, 2)
    if examples:
        # best-sampled detected wiggle example at a visibly local scale (R <= 200 Mpc if available)
        ex = [e for e in examples if e[1][0] <= 200] or examples
        i, k, j, A = max(ex, key=lambda e: centre_info(GRIDS[e[1]][e[2]:e[2] + 1], e[1][0], 'wiggle')[4][0])
        R = k[0]
        c0 = GRIDS[k][j]
        chat = c0 / np.linalg.norm(c0)
        dvec = S.pos - c0
        s_sn = dvec @ chat
        perp = np.linalg.norm(dvec - s_sn[:, None] * chat, axis=1)
        sel = (perp < 1.5 * R) & (np.abs(s_sn) < 4 * R)
        # mock noise includes the (marginalised) free nuisance modes with 10-mag priors: remove
        # their GLS best fit under the physical covariance, as the scan effectively does
        data = (sc.L @ Zi[:, i]) + T[:, i]
        M = np.stack([t for t, _ in S.nuisance_modes(off, Om_mode=False, poly_deg=args.poly)], -1)
        Cphys = S.total_cov(V, sigma_nl=150.0, survey_offsets='nominal', Om_mode=False) \
            - S.nuisance_modes('nominal', Om_mode=False)[0][1] ** 2 * np.ones((S.N, S.N))
        CiM = np.linalg.solve(Cphys, M)
        data = data - M @ np.linalg.solve(M.T @ CiM, CiM.T @ data)
        tr = phenom.templates(c0[None], R, 'wiggle', S.pos)[0] * A
        ax.errorbar(S.z[sel], data[sel], yerr=np.sqrt(np.diag(S.C_pantheon))[sel], fmt='o', ms=4, color='0.4',
                    alpha=0.7, label='simulated data (noise + signal)')
        zs_, ds_ = S.z[sel], data[sel]
        zb_ = np.quantile(zs_, np.linspace(0, 1, min(9, max(3, sel.sum() // 8)) + 1))
        ib_ = np.clip(np.digitize(zs_, zb_) - 1, 0, len(zb_) - 2)
        bm = [(zs_[ib_ == b].mean(), ds_[ib_ == b].mean(), ds_[ib_ == b].std() / np.sqrt((ib_ == b).sum()))
              for b in range(len(zb_) - 1) if (ib_ == b).sum() >= 3]
        ax.errorbar(*zip(*[(a, b_) for a, b_, _ in bm]), yerr=[e for _, _, e in bm], fmt='s', color='k', ms=7,
                    capsize=3, zorder=6, label='binned mean of data')
        sc_ = ax.scatter(S.z[sel], tr[sel], c=perp[sel] / R, cmap='viridis_r', s=30, zorder=5,
                         label='injected signal at each SN')
        ss = np.linspace(-4 * R, 4 * R, 300)
        zl = cosmo.z_of_chi(np.linalg.norm(c0) + ss)
        ax.plot(zl, A * (-(ss / R)) * np.exp(0.5) * np.exp(-ss ** 2 / (2 * R ** 2)), 'C3', lw=2,
                label='signal on the central line of sight')
        plt.colorbar(sc_, ax=ax, pad=0.01).set_label('transverse offset / R')
        zc0 = float(cosmo.z_of_chi(np.linalg.norm(c0)))
        v0 = float(phenom.velocity_equivalent(A, zc0, cosmo))
        ax.set_title(f'(b) detected wiggle (P_pred = 0.9): R = {int(R)} Mpc, z_c = {zc0:.2f}, A = {A:+.2f} mag\n'
                     f'equiv. near-side LOS velocity {v0:+.0f} km/s;  recovered dchi2 = {r["dchi2"][i]:.1f} '
                     f'(thr {thr997:.1f})', fontsize=10)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xlabel('z')
        ax.set_ylabel(r'$\Delta\mu$ [mag]')
        ax.legend(fontsize=8, loc='lower left')
    else:
        ax.text(0.5, 0.5, 'no validation run for this offset treatment', ha='center', transform=ax.transAxes)

    for pi, (col, lab) in enumerate([('A_50', r'$|A_{50}|$  [mag]  (50% global detection)'),
                                     ('nsig_50', r'LCDM rarity of $A_{50}$ [$\sigma$] (velocity interpretation)')]):
        ax = fig.add_subplot(2, 2, 3 + pi)
        for fi, f in enumerate(FAMS):
            for R in SCALES:
                m = (rows['family'] == f) & (rows['R'] == R) & np.isfinite(rows[col])
                if not m.any():
                    continue
                zz, vv = rows['z_c'][m], np.abs(rows[col][m])
                zb = np.linspace(0.15, 2.3, 25)
                idx = np.digitize(zz, zb)
                xm = [zz[idx == b].mean() for b in range(1, len(zb)) if (idx == b).sum() >= 3]
                ym = [np.min(vv[idx == b]) for b in range(1, len(zb)) if (idx == b).sum() >= 3]
                ax.plot(xm, ym, color=f'C{fi}', lw=0.6 + 0.5 * np.log2(R / 25), alpha=0.85,
                        label=f'{f}' if R == SCALES[-1] else None)
        ax.set_yscale('log')
        ax.set_xlabel('z of template centre')
        ax.set_ylabel(lab)
        ax.set_title(f'({"cd"[pi]}) best per z bin; line width = R ({", ".join(str(int(R)) for R in SCALES)} Mpc)')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3, which='both')
    fig.suptitle(f'High-z phenomenological search (BLIND, simulated data only): Pantheon+ z > {args.zmin}, '
                 f'survey offsets {off}, global thr99.7 = {thr997:.1f}', fontsize=12)
    fig.tight_layout()
    fn = os.path.join(OUT, f'highz_overview_{off}.png')
    fig.savefig(fn, dpi=130)
    plt.close(fig)
    log(f'wrote {fn}')
log('done')
