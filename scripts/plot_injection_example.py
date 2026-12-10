"""
Illustration of one injected, well-detected void in the low-z Pantheon+ footprint.

Panels
  (a) Physical slice through the void (plane containing our line of sight): density
      contrast, linear-theory outflow, nearby SNe coloured by simulated delta-mu.
  (b) Aitoff sky map (RA, Dec): SNe coloured by simulated delta-mu; injected void
      outline (core R and compensation edge 2R) and recovered centre.
  (c) delta-mu vs z for SNe that feel the void: noise-free signal (open circles, plus
      the curve along the central sightline), simulated data with errors, binned means.
  (d) Same for a control set of SNe far from the void.

The mock data = A * template + noise. The noise is drawn from the PHYSICAL covariance
(measurement + LCDM flows + small-scale motions) WITHOUT the marginalised nuisance modes
(global offset, Om, survey offsets), so plotted values are not shifted by arbitrary offsets.
The recovery scan uses the full covariance, as in the real analysis.

Run:  .venv/bin/python scripts/plot_injection_example.py [--profile comp_tophat] [--R 80] [--A -1]
"""
import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pvscan.cosmology import FlatLCDM, C_KMS
from pvscan.powerspec import LinearPower
from pvscan.velcov import VelocityCovariance
from pvscan.data import SNSample
from pvscan.scan import Scanner, scan_in_chunks
from pvscan import templates, profiles

p = argparse.ArgumentParser()
p.add_argument('--profile', default='comp_tophat')
p.add_argument('--R', type=float, default=80.0)
p.add_argument('--A', type=float, default=None, help='central density contrast; default: set by --nsig')
p.add_argument('--nsig', type=float, default=8.0, help='if --A not given, choose A = -nsig * sigma_A')
p.add_argument('--dmin', type=float, default=None, help='min distance of void centre [Mpc]; default 2.2 R (void must not enclose us)')
p.add_argument('--dmax', type=float, default=400.0, help='max distance of void centre [Mpc]')
p.add_argument('--seed', type=int, default=7)
args = p.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots', 'pvscan')
os.makedirs(OUT, exist_ok=True)

cosmo = FlatLCDM()
V = VelocityCovariance(cosmo, LinearPower(cosmo), A_max=1500.0, nA=1501)
S = SNSample(cosmo)
sc = Scanner(S.total_cov(V))
C_phys = S.measurement_cov() + V.mu_cov(S.z, S.nhat)
C_phys[np.diag_indices(S.N)] += (S.kappa() * 150.0) ** 2
L_phys = np.linalg.cholesky(C_phys)
err = np.sqrt(np.diag(C_phys))
chi_max = float(cosmo.chi(0.15)) + 50.0

# ---- choose the most sensitive centre at a moderate distance (away from the observer)
R = args.R
grid = templates.center_grid(S.pos, R, min_sn=3, profile=args.profile, chi_max=chi_max)
dist = np.linalg.norm(grid, axis=1)
dmin = args.dmin if args.dmin is not None else 2.2 * R
grid = grid[(dist > dmin) & (dist < args.dmax)]
make = lambda cs, R=R: templates.mu_templates(cs, R, S.pos, S.nhat, S.z, cosmo, args.profile)
sA, _, _ = scan_in_chunks(sc, make, grid)
ctr = grid[np.argmin(sA)]
sigA = sA.min()
if args.A is None:
    args.A = -args.nsig * sigA
unphysical = args.A < -1
t_true = make(ctr[None, :])[0]
signal = args.A * t_true
print(f'void centre at {np.linalg.norm(ctr):.0f} Mpc (z = {float(cosmo.z_of_chi(np.linalg.norm(ctr))):.3f}), '
      f'R = {R:.0f} Mpc, A = {args.A}, sigma_A = {sigA:.3f} => {abs(args.A)/sigA:.1f} sigma')

# ---- one noise realisation, scanned over all scales (full covariance) for the recovered centre
rng = np.random.default_rng(args.seed)
data = signal + L_phys @ rng.standard_normal(S.N)
best = (-np.inf, None, None, None)
for Rs in [10, 20, 40, 80, 160]:
    g = templates.center_grid(S.pos, Rs, min_sn=3, profile=args.profile, chi_max=chi_max)
    mk = lambda cs, Rs=Rs: templates.mu_templates(cs, Rs, S.pos, S.nhat, S.z, cosmo, args.profile)
    _, Ab, d = scan_in_chunks(sc, mk, g, R=data)
    j = int(np.argmax(d[:, 0]))
    if d[j, 0] > best[0]:
        best = (d[j, 0], Rs, g[j], Ab[j, 0])
dchi2, R_rec, ctr_rec, A_rec = best
print(f'recovered: R = {R_rec} Mpc, A = {A_rec:+.2f}, dchi2 = {dchi2:.1f} (global 3-sigma threshold ~27), '
      f'centre offset {np.linalg.norm(ctr_rec - ctr):.0f} Mpc')

# ---- geometry helpers
nc = ctr / np.linalg.norm(ctr)
e1 = np.cross(nc, [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
e2 = np.cross(nc, e1)
rel = S.pos - ctr
d3 = np.linalg.norm(rel, axis=1)
extent = profiles.EXTENT[args.profile] * R
near = d3 < extent


def radec(v):
    v = np.atleast_2d(v)
    ra = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360
    dec = np.degrees(np.arcsin(v[:, 2] / np.linalg.norm(v, axis=1)))
    return ra, dec


RA_ORG = 0.0   # RA at the centre of the sky maps (set to the void's RA below)


def aitoff_xy(ra, dec):
    lon = (np.asarray(ra) - RA_ORG + 180.0) % 360.0 - 180.0
    return -np.radians(lon), np.radians(dec)   # RA increasing to the left (astronomical convention)


def ra_ticklabels(ax):
    ax.set_xticklabels([f'{int(round((RA_ORG - t) % 360))}°' for t in range(-150, 151, 30)], fontsize=7)


def sky_circle(center, radius_mpc, n=200):
    d = np.linalg.norm(center)
    if radius_mpc >= d:
        return None
    th = np.arcsin(radius_mpc / d)
    phi = np.linspace(0, 2 * np.pi, n)
    u = center / d
    a = np.cross(u, [0, 0, 1.0]); a /= np.linalg.norm(a)
    b = np.cross(u, a)
    pts = np.cos(th) * u[None, :] + np.sin(th) * (np.cos(phi)[:, None] * a + np.sin(phi)[:, None] * b)
    return radec(pts)


RA_ORG = float(radec(ctr)[0][0])
norm = TwoSlopeNorm(vcenter=0.0, vmin=-0.4, vmax=0.4)
cmap = 'RdBu_r'
fig = plt.figure(figsize=(17, 10))
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.45, 1.0], height_ratios=[1, 1], hspace=0.35, wspace=0.28)

# (a) physical slice
ax = fig.add_subplot(gs[0, 0])
span = 2.6 * R
s_ax = np.linspace(-span, span, 300)
S1, W1 = np.meshgrid(s_ax, s_ax, indexing='ij')
rr = np.sqrt(S1 ** 2 + W1 ** 2)
if args.profile == 'comp_tophat':
    delta = np.where(rr < R, args.A, np.where(rr < 2 * R, -args.A / 7.0, 0.0))
elif args.profile == 'exp_void':
    delta = args.A * (1 - 2 * rr ** 2 / (3 * R ** 2)) * np.exp(-(rr / R) ** 2)
else:
    delta = np.where(rr < R, args.A, 0.0)
im = ax.imshow(delta.T, origin='lower', extent=[-span, span, -span, span], cmap='PuOr_r',
               vmin=-abs(args.A), vmax=abs(args.A))
q = np.linspace(-span, span, 15)
Qs, Qw = np.meshgrid(q, q, indexing='ij')
qr = np.sqrt(Qs ** 2 + Qw ** 2)
vr = profiles.radial_velocity_per_amp(qr, R, float(cosmo.z_of_chi(np.linalg.norm(ctr))), cosmo, args.profile) * args.A
with np.errstate(invalid='ignore', divide='ignore'):
    ax.quiver(Qs, Qw, np.where(qr > 0, vr * Qs / qr, 0), np.where(qr > 0, vr * Qw / qr, 0), color='k', alpha=0.6,
              scale=6000, width=0.004)
inplane = np.abs(rel @ e2) < R
s_sn, w_sn = rel @ nc, rel @ e1
m = inplane & (np.abs(s_sn) < span) & (np.abs(w_sn) < span)
ax.scatter(s_sn[m], w_sn[m], c=data[m], cmap=cmap, norm=norm, s=40, edgecolor='k', zorder=3)
for rad, ls in [(R, '-'), (2 * R, '--')]:
    ax.add_patch(plt.Circle((0, 0), rad, fill=False, ls=ls, color='k', lw=1))
ax.annotate('to observer', xy=(-span * 0.95, -span * 0.9), xytext=(-span * 0.45, -span * 0.9),
            arrowprops=dict(arrowstyle='->'), va='center', fontsize=9)
ax.set_xlabel('distance along our sightline from void centre [Mpc]')
ax.set_ylabel('transverse distance [Mpc]')
ax.set_title(f'(a) slice through the void: density contrast,\noutflow (arrows), SNe within {R:.0f} Mpc of plane',
             fontsize=10)
plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.18, label=r'density contrast $\delta$')

# (b) sky map
ax = fig.add_subplot(gs[0, 1], projection='aitoff')
x, y = aitoff_xy(S.ra, S.dec)
ax.scatter(x[~near], y[~near], c=data[~near], cmap=cmap, norm=norm, s=8, alpha=0.6)
sc_ = ax.scatter(x[near], y[near], c=data[near], cmap=cmap, norm=norm, s=30, edgecolor='k', lw=0.6)
for cen, rad, ls, col, lab in [(ctr, R, '-', 'k', 'injected core'), (ctr, 2 * R, '--', 'k', 'injected 2R'),
                               (ctr_rec, R_rec, ':', 'limegreen', 'recovered')]:
    circ = sky_circle(cen, rad)
    if circ is not None:
        cx, cy = aitoff_xy(*circ)
        brk = np.where(np.abs(np.diff(cx)) > 1)[0] + 1        # break at the wrap
        for seg_x, seg_y in zip(np.split(cx, brk), np.split(cy, brk)):
            ax.plot(seg_x, seg_y, ls=ls, color=col, lw=1.5)
        ax.plot([], [], ls=ls, color=col, label=lab)
ax.grid(True, alpha=0.4)
ra_ticklabels(ax)
ax.set_title('(b) simulated data: $\\Delta\\mu$ on the sky (large dots: SNe within 2R)', fontsize=10, pad=18)
ax.legend(loc='lower right', fontsize=8, bbox_to_anchor=(1.12, -0.12))
plt.colorbar(sc_, ax=ax, orientation='horizontal', pad=0.08, fraction=0.05, label=r'$\Delta\mu$ [mag]')

# text summary (bottom-left)
ax = fig.add_subplot(gs[1, 0])
ax.axis('off')
zc = float(cosmo.z_of_chi(np.linalg.norm(ctr)))
txt = (f"INJECTED  {args.profile}, core R = {R:.0f} Mpc,\n"
       f"  compensating ridge to 2R = {2*R:.0f} Mpc\n"
       f"  central contrast A = {args.A:+.2f}\n"
       + ("  ** A < -1 is UNPHYSICAL (emptier than empty):\n     exaggerated so the pattern is visible **\n" if unphysical else "")
       + f"  centre {np.linalg.norm(ctr):.0f} Mpc (z = {zc:.3f}),\n"
       f"  RA {radec(ctr)[0][0]:.0f}, Dec {radec(ctr)[1][0]:.0f}\n"
       f"  expected |A|/sigma_A = {abs(args.A)/sigA:.1f}\n"
       f"  (an empty void here, A = -1: {1/sigA:.1f} sigma)\n"
       f"  SNe within 2R: {near.sum()}\n\n"
       f"RECOVERED (scan: all positions, R = 10-160)\n"
       f"  R = {R_rec} Mpc, A = {A_rec:+.2f}\n"
       f"  dchi2 = {dchi2:.1f}  (global 3-sigma: ~27)\n"
       f"  centre offset: {np.linalg.norm(ctr_rec - ctr):.0f} Mpc\n\n"
       f"NOISE  measurement + LCDM flows (correlated)\n"
       f"  + 150 km/s small-scale motions; one draw.\n"
       f"SIGN  SNe in front of a void move toward us:\n"
       f"  look nearer in z -> delta-mu > 0.\n"
       f"  SNe behind move away -> delta-mu < 0.")
ax.text(0.0, 1.0, txt, va='top', family='monospace', fontsize=8.5, transform=ax.transAxes)

# (e) noise-free signal on the sky (bottom-middle)
ax = fig.add_subplot(gs[1, 1], projection='aitoff')
ax.scatter(x[~near], y[~near], c=signal[~near], cmap=cmap, norm=norm, s=8, alpha=0.6)
ax.scatter(x[near], y[near], c=signal[near], cmap=cmap, norm=norm, s=30, edgecolor='k', lw=0.6)
circ = sky_circle(ctr, R)
if circ is not None:
    cx, cy = aitoff_xy(*circ)
    brk = np.where(np.abs(np.diff(cx)) > 1)[0] + 1
    for seg_x, seg_y in zip(np.split(cx, brk), np.split(cy, brk)):
        ax.plot(seg_x, seg_y, color='k', lw=1.5)
ax.grid(True, alpha=0.4)
ra_ticklabels(ax)
ax.set_title('(e) noise-free signal: what the void alone does to each SN', fontsize=10, pad=18)

# (c) delta-mu vs z near the void
ax = fig.add_subplot(gs[0, 2])
zs_line = np.linspace(max(0.005, float(cosmo.z_of_chi(np.linalg.norm(ctr) - extent))),
                      float(cosmo.z_of_chi(np.linalg.norm(ctr) + extent)), 300)
pos_line = cosmo.chi(zs_line)[:, None] * nc[None, :]
t_line = templates.mu_templates(ctr[None, :], R, pos_line, np.repeat(nc[None, :], 300, 0), zs_line, cosmo, args.profile)[0]
ax.plot(zs_line, args.A * t_line, 'k-', lw=1.5, label='signal along central sightline')
ax.errorbar(S.z[near], data[near], yerr=err[near], fmt='o', ms=4, color='tab:blue', alpha=0.7, label='simulated data')
ax.scatter(S.z[near], signal[near], facecolor='none', edgecolor='k', s=30, label='signal at each SN')
bins = np.linspace(S.z[near].min(), S.z[near].max(), 7)
idx = np.digitize(S.z[near], bins)
bz, bm, be = [], [], []
for b in range(1, len(bins)):
    mm = idx == b
    if mm.sum() >= 3:
        w = 1 / err[near][mm] ** 2
        bz.append(np.mean(S.z[near][mm])); bm.append(np.sum(w * data[near][mm]) / w.sum()); be.append(w.sum() ** -0.5)
ax.errorbar(bz, bm, yerr=be, fmt='s', color='tab:red', ms=7, capsize=3, label='binned data (diag. weights)')
ax.axhline(0, color='gray', lw=0.8)
ax.axvline(zc, color='gray', ls=':', lw=1)
ax.set_xlabel('z (CMB frame)')
ax.set_ylabel(r'$\Delta\mu$ [mag]')
ax.set_title(f'(c) SNe within 2R of the void ({near.sum()})', fontsize=10)
ax.legend(fontsize=7)

# (d) control: SNe far from the void, similar redshift range
ax = fig.add_subplot(gs[1, 2])
ctrl = (d3 > 1.5 * extent) & (S.z > bins[0]) & (S.z < bins[-1])
ax.errorbar(S.z[ctrl], data[ctrl], yerr=err[ctrl], fmt='o', ms=3, color='gray', alpha=0.5, label='simulated data')
ax.scatter(S.z[ctrl], signal[ctrl], facecolor='none', edgecolor='k', s=20, label='signal (~0)')
ax.axhline(0, color='gray', lw=0.8)
ax.set_xlabel('z (CMB frame)')
ax.set_ylabel(r'$\Delta\mu$ [mag]')
ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1])
ax.set_title(f'(d) control: SNe far from the void, same z range ({ctrl.sum()})', fontsize=10)
ax.legend(fontsize=7)

fig.suptitle('Injected void in the low-z Pantheon+ footprint (simulation'+(', amplitude exaggerated' if unphysical else '')+')', fontsize=13)
tag = f'injection_example_{args.profile}_R{R:.0f}_A{args.A:+.1f}'
for ext in ['pdf', 'png']:
    fig.savefig(os.path.join(OUT, f'{tag}.{ext}'), dpi=130, bbox_inches='tight')
print('saved', os.path.join(OUT, tag + '.png'))
