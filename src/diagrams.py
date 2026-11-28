"""Problem-statement and system diagrams for the ION paper (same typography as figures.py).
python src/diagrams.py  ->  figures/fig_problem.pdf, figures/fig_system.pdf"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figures import COL, LAB, INK, INK2, TEXTW, ellipse, load, panel, save, plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle


def fig_problem():
    fig, ax = plt.subplots(1, 2, figsize=(TEXTW, 2.55), gridspec_kw=dict(width_ratios=[1.15, 1]))
    # (a) timeline
    a = ax[0]; a.set_xlim(0, 10); a.set_ylim(0, 4.2); a.axis('off')
    a.add_patch(Rectangle((0.3, 2.55), 3.2, 0.5, fc='#DCEBF5', ec=INK, lw=0.6))
    a.add_patch(Rectangle((3.5, 2.55), 4.0, 0.5, fc='#F3F3F3', ec=INK, lw=0.6, hatch='////'))
    a.add_patch(Rectangle((7.5, 2.55), 2.2, 0.5, fc='#DCEBF5', ec=INK, lw=0.6))
    a.text(1.9, 2.8, r'$\rho_k^i,\ \dot\rho_k^i$ available', ha='center', va='center', fontsize=7)
    a.text(5.5, 3.3, r'outage of length $L$: no measurements', ha='center', fontsize=7)
    a.text(8.6, 2.8, 'reacquisition', ha='center', va='center', fontsize=7)
    for x, s in [(3.5, r'$t_0$'), (7.5, r'$t_0+L$')]:
        a.plot([x, x], [2.35, 3.25], color=INK, lw=0.8); a.text(x, 2.05, s, ha='center', fontsize=8)
    a.annotate('', (7.45, 1.35), (3.55, 1.35), arrowprops=dict(arrowstyle='-|>', lw=0.8, color=COL['CTRA-P']))
    a.text(5.5, 1.5, r'open-loop prediction $\hat{\mathbf{x}}_{\mathcal{M}}(t)$, $\mathbf{P}_{\mathcal{M}}(t)$', ha='center', fontsize=7.5)
    for x in (3.5, 7.5):
        a.plot([x, x], [0.95, 1.2], color=INK2, lw=0.5)
    a.text(3.5, 0.55, r'start: EKF $\hat{\mathbf{x}}(t_0)$, $\mathbf{P}(t_0)$', ha='center', fontsize=7.5)
    a.text(7.5, 0.55, r'score: $e_{\mathcal{M}}(L)$, NEES, coverage', ha='center', fontsize=7.5)
    a.text(0.3, 3.95, 'time', fontsize=7, color=INK2)
    a.annotate('', (9.8, 3.85), (1.0, 3.85), arrowprops=dict(arrowstyle='-|>', lw=0.6, color=INK2))
    panel(a, 'a', 'Outage experiment')
    # (b) geometry on a real corner (Monza, 4-s outage)
    d = load('case')[0]['monza_parabolica']; tr = d['truth']; k0, k1 = d['k0'], d['k1']
    a = ax[1]
    o = tr['p'][k0, :2]
    sl = slice(k0 - 20, k1 + 12)
    a.plot(tr['p'][sl, 0] - o[0], tr['p'][sl, 1] - o[1], color='#D0D0D0', lw=5, solid_capstyle='round', zorder=0)
    a.plot(tr['p'][sl, 0] - o[0], tr['p'][sl, 1] - o[1], color=TRUTH_C, lw=1.1, label=r'truth $\mathbf{p}(t)$', zorder=3)
    for n in ['CV', 'CTRV', 'MAP']:
        M, C = d[n]['M'] - o, d[n]['C']
        a.plot(M[:, 0], M[:, 1], color=COL[n], lw=1.1, label=LAB[n])
        ellipse(a, M[-1], C[-1], COL[n], alpha=0.07, lw=0.7)
        a.plot(*M[-1], 'o', color=COL[n], ms=3.5, mec='white', mew=0.5, zorder=5)
    pT = tr['p'][k1, :2] - o; pC = d['CV']['M'][-1] - o
    a.annotate('', pT, pC, arrowprops=dict(arrowstyle='<->', lw=0.8, color=INK))
    mid = (pT + pC) / 2
    a.text(mid[0] + 8, mid[1], r'$e_{\mathrm{CV}}(L)$', fontsize=8)
    a.plot(0, 0, 's', color=INK, ms=4); a.text(6, -14, r'$t_0$', fontsize=8)
    a.plot(*pT, '*', color=INK, ms=7, zorder=6); a.text(pT[0] - 4, pT[1] + 10, r'$t_0+L$', fontsize=8, ha='right')
    a.set_aspect('equal'); a.set_xlabel('East [m]'); a.set_ylabel('North [m]')
    allp = np.vstack([tr['p'][sl, :2] - o] + [d[n]['M'] - o for n in ['CV', 'CTRV', 'MAP']])
    lo, hi = allp.min(0), allp.max(0); c = (lo + hi) / 2; h = 0.6 * (hi - lo).max()
    a.set_xlim(c[0] - h, c[0] + h); a.set_ylim(c[1] - h, c[1] + h)
    a.legend(loc='lower left', fontsize=6.5)
    panel(a, 'b', '4-s outage in a Monza corner, 95% ellipses')
    save(fig, 'fig_problem')


TRUTH_C = INK


def box(a, x, y, w, h, title, body, ec, fc='#FFFFFF'):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.08', fc=fc, ec=ec, lw=0.9))
    a.text(x + w / 2, y + h - 0.17, title, ha='center', va='top', fontsize=7.6, fontweight='bold')
    a.text(x + w / 2, y + h - 0.47, body, ha='center', va='top', fontsize=6.6, linespacing=1.25)


def arrow(a, p, q, text=None, dy=0.1, **kw):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=0.8, color=INK, **kw))
    if text:
        a.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha='center', va='bottom', fontsize=6.5)


def fig_system():
    fig, a = plt.subplots(figsize=(TEXTW, 2.45)); a.set_xlim(0, 14); a.set_ylim(0.4, 5.0); a.axis('off')
    W, H, y = 2.35, 1.78, 2.5
    xs = [0.05, 2.85, 5.65, 8.45, 11.25]
    box(a, xs[0], y, W, H, 'Reference truth', 'raw F1 positions\n(OpenF1, ~4 Hz)\ncubic smoothing spline\n' + r'$\lambda$ chosen by Speed channel' + '\n10-Hz $\\mathbf{p}, v, \\psi, a, \\omega$', INK2)
    box(a, xs[1], y, W, H, 'GNSS simulator', '24-sat GPS, 10° mask\npseudorange + Doppler\nwhite + 60-s Gauss–Markov\nTCXO clock $b, d$\nseeded at 10 Hz', COL['CV'])
    box(a, xs[2], y, W, H, 'Tightly coupled EKF', r'state $[\mathbf{x}_{\mathcal{M}}, b, d]$' + '\nRK4 mean, FD Jacobian\nVan Loan $\\mathbf{Q}_d$\nJoseph update\nany # of satellites', COL['CTRA-P'])
    box(a, xs[3], y, W, H, 'Outage & prediction', 'mask all sats for $L$ s\n(or keep $K\\leq3$)\nopen-loop propagation\nor RTS smoothing', COL['CTRA-P'])
    box(a, xs[4], y, W, H, 'Evaluation', r'$e_{\mathcal{M}}(L)$ vs. truth' + '\nNEES, 95% coverage\npaired Wilcoxon,\nblock bootstrap CI', INK2)
    for i in range(4):
        arrow(a, (xs[i] + W, y + H / 2), (xs[i + 1], y + H / 2))
    a.text((xs[0] + W + xs[1]) / 2, y + H / 2 + 0.12, r'$\mathbf{p}(t)$', ha='center', fontsize=7)
    a.text((xs[1] + W + xs[2]) / 2, y + H / 2 + 0.12, r'$\rho,\dot\rho$', ha='center', fontsize=7)
    a.text((xs[2] + W + xs[3]) / 2, y + H / 2 + 0.12, r'$\hat{\mathbf{x}},\mathbf{P}$', ha='center', fontsize=7)
    a.text((xs[3] + W + xs[4]) / 2, y + H / 2 + 0.12, r'$\hat{\mathbf{p}}_{\mathcal{M}}$', ha='center', fontsize=7)
    # truth feed to evaluation
    yt = y + H + 0.38
    a.plot([xs[0] + W / 2, xs[0] + W / 2, xs[4] + W / 2], [y + H, yt, yt], color=INK2, lw=0.7, ls=(0, (3, 2)))
    a.add_patch(FancyArrowPatch((xs[4] + W / 2, yt), (xs[4] + W / 2, y + H), arrowstyle='-|>', mutation_scale=7, lw=0.7, color=INK2))
    a.text(7.0, yt + 0.06, r'truth $\mathbf{p}(t)$ is used only for scoring, never for tuning', ha='center', va='bottom', fontsize=6.6, color=INK2)
    # motion-model library
    models = [('CV', 'straight line'), ('CA', 'const. accel.'), ('CTRV', 'const. turn'), ('CTRA', 'turn + accel.'),
              ('CTRA-P', 'decay + envelope'), ('MAP', 'lap prior')]
    mw, mh, my = 1.62, 0.62, 0.55
    x0 = 7.0 - (6 * mw + 5 * 0.12) / 2
    for i, (n, s) in enumerate(models):
        x = x0 + i * (mw + 0.12)
        a.add_patch(FancyBboxPatch((x, my), mw, mh, boxstyle='round,pad=0,rounding_size=0.06', fc='#FFFFFF', ec=COL[n], lw=1.2))
        a.text(x + mw / 2, my + mh - 0.12, LAB[n], ha='center', va='top', fontsize=7, fontweight='bold', color=INK)
        a.text(x + mw / 2, my + 0.08, s, ha='center', va='bottom', fontsize=6.3, color=INK2)
    a.text(7.0, my + mh + 0.1, r'motion model $\mathcal{M}$ (one per run; identical measurement model, discretisation and tuning)',
           ha='center', va='bottom', fontsize=6.6, color=INK2)
    arrow(a, (xs[2] + W / 2, my + mh + 0.42), (xs[2] + W / 2, y), None)
    # tuning loop
    a.text(xs[2] + W / 2 + 0.15, y - 0.45, r'$\mathbf{q}^\star=\arg\min\,\mathcal{J}(\mathbf{q})$ on training laps', fontsize=6.5, color=INK2, ha='left', va='center')
    save(fig, 'fig_system')


if __name__ == '__main__':
    fig_problem(); fig_system()
