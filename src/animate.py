"""Animated GIF of the Monaco-tunnel outage for the presentation: python src/animate.py"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figures import COL, LAB, INK, INK2, GRID, ellipse, load, FIG, plt
plt.rcParams.update({'font.size': 14, 'legend.fontsize': 13, 'legend.title_fontsize': 13, 'axes.titlesize': 16,
                     'figure.constrained_layout.use': False, 'axes.grid': False, 'xtick.top': False, 'ytick.right': False})

d = load('case')[0]['monaco_tunnel']
tr, k0, k1 = d['truth'], d['k0'], d['k1']
names = ['CV', 'CTRV', 'CTRA-P', 'MAP']
pre, post = 25, 12
frames = list(range(k0 - pre, k1 + post))
fig, ax = plt.subplots(figsize=(6.4, 7.0))
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93)
allp = np.vstack([tr['p'][k0 - pre:k1 + post, :2]] + [d[n]['M'] for n in names])
lo, hi = allp.min(0), allp.max(0); m = 0.1 * (hi - lo).max()


def draw(k):
    ax.clear()
    ax.set_xlim(lo[0] - m, hi[0] + m); ax.set_ylim(lo[1] - m, hi[1] + m); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.plot(tr['p'][k0 - pre:k1 + post, 0], tr['p'][k0 - pre:k1 + post, 1], color=GRID, lw=10, solid_capstyle='round')
    ax.plot(tr['p'][k0:k1 + 1, 0], tr['p'][k0:k1 + 1, 1], color='#d9d8d3', lw=10)
    ax.plot(*tr['p'][k, :2], 'o', color=INK, ms=11, zorder=10)
    out = k0 <= k <= k1
    if k >= k0:
        h = min(k, k1) - k0
        for n in names:
            M, C = d[n]['M'], d[n]['C']
            ax.plot(M[:h + 1, 0], M[:h + 1, 1], color=COL[n], lw=2.5, label=f'{LAB[n]}: {np.linalg.norm(M[h]-tr["p"][k0+h,:2]):.0f} m')
            ellipse(ax, M[h], C[h], COL[n], alpha=0.18, lw=1.5)
            ax.plot(*M[h], 'o', color=COL[n], ms=8, mec='white', mew=1.5, zorder=9)
        ax.legend(loc='lower left', title='position error', frameon=True, prop={'family': 'serif', 'size': 13})
    status = 'GNSS OUTAGE (tunnel)  t = %.1f s' % ((k - k0) / 10) if out else ('GNSS available' if k < k0 else 'GNSS restored')
    ax.set_title(f'Monaco, {tr["v"][k]*3.6:.0f} km/h\n{status}', fontsize=16,
                 color=COL['CTRA-P'] if out else INK)


anim = FuncAnimation(fig, draw, frames=frames + [k1 + post - 1] * 15, interval=100)
anim.save(os.path.join(FIG, 'monaco_tunnel.gif'), writer=PillowWriter(fps=10), dpi=110)
print('saved gif')
