"""Large-type single-message figures for the presentation deck: python src/slide_figs.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures as F
from figures import COL, LAB, INK, INK2, GRID, TRUTH, HZ, ellipse, load, stack, plt
from truth import build_truth
from experiments import TEST, NAMES, GAPS, SYNTH

OUT = os.path.join(F.ROOT, 'figures', 'slides')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 20, 'axes.titlesize': 22, 'axes.labelsize': 21, 'xtick.labelsize': 18,
                     'ytick.labelsize': 18, 'legend.fontsize': 18, 'lines.linewidth': 3.0, 'axes.facecolor': 'white',
                     'axes.linewidth': 1.2, 'xtick.major.width': 1.2, 'ytick.major.width': 1.2, 'xtick.major.size': 6,
                     'ytick.major.size': 6, 'xtick.minor.size': 3, 'ytick.minor.size': 3, 'grid.linewidth': 0.8,
                     'figure.constrained_layout.use': False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig); print('saved', name)


def label_end(a, x, y, text, color, ylab=None):
    ylab = y if ylab is None else ylab
    a.annotate(text, (x, y), xytext=(x + 0.35, ylab), textcoords='data', color=INK, fontsize=17, va='center',
               annotation_clip=False,
               arrowprops=dict(arrowstyle='-', color=color, lw=1.5, shrinkA=0, shrinkB=4))
    a.plot([x], [y], 'o', color=color, ms=8, clip_on=False)


def gap():
    res = load('outage')
    fig, a = plt.subplots(figsize=(15, 7.2))
    ylab = {'CA': 900, 'CTRA': 580, 'CTRV': 380, 'CV': 250, 'CTRA-P': 165, 'MAP': None}
    for n in NAMES:
        E = stack(res, f'{n}/err', TEST)
        med = np.median(E, 1)
        a.plot(HZ[1:], med[1:], color=COL[n], lw=3.4 if n in ('CV', 'CTRA-P', 'MAP') else 2.2)
        if n == 'MAP':
            a.fill_between(HZ[1:], np.percentile(E, 25, 1)[1:], np.percentile(E, 75, 1)[1:], color=COL[n], alpha=0.12, lw=0)
        label_end(a, 10, med[-1], f'{LAB[n]}  {med[-1]:.0f} m', COL[n], ylab[n])
    a.axvspan(0, 3, color='#999999', alpha=0.10, lw=0)
    a.text(0.15, 900, 'turn-aware\nhelps here', color=INK2, fontsize=17, va='top')
    a.set_yscale('log'); a.set_xlim(0, 10); a.set_ylim(0.8, 1500)
    a.set_xlabel('GNSS outage length [s]'); a.set_ylabel('median horizontal error at end of gap [m]')
    a.spines['right'].set_visible(False)
    save(fig, 's_gap')


def data():
    tr = build_truth('monza'); d = tr['diag']
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.2))
    a = ax[0]
    bins = np.linspace(-9, 9, 37)
    a.hist(d['res_along'], bins, color=COL['CV'], alpha=0.85, ec='white', label=f"along-track  σ = {np.std(d['res_along']):.1f} m")
    a.hist(d['res_cross'], bins, color=COL['CA'], alpha=0.85, ec='white', label=f"cross-track  σ = {np.std(d['res_cross']):.1f} m")
    a.legend(loc='upper left', frameon=False); a.set_xlabel('raw sample − smoothed path [m]'); a.set_ylabel('samples')
    a.set_title('Residual is along-track: ~40 ms timestamp jitter', loc='left')
    a = ax[1]
    a.scatter(d['raw_t'][1:], d['raw_fd_speed'] * 3.6, s=14, color=INK2, alpha=0.45, label='raw finite difference')
    a.plot(d['chan_t'], d['chan_v'] * 3.6, color=COL['CA'], lw=2.4, label='car Speed channel (independent)')
    a.plot(tr['t'], tr['v'] * 3.6, color=TRUTH, lw=2.0, label='smoothed reference path')
    a.set_ylim(0, 450); a.set_xlim(0, tr['lap_time']); a.set_xlabel('lap time [s]'); a.set_ylabel('speed [km/h]')
    a.legend(loc='lower right', frameon=True, fontsize=15)
    a.set_title('Validated against an independent channel', loc='left')
    fig.tight_layout(); save(fig, 's_data')


def case():
    d = load('case')[0]['monaco_tunnel']; tr = d['truth']; k0, k1 = d['k0'], d['k1']
    fig, a = plt.subplots(figsize=(10, 9))
    pad = slice(k0 - 25, k1 + 15)
    a.plot(tr['p'][pad, 0], tr['p'][pad, 1], color=GRID, lw=16, solid_capstyle='round', zorder=0)
    a.plot(tr['p'][pad, 0], tr['p'][pad, 1], color=TRUTH, lw=3, zorder=5)
    names = ['CV', 'CTRV', 'CTRA-P', 'MAP']
    for n in names:
        M, C = d[n]['M'], d[n]['C']
        a.plot(M[:, 0], M[:, 1], color=COL[n], lw=3.2)
        ellipse(a, M[-1], C[-1], COL[n], alpha=0.05, lw=2.0)
        a.plot(*M[-1], 'o', color=COL[n], ms=13, mec='white', mew=2, zorder=6)
        e = np.linalg.norm(M[-1] - tr['p'][k1, :2])
        off = (-24, 34) if n == 'MAP' else (14, -6)
        a.annotate(f'{LAB[n]}: {e:.0f} m', M[-1], xytext=off, textcoords='offset points', ha='right' if n == 'MAP' else 'left',
                   fontsize=20, color=INK, zorder=8, bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.9))
    a.plot(*tr['p'][k0, :2], 's', color=INK, ms=14, zorder=7)
    a.annotate('GNSS lost', tr['p'][k0, :2], xytext=(14, 0), textcoords='offset points', fontsize=18, color=INK)
    a.plot(*tr['p'][k1, :2], '*', color=INK, ms=24, zorder=7)
    a.annotate('GNSS back (truth)', tr['p'][k1, :2], xytext=(-10, -44), textcoords='offset points', fontsize=18, color=INK, ha='right', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.9))
    allp = np.vstack([tr['p'][pad, :2]] + [d[n]['M'] for n in names])
    lo, hi = allp.min(0), allp.max(0); c = (lo + hi) / 2; h = 0.6 * (hi - lo).max()
    a.set_xlim(c[0] - h, c[0] + h); a.set_ylim(c[1] - h, c[1] + h); a.set_aspect('equal')
    a.set_xlabel('East [m]'); a.set_ylabel('North [m]')
    save(fig, 's_case')


def offmodel():
    res = load('synth')
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.0), sharey=True)
    titles = {'constant_turn': 'Control: constant-radius turn', 'chicane': 'Off-model: chicane',
              'trail_brake_hairpin': 'Off-model: trail-braking hairpin'}
    for a, kind in zip(ax, SYNTH):
        rr = [r for r in res if r['kind'] == kind]
        k0, k1 = rr[0]['k0'], rr[0]['k1']
        t = np.arange(k1 - k0 + 1) / 10
        ends = []
        for n in NAMES[:-1]:
            E = np.median(np.array([r[f'{n}/err'] for r in rr]), 0)
            a.plot(t[1:], E[1:], color=COL[n], lw=3)
            ends.append((E[-1], n))
        best = min(ends)[1]
        a.set_title(f'{titles[kind]}\nbest at end: {LAB[best]}', loc='left', fontsize=19)
        a.set_yscale('log'); a.set_xlabel('time into outage [s]')
    ax[0].set_ylabel('median error, 30 runs [m]')
    for n in NAMES[:-1]:
        ax[2].plot([], [], color=COL[n], lw=3, label=LAB[n])
    ax[2].legend(loc='lower right', fontsize=15, frameon=True)
    fig.tight_layout(); save(fig, 's_offmodel')


def consistency():
    res = load('outage')
    fig, a = plt.subplots(figsize=(11, 6.6))
    for n in NAMES:
        Cv = stack(res, f'{n}/cov', TEST).astype(float).mean(1)
        a.plot(HZ[1:], Cv[1:], color=COL[n], lw=3, label=LAB[n])
    a.axhline(0.95, color=INK2, ls='--', lw=1.5); a.text(0.2, 0.975, 'ideal: 95%', color=INK2, fontsize=17)
    a.set_ylim(0, 1.05); a.set_xlim(0, 10); a.set_xlabel('outage length [s]')
    a.set_ylabel('truth inside predicted 95% ellipse')
    a.legend(ncol=3, loc='lower right', frameon=True, fontsize=17)
    save(fig, 's_consistency')


def partial_bridge():
    res = load('partial')
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.4))
    a = ax[0]
    for n in ['CV', 'CTRA-P', 'MAP']:
        meds = [np.median(np.concatenate([r[f'{n}/K{K}'] for r in res if r['track'] in TEST], 0)[:, -1]) for K in range(4)]
        a.plot(range(4), meds, marker='o', ms=11, color=COL[n], lw=3, label=LAB[n])
    a.set_xticks(range(4)); a.set_xticklabels(['0', '1', '2', '3']); a.set_yscale('log')
    a.set_xlabel('satellites still tracked'); a.set_ylabel('median error after 5 s [m]')
    a.set_title('Partial sky: 3 satellites ≈ full accuracy', loc='left'); a.legend(frameon=False)
    a = ax[1]
    br = load('bridge'); g = np.array(GAPS) / 10
    for n in ['CV', 'CTRA', 'MAP']:
        f = [np.median(np.concatenate([r[f'{n}/G{G}/filt'] for r in br if r['track'] in TEST])) for G in GAPS]
        s = [np.median(np.concatenate([r[f'{n}/G{G}/smooth'] for r in br if r['track'] in TEST])) for G in GAPS]
        a.plot(g, f, color=COL[n], lw=3, marker='o', ms=9, label=f'{LAB[n]} real-time')
        a.plot(g, s, color=COL[n], lw=3, ls='--', marker='s', ms=9, label=f'{LAB[n]} RTS smoother')
    a.set_yscale('log'); a.set_xlabel('gap length [s]'); a.set_ylabel('max error inside gap [m]')
    a.set_title('Offline: linear RTS bridges gaps; ERTS fails', loc='left')
    a.legend(frameon=False, fontsize=15, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); save(fig, 's_partial_bridge')


if __name__ == '__main__':
    gap(); data(); case(); offmodel(); consistency(); partial_bridge()
