"""All report figures, drawn at final print size (IEEE-style two-column page).
python src/figures.py

Typography: Times New Roman text with STIX (Times-compatible) math, 8 pt, TrueType-embedded PDFs.
Sizes: COLW = one column (3.35 in), TEXTW = full text width (7.0 in) for the report's 0.75-in margins.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from truth import build_truth, MANEUVER_NAMES
from experiments import RES, ROOT, TEST, TRAIN, NAMES, GAPS, SYNTH

FIG = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)

# Okabe-Ito colour-blind-safe palette; the lap prior gets the strongest hue, truth is black.
COL = {'CV': '#0072B2', 'CA': '#E69F00', 'CTRV': '#56B4E9', 'CTRA': '#CC79A7', 'CTRA-P': '#D55E00', 'MAP': '#009E73'}
LAB = {'CV': 'CV', 'CA': 'CA', 'CTRV': 'CTRV', 'CTRA': 'CTRA', 'CTRA-P': 'CTRA-P', 'MAP': 'Lap prior'}
INK, INK2, GRID = '#111111', '#555555', '#DDDDDD'
TRUTH = '#111111'
COLW, TEXTW = 3.35, 7.0

STYLE = {
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'mathtext.rm': 'Times New Roman',
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.title_fontsize': 7, 'axes.titleweight': 'normal',
    'axes.linewidth': 0.6, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'xtick.top': True, 'ytick.right': True,
    'axes.grid': True, 'axes.grid.which': 'major', 'grid.color': GRID, 'grid.linewidth': 0.4, 'grid.linestyle': '-',
    'axes.axisbelow': True, 'axes.spines.top': True, 'axes.spines.right': True,
    'legend.frameon': True, 'legend.framealpha': 0.92, 'legend.edgecolor': '#BBBBBB', 'legend.fancybox': False,
    'legend.borderpad': 0.35, 'legend.handlelength': 1.8, 'legend.labelspacing': 0.25, 'legend.columnspacing': 1.0,
    'lines.linewidth': 1.1, 'lines.markersize': 3.5, 'patch.linewidth': 0.5,
    'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'figure.constrained_layout.use': True,
    'figure.constrained_layout.h_pad': 0.02, 'figure.constrained_layout.w_pad': 0.03,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True,
}
plt.rcParams.update(STYLE)
HZ = np.arange(101) / 10.0


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'))
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=300)
    plt.close(fig)
    print('saved', name)


def panel(a, letter, title=None):
    """IEEE-style panel label: '(a) title' set at the top-left above the axes."""
    a.set_title(f'({letter})' + (f' {title}' if title else ''), loc='left', pad=3)


def ellipse(ax, mu, C, color, k=2.4477, alpha=0.06, lw=0.8, ls='-', **kw):   # 95% for 2 dof: sqrt(5.991)
    w, V = np.linalg.eigh(C)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    W, H = 2 * k * np.sqrt(max(w[1], 0)), 2 * k * np.sqrt(max(w[0], 0))
    if alpha > 0:
        ax.add_patch(Ellipse(mu, W, H, angle=ang, fc=color, ec='none', alpha=alpha, **kw))
    ax.add_patch(Ellipse(mu, W, H, angle=ang, fc='none', ec=color, lw=lw, ls=ls, alpha=0.95, **kw))


def logy(a):
    a.set_yscale('log')
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))


def load(tag):
    return list(np.load(os.path.join(RES, tag + '.npy'), allow_pickle=True))


def stack(res, key, tracks):
    return np.concatenate([r[key] for r in res if r['track'] in tracks and key in r], axis=1)


# ------------------------------------------------------------------------------------------------
def fig_data():
    tr = build_truth('monza'); d = tr['diag']
    fig, ax = plt.subplots(1, 4, figsize=(TEXTW, 1.95), gridspec_kw=dict(width_ratios=[1, 1.05, 1.25, 1]))
    a = ax[0]
    rx, ry = d['raw_xy'][:, 0], d['raw_xy'][:, 1]
    k = int(np.argmax(np.abs(tr['a_lat']) * (tr['v'] < 40))); c = tr['p'][k, :2]
    sel = np.hypot(rx - c[0], ry - c[1]) < 300
    selt = np.hypot(tr['p'][:, 0] - c[0], tr['p'][:, 1] - c[1]) < 300
    a.plot(tr['p'][selt, 0] - c[0], tr['p'][selt, 1] - c[1], color=TRUTH, lw=0.9, label='reference (10 Hz)')
    a.scatter(rx[sel] - c[0], ry[sel] - c[1], s=7, color=COL['CA'], zorder=3, ec=INK, lw=0.25, label='raw (~4 Hz)')
    a.set_xlim(-170, 170); a.set_ylim(-170, 170); a.set_aspect('equal')
    a.set_xticks([-150, 0, 150]); a.set_yticks([-150, 0, 150])
    panel(a, 'a', 'Raw vs. reference'); a.legend(loc='lower left', handlelength=1.2)
    a.set_xlabel('$x$ [m]'); a.set_ylabel('$y$ [m]', labelpad=0)
    a = ax[1]
    bins = np.linspace(-9, 9, 37)
    sa, sc = np.std(d['res_along']), np.std(d['res_cross'])
    a.hist(d['res_along'], bins, color=COL['CV'], alpha=0.75, ec='white', lw=0.3, label=rf'along, $\sigma$={sa:.1f} m')
    a.hist(d['res_cross'], bins, color=COL['CA'], alpha=0.75, ec='white', lw=0.3, label=rf'cross, $\sigma$={sc:.1f} m')
    panel(a, 'b', 'Residuals'); a.set_xlabel('raw $-$ reference [m]'); a.set_ylabel('count', labelpad=1)
    a.legend(loc='upper left', handlelength=1.0)
    a = ax[2]
    rt = d['raw_t'][1:]
    a.scatter(rt, d['raw_fd_speed'] * 3.6, s=1.5, color='#999999', lw=0, label='raw finite diff.', rasterized=True)
    a.plot(d['chan_t'], d['chan_v'] * 3.6, color=COL['CA'], lw=1.0, label='Speed channel')
    a.plot(tr['t'], tr['v'] * 3.6, color=TRUTH, lw=0.7, label='reference path')
    a.set_ylim(0, 420); a.set_xlim(0, tr['lap_time']); a.set_xlabel('lap time [s]'); a.set_ylabel('speed [km/h]', labelpad=1)
    panel(a, 'c', f"Speed check (RMS {np.sqrt(np.mean(d['speed_err']**2)):.1f} m/s)")
    a.legend(loc='lower right', markerscale=4, handlelength=1.2)
    a = ax[3]
    for t in TEST + TRAIN:
        T = build_truth(t)
        a.scatter(T['a_lat'] / 9.81, T['a_long'] / 9.81, s=0.6, alpha=0.35, color=INK2, lw=0, rasterized=True)
    th = np.linspace(0, 2 * np.pi, 300)
    a.plot(5.5 * np.cos(th), np.where(np.sin(th) < 0, 5.5, 1.6) * np.sin(th), color=COL['CTRA-P'], lw=1.0, ls='--',
           label='CTRA-P envelope')
    a.set_aspect('equal'); a.set_xlabel('lateral [g]'); a.set_ylabel('longitudinal [g]', labelpad=0)
    a.set_xlim(-6.2, 6.2); a.set_ylim(-6.2, 3.2)
    panel(a, 'd', 'g-g diagram, 6 laps')
    a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.27), handlelength=1.6, frameon=False)
    fig.align_titles() if hasattr(fig, 'align_titles') else None
    save(fig, 'fig_data_pipeline')

    fig, a = plt.subplots(figsize=(COLW, 2.2))
    for t in TEST + TRAIN:
        T = build_truth(t)
        a.semilogx(T['diag']['lam_grid'], T['diag']['lam_cv'], marker='o', ms=2.5, lw=0.9, label=T['name'])
    a.set_xlabel(r'smoothing weight $\lambda$ [s$^3$]'); a.set_ylabel('Speed-channel RMS [m/s]')
    a.legend(ncol=2)
    save(fig, 'fig_lambda_cv')


def fig_tracks():
    fig, ax = plt.subplots(2, 3, figsize=(TEXTW, 3.5))
    norm = plt.Normalize(50, 350)
    for a, t in zip(ax.flat, TEST + TRAIN):
        T = build_truth(t)
        pts = T['p'][:, :2]
        seg = np.stack([pts[:-1], pts[1:]], 1)
        lc = LineCollection(seg, cmap='viridis', norm=norm, lw=1.6, capstyle='round')
        lc.set_array(T['v'][:-1] * 3.6); a.add_collection(lc)
        a.autoscale(); a.set_aspect('equal'); a.axis('off')
        role = 'training' if t in TRAIN else 'test'
        a.set_title(f"{T['name']} ({role})\n{T['lap_time']:.3f} s, car #{T['driver']}", fontsize=7.5)
    fig.colorbar(lc, ax=ax, shrink=0.75, aspect=25, pad=0.01, label='speed [km/h]')
    save(fig, 'fig_tracks')


# ------------------------------------------------------------------------------------------------
def fig_case():
    res = load('case')[0]
    for case in ['monaco_tunnel', 'monza_parabolica']:
        d = res[case]; tr = d['truth']; k0, k1 = d['k0'], d['k1']
        fig, ax = plt.subplots(1, 2, figsize=(TEXTW, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
        a = ax[0]
        a.plot(tr['p'][:, 0], tr['p'][:, 1], color='#C8C8C8', lw=2.2, solid_capstyle='round')
        a.plot(tr['p'][k0:k1 + 1, 0], tr['p'][k0:k1 + 1, 1], color=COL['CTRA-P'], lw=2.6, solid_capstyle='round')
        a.set_aspect('equal'); a.axis('off'); panel(a, 'a', f'{tr["name"]}: outage segment')
        a.annotate(f"{d['dur']:.1f} s, {tr['s'][k1]-tr['s'][k0]:.0f} m\nwithout satellites", tr['p'][(k0 + k1) // 2, :2],
                   xytext=(18, -28), textcoords='offset points', fontsize=7.5,
                   arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6))
        a = ax[1]
        pad = slice(max(k0 - 25, 0), k1 + 15)
        a.plot(tr['p'][pad, 0], tr['p'][pad, 1], color=TRUTH, lw=1.6, label='truth', zorder=5)
        for n in ['CV', 'CTRV', 'CTRA-P', 'MAP']:
            M, C = d[n]['M'], d[n]['C']
            a.plot(M[:, 0], M[:, 1], color=COL[n], lw=1.2,
                   label=f"{LAB[n]}: {np.linalg.norm(M[-1]-tr['p'][k1,:2]):.0f} m")
            for h in range(20, len(M) - 1, 20):
                ellipse(a, M[h], C[h], COL[n], alpha=0.0, lw=0.5, ls=(0, (1.5, 1.5)))
            ellipse(a, M[-1], C[-1], COL[n], alpha=0.08, lw=0.9)
            a.plot(*M[-1], 'o', color=COL[n], ms=4, mec='white', mew=0.6, zorder=6)
        a.plot(*tr['p'][k0, :2], 's', color=INK, ms=4.5, zorder=7)
        a.plot(*tr['p'][k1, :2], '*', color=INK, ms=8, zorder=7)
        a.set_aspect('equal')
        leg = a.legend(loc='best', title='error at GNSS return')
        leg.get_title().set_fontsize(7)
        allp = np.vstack([tr['p'][pad, :2]] + [d[n]['M'] for n in ['CV', 'CTRV', 'CTRA-P', 'MAP']])
        lo, hi = allp.min(0), allp.max(0); cm = (lo + hi) / 2; half = 0.56 * (hi - lo).max()
        a.set_xlim(cm[0] - half, cm[0] + half); a.set_ylim(cm[1] - half, cm[1] + half)
        a.set_xlabel('East [m]'); a.set_ylabel('North [m]')
        panel(a, 'b', 'Predicted paths and 95% ellipses')
        save(fig, f'fig_case_{case}')


def fig_gap_sweep(res):
    hsel = [5, 10, 20, 30, 50, 70, 100]
    fig, ax = plt.subplots(1, 2, figsize=(TEXTW, 2.45))
    a = ax[0]
    summary = {}
    for n in NAMES:
        E = stack(res, f'{n}/err', TEST)
        med, q1, q3 = np.median(E, 1), np.percentile(E, 25, 1), np.percentile(E, 75, 1)
        lw = 1.5 if n in ('CV', 'CTRA-P', 'MAP') else 1.0
        a.plot(HZ[1:], med[1:], color=COL[n], lw=lw, label=LAB[n])
        a.fill_between(HZ[1:], q1[1:], q3[1:], color=COL[n], alpha=0.12, lw=0)
        summary[n] = {f'{h/10:g}': [float(np.median(E[h])), float(np.percentile(E[h], 95))] for h in hsel}
    logy(a); a.set_xlabel('GNSS outage length [s]'); a.set_ylabel('horizontal error at end of gap [m]')
    panel(a, 'a', 'Median error (shaded: interquartile range)'); a.legend(ncol=2, loc='lower right')
    a.set_xlim(0, 10); a.set_ylim(0.3, 2000)
    a = ax[1]
    base = stack(res, 'CV/err', TEST)
    for n in NAMES[1:]:
        E = stack(res, f'{n}/err', TEST)
        ratio = np.median(E[1:], 1) / np.median(base[1:], 1)
        lw = 1.5 if n in ('CTRA-P', 'MAP') else 1.0
        a.plot(HZ[1:], ratio, color=COL[n], lw=lw, label=LAB[n])
    a.axhline(1, color=COL['CV'], lw=0.9, ls='--', label='CV (baseline)')
    a.axvspan(0, 3, color='#999999', alpha=0.10, lw=0)
    a.text(0.15, 2.6, 'turn-aware\nmodels help', fontsize=7, va='top', color=INK2)
    logy(a); a.set_ylim(0.01, 3)
    a.set_xlabel('GNSS outage length [s]'); a.set_ylabel('median error relative to CV')
    panel(a, 'b', 'Ratio to constant velocity'); a.legend(ncol=2, loc='lower left', handlelength=1.6); a.set_xlim(0, 10)
    save(fig, 'fig_gap_sweep')
    return summary


def fig_maneuver(res):
    fig, ax = plt.subplots(1, 3, figsize=(TEXTW, 2.2))
    out = {}
    man = np.concatenate([r['man'] for r in res if r['track'] in TEST])
    for j, (a, h) in enumerate(zip(ax, [10, 30, 50])):
        x = np.arange(3); w = 0.13
        for i, n in enumerate(NAMES):
            E = stack(res, f'{n}/err', TEST)[h]
            meds = [float(np.median(E[man == c])) for c in range(3)]
            out.setdefault(f'{h/10:g}', {})[n] = meds
            a.bar(x + (i - 2.5) * w, meds, w * 0.92, color=COL[n], label=LAB[n], lw=0)
        a.set_xticks(x); a.set_xticklabels(MANEUVER_NAMES); logy(a); a.grid(axis='x', visible=False)
        a.tick_params(axis='x', which='both', top=False, bottom=False)
        panel(a, 'abc'[j], f'{h/10:g}-s gap'); a.set_ylabel('median error [m]' if j == 0 else '')
    ax[0].legend(ncol=2, loc='upper left')
    save(fig, 'fig_maneuver')
    return out


def fig_heatmap(res, track='monza', h=20):
    tr = build_truth(track)
    rr = [r for r in res if r['track'] == track]
    ks = rr[0]['ks']
    ecv = np.median([r['CV/err'][h] for r in rr], 0); ect = np.median([r['CTRA-P/err'][h] for r in rr], 0)
    emap = np.median([r['MAP/err'][h] for r in rr], 0)
    fig, ax = plt.subplots(1, 3, figsize=(TEXTW, 2.5))
    vmax = np.percentile(ecv, 97)
    for j, (a, e, n) in enumerate(zip(ax, [ecv, ect, emap], ['CV', 'CTRA-P', 'MAP'])):
        a.plot(tr['p'][:, 0], tr['p'][:, 1], color='#E2E2E2', lw=3, zorder=0)
        sc = a.scatter(tr['p'][ks, 0], tr['p'][ks, 1], c=e, cmap='magma_r', vmin=0, vmax=vmax, s=6, ec='none')
        a.set_aspect('equal'); a.axis('off'); panel(a, 'abc'[j], f'{LAB[n]} (median {np.median(e):.1f} m)')
    fig.colorbar(sc, ax=ax, shrink=0.8, aspect=25, pad=0.01, label=f'error after a {h/10:g}-s gap starting here [m]')
    save(fig, f'fig_heatmap_{track}')


def fig_consistency(res):
    fig, ax = plt.subplots(1, 2, figsize=(TEXTW, 2.35))
    out = {}
    for n in NAMES:
        Cv = stack(res, f'{n}/cov', TEST).astype(float)
        Ne = stack(res, f'{n}/nees', TEST)
        ax[0].plot(HZ[1:], Cv.mean(1)[1:], color=COL[n], label=LAB[n])
        ax[1].plot(HZ[1:], np.median(Ne, 1)[1:], color=COL[n], label=LAB[n])
        out[n] = {f'{h/10:g}': float(Cv.mean(1)[h]) for h in [10, 30, 50, 100]}
    ax[0].axhline(0.95, color=INK, ls='--', lw=0.8); ax[0].text(9.85, 0.905, 'nominal 95%', ha='right', fontsize=7)
    ax[0].set_ylim(0, 1.02); ax[0].set_xlim(0, 10); ax[0].set_xlabel('outage length [s]')
    ax[0].set_ylabel('fraction inside 95% ellipse')
    panel(ax[0], 'a', 'Coverage of the predicted 95% region')
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=6, loc='outside upper center', frameon=False)
    ax[1].axhline(1.386, color=INK, ls='--', lw=0.8)
    ax[1].text(9.85, 1.6, r'$\chi^2_2$ median = 1.39', ha='right', fontsize=7)
    logy(ax[1]); ax[1].set_xlim(0, 10); ax[1].set_xlabel('outage length [s]'); ax[1].set_ylabel('median horizontal NEES')
    panel(ax[1], 'b', 'Normalised estimation error squared')
    save(fig, 'fig_consistency')
    return out


def fig_decomp(res):
    fig, a = plt.subplots(figsize=(COLW, 2.35))
    r0 = [r for r in res if r['seed'] == 0 and r['track'] in TEST]
    out = {}
    for n in ['CV', 'CTRV', 'CTRA', 'CTRA-P']:
        Et = np.concatenate([r[f'{n}/err_trueinit'] for r in r0], 1)
        Ef = np.concatenate([r[f'{n}/err'] for r in r0], 1)
        a.plot(HZ[1:], np.median(Ef, 1)[1:], color=COL[n], label=LAB[n])
        a.plot(HZ[1:], np.median(Et, 1)[1:], color=COL[n], ls=(0, (1.2, 1.2)), lw=1.4)
        out[n] = {f'{h/10:g}': [float(np.median(Et[h])), float(np.median(Ef[h]))] for h in [10, 30, 50]}
    h1 = [Line2D([], [], color=INK, lw=1.1), Line2D([], [], color=INK, lw=1.4, ls=(0, (1.2, 1.2)))]
    l1 = a.legend(loc='lower right', ncol=2)
    a.add_artist(l1)
    a.legend(h1, ['EKF onset state', 'true onset state'], loc='upper left')
    logy(a); a.set_xlim(0, 10); a.set_xlabel('outage length [s]'); a.set_ylabel('median horizontal error [m]')
    save(fig, 'fig_decomposition')
    return out


def fig_partial():
    res = load('partial')
    fig, a = plt.subplots(figsize=(COLW, 2.3))
    out = {}
    x = np.arange(4); w = 0.13
    for i, n in enumerate(NAMES):
        meds = []
        for K in range(4):
            E = np.concatenate([r[f'{n}/K{K}'] for r in res if r['track'] in TEST], 0)
            meds.append(float(np.median(E[:, -1])))
        out[n] = meds
        a.bar(x + (i - 2.5) * w, meds, w * 0.92, color=COL[n], label=LAB[n], lw=0)
    a.set_xticks(x); a.set_xticklabels(['0 (outage)', '1', '2', '3'])
    a.tick_params(axis='x', which='both', top=False, bottom=False); a.grid(axis='x', visible=False)
    a.set_xlabel('satellites still tracked (highest elevation)')
    logy(a); a.set_ylabel('median error after 5 s [m]'); a.legend(ncol=3, loc='upper right')
    a.set_ylim(0.5, 1500)
    save(fig, 'fig_partial')
    return out


def fig_bridge():
    res = load('bridge')
    fig, a = plt.subplots(figsize=(COLW, 2.4))
    out = {}
    for n in ['CV', 'CTRA', 'CTRA-P', 'MAP']:
        f = [np.median(np.concatenate([r[f'{n}/G{G}/filt'] for r in res if r['track'] in TEST])) for G in GAPS]
        s = [np.median(np.concatenate([r[f'{n}/G{G}/smooth'] for r in res if r['track'] in TEST])) for G in GAPS]
        g = np.array(GAPS) / 10
        a.plot(g, f, color=COL[n], marker='o', label=LAB[n])
        a.plot(g, s, color=COL[n], marker='s', mfc='white', ls=(0, (4, 1.5)))
        out[n] = dict(filt=list(map(float, f)), smooth=list(map(float, s)))
    h1 = [Line2D([], [], color=INK, marker='o'), Line2D([], [], color=INK, marker='s', mfc='white', ls=(0, (4, 1.5)))]
    l1 = a.legend(loc='lower right', ncol=2); a.add_artist(l1)
    a.legend(h1, ['real-time filter', 'RTS smoother'], loc='upper left')
    logy(a); a.set_xlabel('gap length [s]'); a.set_ylabel('median of max. error in gap [m]')
    save(fig, 'fig_bridge')
    return out


def fig_synth():
    res = load('synth')
    fig, ax = plt.subplots(2, 3, figsize=(TEXTW, 3.75), gridspec_kw=dict(height_ratios=[1.25, 1]))
    out = {}
    titles = {'constant_turn': 'Control: constant-radius turn',
              'chicane': 'Off-model: chicane',
              'trail_brake_hairpin': 'Off-model: trail-braking hairpin'}
    names = NAMES[:-1]
    for j, kind in enumerate(SYNTH):
        r0 = [r for r in res if r['kind'] == kind and r['seed'] == 0][0]
        tr, k0, k1 = r0['truth'], r0['k0'], r0['k1']
        a = ax[0, j]
        sl = slice(k0 - 20, k1 + 10)
        a.plot(tr['p'][sl, 0], tr['p'][sl, 1], color=TRUTH, lw=1.6, label='truth')
        for n in names:
            M, C = r0[f'{n}/M'], r0[f'{n}/C']
            a.plot(M[:, 0], M[:, 1], color=COL[n], label=LAB[n])
            ellipse(a, M[-1], C[-1], COL[n], alpha=0.05, lw=0.7)
        a.plot(*tr['p'][k0, :2], 's', color=INK, ms=4)
        a.plot(*tr['p'][k1, :2], '*', color=INK, ms=7, zorder=7)
        a.set_aspect('equal', adjustable='box'); panel(a, 'abc'[j], titles[kind])
        allp = np.vstack([tr['p'][sl, :2]] + [r0[f'{n}/M'] for n in names])
        lo, hi = allp.min(0), allp.max(0); cmid = (lo + hi) / 2; half = 0.56 * (hi - lo).max()
        a.set_xlim(cmid[0] - half, cmid[0] + half); a.set_ylim(cmid[1] - half, cmid[1] + half)
        a.set_xlabel('East [m]'); a.set_ylabel('North [m]' if j == 0 else '')
        a = ax[1, j]
        rr = [r for r in res if r['kind'] == kind]
        t = np.arange(k1 - k0 + 1) / 10
        out[kind] = {}
        for n in names:
            E = np.array([r[f'{n}/err'] for r in rr])
            Cv = np.array([r[f'{n}/cov'] for r in rr])
            a.plot(t[1:], np.median(E, 0)[1:], color=COL[n], label=LAB[n])
            out[kind][n] = dict(err_end=float(np.median(E[:, -1])), err_2s=float(np.median(E[:, 20])), cover_end=float(Cv[:, -1].mean()))
        logy(a); a.set_xlim(0, t[-1]); a.set_xlabel('time into outage [s]')
        a.set_ylabel('median error, 30 runs [m]' if j == 0 else '')
        panel(a, 'def'[j])
    ax[0, 0].legend(loc='upper left', ncol=1)
    save(fig, 'fig_offmodel')
    return out


def fig_ablation(res):
    rn = load('outage_nodoppler')
    fig, a = plt.subplots(figsize=(COLW, 2.35))
    out = {}
    for n in ['CV', 'CTRA', 'CTRA-P', 'MAP']:
        Ed = np.concatenate([r[f'{n}/err'] for r in res if r['track'] in TEST and r['seed'] < 2], 1)
        En = stack(rn, f'{n}/err', TEST)
        a.plot(HZ[1:], np.median(Ed, 1)[1:], color=COL[n], label=LAB[n])
        a.plot(HZ[1:], np.median(En, 1)[1:], color=COL[n], ls=(0, (1.2, 1.2)), lw=1.4)
        out[n] = {f'{h/10:g}': [float(np.median(Ed[h])), float(np.median(En[h]))] for h in [10, 30, 50]}
    h1 = [Line2D([], [], color=INK), Line2D([], [], color=INK, lw=1.4, ls=(0, (1.2, 1.2)))]
    l1 = a.legend(loc='lower right', ncol=2); a.add_artist(l1)
    a.legend(h1, ['pseudorange + Doppler', 'pseudorange only'], loc='upper left')
    logy(a); a.set_xlim(0, 10); a.set_xlabel('outage length [s]'); a.set_ylabel('median horizontal error [m]')
    save(fig, 'fig_ablation_doppler')
    return out


def fig_tuning():
    j = json.load(open(os.path.join(RES, 'tuning.json')))
    fig, ax = plt.subplots(1, 2, figsize=(TEXTW, 2.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
    out = {}
    for n in ['CV', 'CA', 'CTRV', 'CTRA', 'CTRA-P', 'MAP']:
        rows = j['grid'][n]['rows']
        nll = np.array([r['nll'] for r in rows]); e2 = np.array([r['e2_med'] for r in rows])
        ax[0].scatter(nll - nll.min(), e2, s=5, color=COL[n], label=LAB[n], alpha=0.8, lw=0)
        i = np.argmin(nll); ax[0].scatter([0], [e2[i]], s=40, color=COL[n], ec=INK, lw=0.5, marker='*', zorder=5)
        out[n] = dict(ml_e2=float(e2[i]), best_e2=float(e2.min()))
    ax[0].set_xscale('symlog', linthresh=10); logy(ax[0]); ax[0].set_ylim(2, 80)
    ax[0].set_xlabel(r'$\Delta$ negative log-likelihood from best (training laps)'); ax[0].set_ylabel('2-s outage error [m]')
    panel(ax[0], 'a', r'Likelihood choice ($\star$) vs. outage error'); ax[0].legend(ncol=2, loc='upper right', markerscale=2)
    rows = j['grid']['CTRA']['rows']
    qj = sorted(set(r['q']['q_j'] for r in rows)); qo = sorted(set(r['q']['q_om'] for r in rows))
    Z = np.full((len(qo), len(qj)), np.nan)
    for r in rows:
        Z[qo.index(r['q']['q_om']), qj.index(r['q']['q_j'])] = r['nll']
    im = ax[1].imshow(Z - np.nanmin(Z), origin='lower', cmap='viridis_r', aspect='auto',
                      extent=[np.log10(qj[0]), np.log10(qj[-1]), np.log10(qo[0]), np.log10(qo[-1])],
                      norm=matplotlib.colors.SymLogNorm(10))
    ax[1].grid(False)
    fig.colorbar(im, ax=ax[1], label=r'$\Delta$ NLL', pad=0.01)
    ax[1].set_xlabel(r'$\log_{10} q_j$ [m$^2$/s$^5$]'); ax[1].set_ylabel(r'$\log_{10} q_\omega$ [rad$^2$/s$^3$]')
    panel(ax[1], 'b', 'CTRA likelihood surface')
    save(fig, 'fig_tuning')
    return out


def stats(res):
    """Paired comparisons vs CV with moving-block bootstrap CIs (blocks of 4 starts = 2 s)."""
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(0)
    out = {}
    for h in [5, 10, 20, 30, 50, 100]:
        base = stack(res, 'CV/err', TEST)[h]
        for n in NAMES[1:]:
            E = stack(res, f'{n}/err', TEST)[h]
            d = np.log(E / base)
            nb = len(d) // 4
            blocks = d[:nb * 4].reshape(nb, 4)
            boots = [np.exp(np.median(blocks[rng.integers(0, nb, nb)].ravel())) for _ in range(1000)]
            p = wilcoxon(E, base).pvalue
            out.setdefault(f'{h/10:g}', {})[n] = dict(ratio=float(np.exp(np.median(d))), ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                                     win=float(np.mean(E < base)), p=float(p), n=int(len(d)))
    return out


def filt_table(res):
    out = {}
    for n in NAMES:
        e = np.concatenate([r[f'{n}/filt_err'] for r in res if r['track'] in TEST])
        ne = np.concatenate([r[f'{n}/filt_nees'] for r in res if r['track'] in TEST])
        out[n] = dict(rms=float(np.sqrt(np.mean(e ** 2))), p95=float(np.percentile(e, 95)), nees_mean=float(ne.mean()))
    return out


def per_track(res):
    out = {}
    for t in TEST + TRAIN:
        out[t] = {n: [float(np.median(stack(res, f'{n}/err', [t])[h])) for h in (10, 30, 50)] for n in NAMES}
    return out


if __name__ == '__main__':
    S = {}
    fig_data(); fig_tracks(); fig_case()
    res = load('outage')
    S['gap'] = fig_gap_sweep(res); S['maneuver'] = fig_maneuver(res)
    for t in ['monza', 'montecarlo']:
        fig_heatmap(res, t)
    S['consistency'] = fig_consistency(res); S['decomp'] = fig_decomp(res)
    S['stats'] = stats(res); S['filt'] = filt_table(res); S['per_track'] = per_track(res)
    S['partial'] = fig_partial(); S['bridge'] = fig_bridge(); S['synth'] = fig_synth()
    S['ablation'] = fig_ablation(res); S['tuning'] = fig_tuning()
    json.dump(S, open(os.path.join(RES, 'summary.json'), 'w'), indent=1)
    print('summary written')
