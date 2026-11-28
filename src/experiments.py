"""All experiments. Usage: python src/experiments.py [all|nominal|outage|partial|bridge|synth|case|ablation]"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from truth import build_truth, synth_scenario, TRACKS
from gnss import Scenario, keep_highest
from models import MODELS
from ekf import run_filter, open_loop, rts_smooth, horiz_metrics

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'results')
TRAIN, TEST = ['silverstone', 'suzuka'], ['monza', 'montecarlo', 'spa', 'singapore']
ALL_TRACKS = TEST + TRAIN
NAMES = ['CV', 'CA', 'CTRV', 'CTRA', 'CTRA-P', 'MAP']
SEEDS = range(5)
H_MAX = 100                      # 10 s open-loop horizon at 10 Hz
WARM = 50                        # first 5 s: filter convergence, never used as an outage start
_TUNE = None


def tuned():
    global _TUNE
    if _TUNE is None:
        j = json.load(open(os.path.join(RES, 'tuning.json')))
        _TUNE = {k: v['ml'] for k, v in j['grid'].items()}
    return _TUNE


def make(name, track=None):
    q = tuned()[name]
    if name == 'MAP':
        return MODELS[name](ref=build_truth(track + '_ref'), **q)
    return MODELS[name](**q)


def pos_of(model, X):
    return model.position(X)[0]


# ------------------------------------------------------------------ E1 nominal + E2 complete outage
def job_outage(args):
    track, seed, doppler, names = args
    tr = build_truth(track)
    scn = Scenario(tr, seed=seed, doppler=doppler)
    N = len(tr['t'])
    ks = np.arange(WARM, N - H_MAX - 1, 5)
    idx = ks[None, :] + np.arange(H_MAX + 1)[:, None]
    truth_xy = tr['p'][idx][..., :2]
    out = dict(track=track, seed=seed, ks=ks, man=tr['maneuver'][ks], v0=tr['v'][ks],
               dist=np.abs(tr['s'][idx] - tr['s'][ks][None]))
    acc = np.column_stack([np.gradient(tr['vel'][:, 0], scn.dt), np.gradient(tr['vel'][:, 1], scn.dt), np.zeros(N)])
    for name in names:
        m = make(name, track)
        o = run_filter(m, scn)
        p = pos_of(m, o['X'])
        e = np.linalg.norm(p[WARM:, :2] - tr['p'][WARM:, :2], axis=1)
        _, Jp = m.position(o['X'][WARM:])
        Cp = Jp[:, :2] @ o['P'][WARM:] @ np.swapaxes(Jp[:, :2], 1, 2)
        _, nees_f, cov_f = horiz_metrics(p[WARM:, :2], Cp, tr['p'][WARM:, :2])
        out[f'{name}/filt_err'] = e
        out[f'{name}/filt_nees'] = nees_f
        M, C, _, _ = open_loop(m, o['X'][ks], o['P'][ks], H_MAX, scn.dt)
        err, nees, cov = horiz_metrics(M, C, truth_xy)
        out[f'{name}/err'], out[f'{name}/nees'], out[f'{name}/cov'] = err.astype(np.float32), nees.astype(np.float32), cov
        if seed == 0 and doppler:      # model-structure error: prediction from the TRUE state
            X0 = np.array([m.from_kinematics(tr['p'][k], tr['vel'][k], acc[k], 0, 0) for k in ks])
            Mt, _, _, _ = open_loop(m, X0, np.repeat(np.eye(m.n)[None] * 1e-6, len(ks), 0), H_MAX, scn.dt)
            out[f'{name}/err_trueinit'] = np.linalg.norm(Mt - truth_xy, axis=-1).astype(np.float32)
    return out


def run_outage(doppler=True, seeds=SEEDS, names=NAMES, tag='outage'):
    jobs = [(t, s, doppler, names) for t in ALL_TRACKS for s in seeds]
    with Pool(8) as pool:
        res = pool.map(job_outage, jobs)
    np.save(os.path.join(RES, f'{tag}.npy'), np.array(res, dtype=object), allow_pickle=True)


# ------------------------------------------------------------------ E3 partial satellite visibility
def job_partial(args):
    track, seed, L = args
    tr = build_truth(track)
    scn = Scenario(tr, seed=seed)
    N = len(tr['t'])
    ks = np.arange(WARM, N - L - 1, 30)
    out = dict(track=track, seed=seed, ks=ks, man=tr['maneuver'][ks])
    for name in NAMES:
        m = make(name, track)
        full = run_filter(m, scn)
        for K in (0, 1, 2, 3):
            E = np.zeros((len(ks), L + 1))
            for j, k in enumerate(ks):
                sel = (lambda kk: False) if K == 0 else (lambda kk, K=K: keep_highest(K))
                o = run_filter(m, scn, sat_mask=sel, k_start=k, x0=full['Xp'][k], P0=full['Pp'][k], k_end=k + L + 1)
                p = pos_of(m, o['X'])
                E[j] = np.linalg.norm(p[:, :2] - tr['p'][k:k + L + 1, :2], axis=1)
            out[f'{name}/K{K}'] = E.astype(np.float32)
    return out


def run_partial(L=50, seeds=range(3)):
    jobs = [(t, s, L) for t in ALL_TRACKS for s in seeds]
    with Pool(8) as pool:
        res = pool.map(job_partial, jobs)
    np.save(os.path.join(RES, 'partial.npy'), np.array(res, dtype=object), allow_pickle=True)


# ------------------------------------------------------------------ E4 gap bridging (filter vs RTS smoother)
GAPS = (10, 30, 50, 100)


def job_bridge(args):
    track, seed = args
    tr = build_truth(track)
    scn = Scenario(tr, seed=seed)
    N = len(tr['t'])
    pre, post = 80, 50
    out = dict(track=track, seed=seed)
    for name in NAMES:
        m = make(name, track)
        full = run_filter(m, scn)
        for G in GAPS:
            ks = np.arange(WARM + pre, N - G - post, 80)
            ef, es = [], []
            for k in ks:
                k0 = k - pre
                sel = lambda kk, k=k, G=G: False if k <= kk < k + G else None
                o = run_filter(m, scn, sat_mask=sel, k_start=k0, x0=full['Xp'][k0], P0=full['Pp'][k0], k_end=k + G + post)
                Xs, _ = rts_smooth(m, o)
                g = slice(pre, pre + G)
                tru = tr['p'][k:k + G, :2]
                ef.append(np.linalg.norm(pos_of(m, o['X'][g])[:, :2] - tru, axis=1).max())
                es.append(np.linalg.norm(pos_of(m, Xs[g])[:, :2] - tru, axis=1).max())
            out[f'{name}/G{G}/filt'], out[f'{name}/G{G}/smooth'] = np.array(ef), np.array(es)
    return out


def run_bridge(seeds=range(2)):
    jobs = [(t, s) for t in ALL_TRACKS for s in seeds]
    with Pool(8) as pool:
        res = pool.map(job_bridge, jobs)
    np.save(os.path.join(RES, 'bridge.npy'), np.array(res, dtype=object), allow_pickle=True)


# ------------------------------------------------------------------ E5 off-model synthetic manoeuvres
SYNTH = ['constant_turn', 'chicane', 'trail_brake_hairpin']


def job_synth(args):
    kind, seed = args
    tr = synth_scenario(kind)
    scn = Scenario(tr, seed=1000 + seed)
    k0, k1 = [int(round(x / scn.dt)) for x in tr['outage']]
    out = dict(kind=kind, seed=seed, k0=k0, k1=k1)
    for name in NAMES[:-1]:
        m = make(name)
        sel = lambda kk: False if k0 <= kk < k1 else None
        o = run_filter(m, scn, sat_mask=sel, k_end=k1 + 1)
        M, C, _, _ = open_loop(m, o['X'][k0][None], o['P'][k0][None], k1 - k0, scn.dt)
        err, nees, cov = horiz_metrics(M[:, 0], C[:, 0], tr['p'][k0:k1 + 1, :2])
        out[f'{name}/err'], out[f'{name}/cov'], out[f'{name}/nees'] = err, cov, nees
        if seed == 0:
            out[f'{name}/M'], out[f'{name}/C'] = M[:, 0], C[:, 0]
    if seed == 0:
        out['truth'] = tr
    return out


def run_synth(nseed=30):
    jobs = [(k, s) for k in SYNTH for s in range(nseed)]
    with Pool(8) as pool:
        res = pool.map(job_synth, jobs)
    np.save(os.path.join(RES, 'synth.npy'), np.array(res, dtype=object), allow_pickle=True)


# ------------------------------------------------------------------ E6 case studies (figures)
CASES = {  # (track, arc-length window [m]) -- Monaco: approx. tunnel between Portier and the chicane
    'monaco_tunnel': ('montecarlo', 1480.0, 1900.0),
    'monza_parabolica': ('monza', None, None),
}


def run_case(seed=0):
    res = {}
    for case, (track, s0, s1) in CASES.items():
        tr = build_truth(track)
        if s0 is None:   # longest sustained corner on the lap, starting 0.5 s before turn-in
            lat = np.abs(tr['a_lat']) > 2.0 * 9.81
            runs, k = [], 0
            while k < len(lat):
                if lat[k]:
                    j = k
                    while j < len(lat) and lat[j]:
                        j += 1
                    runs.append((j - k, k, j)); k = j
                else:
                    k += 1
            _, ka, kb = max(runs)
            k0, k1 = ka + 10, min(ka + 10 + 40, len(lat) - 1)   # onset 1 s after turn-in
        else:
            k0, k1 = np.searchsorted(tr['s'], s0), np.searchsorted(tr['s'], s1)
        scn = Scenario(tr, seed=seed)
        d = dict(track=track, k0=int(k0), k1=int(k1), truth=tr, dur=(k1 - k0) * scn.dt)
        for name in NAMES:
            m = make(name, track)
            sel = lambda kk: False if k0 <= kk < k1 else None
            o = run_filter(m, scn, sat_mask=sel)
            Xs, Ps = rts_smooth(m, o)
            M, C, _, _ = open_loop(m, o['X'][k0][None], o['P'][k0][None], k1 - k0, scn.dt)
            d[name] = dict(M=M[:, 0], C=C[:, 0], filt=pos_of(m, o['X']), smooth=pos_of(m, Xs))
        res[case] = d
        print(case, 'outage %.1f s, %.0f m' % (d['dur'], tr['s'][k1] - tr['s'][k0]),
              {n: round(float(np.linalg.norm(d[n]['M'][-1] - tr['p'][k1, :2])), 1) for n in NAMES})
    np.save(os.path.join(RES, 'case.npy'), np.array([res], dtype=object), allow_pickle=True)


def run_truth_diag():
    rows = {}
    for t in ALL_TRACKS:
        tr = build_truth(t); d = tr['diag']
        rows[t] = dict(name=tr['name'], lap=tr['lap_time'], driver=tr['driver'], n_raw=int(d['n_raw']),
                       dt_med=float(np.median(d['raw_dt'])), dt_max=float(d['raw_dt'].max()),
                       lam=float(d['lam']), res_along=float(np.std(d['res_along'])),
                       res_cross=float(np.std(d['res_cross'])), speed_rms=float(np.sqrt(np.mean(d['speed_err'] ** 2))),
                       speed_bias=float(np.mean(d['speed_err'])), fd_speed_max=float(np.nanmax(d['raw_fd_speed'])),
                       chan_speed_max=float(d['chan_v'].max()), vmax=float(tr['v'].max()),
                       alat_max=float(np.abs(tr['a_lat']).max() / 9.80665),
                       along_min=float(tr['a_long'].min() / 9.80665), along_max=float(tr['a_long'].max() / 9.80665),
                       length=float(tr['s'][-1]), frac=[float(np.mean(tr['maneuver'] == i)) for i in range(3)])
        print(t, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[t].items()})
    json.dump(rows, open(os.path.join(RES, 'truth_diag.json'), 'w'), indent=1)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    t0 = time.time()
    if what in ('all', 'diag'): run_truth_diag()
    if what in ('all', 'outage'): run_outage()
    if what in ('all', 'ablation'): run_outage(doppler=False, seeds=range(2), names=['CV', 'CTRA', 'CTRA-P', 'MAP'], tag='outage_nodoppler')
    if what in ('all', 'partial'): run_partial()
    if what in ('all', 'bridge'): run_bridge()
    if what in ('all', 'synth'): run_synth()
    if what in ('all', 'case'): run_case()
    print('done %s in %.0f s' % (what, time.time() - t0))
