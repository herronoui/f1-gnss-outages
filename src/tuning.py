"""Process-noise selection on TRAINING laps only (Silverstone, Suzuka).

Primary criterion (truth-free): maximise the innovation log-likelihood (ML-II / energy function,
Saerkkae & Svensson 2023, Ch. 16). Secondary diagnostic (uses truth): 2-s open-loop error.
Singer correlation times for CTRA-P come from the autocorrelation of training-lap a(t) and omega(t).
"""
import itertools, json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from truth import build_truth
from gnss import Scenario
from models import MODELS
from ekf import run_filter, open_loop

TRAIN = ['silverstone', 'suzuka']
GRIDS = {
    'CV': dict(q_a=np.logspace(0, 3.5, 8)),
    'CA': dict(q_j=np.logspace(1, 4.5, 8)),
    'CTRV': dict(q_a=np.logspace(0, 3, 7), q_om=np.logspace(-3, 0, 7)),
    'CTRA': dict(q_j=np.logspace(1, 4.5, 8), q_om=np.logspace(-3, 0, 7)),
}


def corr_time(x, dt):
    x = x - x.mean()
    ac = np.correlate(x, x, 'full')[len(x) - 1:]
    ac /= ac[0]
    return dt * np.argmax(ac < np.exp(-1))


MAP_GRID = dict(q_v=np.logspace(0, 3, 7), q_l=np.logspace(-1, 2, 7))


def tune_map(res):
    refs = {k: build_truth(k + '_ref') for k in TRAIN}
    truths = {k: build_truth(k) for k in TRAIN}
    rows = []
    scns = [(Scenario(truths[k], seed=s), refs[k]) for k in TRAIN for s in (100, 101)]
    for qv, ql in itertools.product(MAP_GRID['q_v'], MAP_GRID['q_l']):
        q = dict(q_v=float(qv), q_l=float(ql)); nll = 0.0; e2 = []
        for scn, ref in scns:
            m = MODELS['MAP'](ref=ref, **q); o = run_filter(m, scn); nll += o['nll'][50:].sum()
            ks = np.arange(50, len(scn.t) - 21, 4)
            M, _, _, _ = open_loop(m, o['X'][ks], o['P'][ks], 20, scn.dt)
            e2.append(np.linalg.norm(M[-1] - scn.truth['p'][ks + 20, :2], axis=1))
        rows.append(dict(q=q, nll=nll, e2_med=float(np.median(np.concatenate(e2)))))
    best = min(rows, key=lambda r: r['nll']); best_e = min(rows, key=lambda r: r['e2_med'])
    res['grid']['MAP'] = dict(rows=rows, ml=best['q'], oracle2s=best_e['q'])
    print(f"MAP     ML q={best['q']} (2s med {best['e2_med']:.1f} m) | 2s-oracle q={best_e['q']} ({best_e['e2_med']:.1f} m)")


def main(out='results/tuning.json'):
    truths = {k: build_truth(k) for k in TRAIN}
    tau_a = float(np.mean([corr_time(t['a_long'], 0.1) for t in truths.values()]))
    tau_om = float(np.mean([corr_time(t['omega'], 0.1) for t in truths.values()]))
    scns = [Scenario(truths[k], seed=s) for k in TRAIN for s in (100, 101)]
    res = {'tau_a': tau_a, 'tau_om': tau_om, 'grid': {}}
    for name, grid in list(GRIDS.items()) + [('CTRA-P', GRIDS['CTRA'])]:
        keys = list(grid)
        rows = []
        for vals in itertools.product(*[grid[k] for k in keys]):
            q = dict(zip(keys, map(float, vals)))
            if name == 'CTRA-P':
                q.update(tau_a=tau_a, tau_om=tau_om)
            nll, e2 = 0.0, []
            for scn in scns:
                m = MODELS[name](**q)
                o = run_filter(m, scn)
                nll += o['nll'][50:].sum()
                ks = np.arange(50, len(scn.t) - 21, 4)
                M, _, _, _ = open_loop(m, o['X'][ks], o['P'][ks], 20, scn.dt)
                e2.append(np.linalg.norm(M[-1] - scn.truth['p'][ks + 20, :2], axis=1))
            rows.append(dict(q=q, nll=nll, e2_med=float(np.median(np.concatenate(e2)))))
        best = min(rows, key=lambda r: r['nll'])
        best_e = min(rows, key=lambda r: r['e2_med'])
        res['grid'][name] = dict(rows=rows, ml=best['q'], oracle2s=best_e['q'])
        print(f"{name:7s} ML q={best['q']} (2s med {best['e2_med']:.1f} m) | 2s-oracle q={best_e['q']} ({best_e['e2_med']:.1f} m)", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    print('tau_a=%.2f s tau_om=%.2f s' % (tau_a, tau_om))


if __name__ == '__main__':
    if 'map' in sys.argv:
        res = json.load(open('results/tuning.json')); tune_map(res); json.dump(res, open('results/tuning.json', 'w'), indent=1)
    else:
        main()
