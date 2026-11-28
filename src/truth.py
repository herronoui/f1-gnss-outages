"""Reference ("truth") trajectory construction from raw F1 live-timing position samples.

The F1 position stream (as wrapped by FastF1 ``Lap.get_pos_data()`` and re-published by OpenF1) is
NOT a surveyed measurement of the car: samples arrive at ~4 Hz with irregular spacing, the coordinates
are quantised to 0.1 m, and timestamps carry tens of ms of jitter. FastF1's merged ``get_telemetry()``
additionally inserts *quadratically interpolated* X/Y/Z samples at car-data timestamps.  We therefore
(i) use only the raw position samples, (ii) fit a cubic smoothing spline per axis in time, (iii) pick the
smoothing weight by cross-validation against the car's *independent* Speed channel, and (iv) verify the
resulting kinematics against physical F1 limits. Within the simulation the smoothed curve is then the
exactly known truth; GNSS measurements are synthesised from it.
"""
import os
import numpy as np
from scipy.interpolate import make_smoothing_spline

G0 = 9.80665
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
TRACKS = {  # key: (display name, lat [deg], lon [deg], ellipsoidal height [m])
    'monza': ('Monza', 45.6156, 9.2811, 162.0),
    'montecarlo': ('Monaco', 43.7347, 7.4206, 60.0),
    'silverstone': ('Silverstone', 52.0786, -1.0169, 200.0),
    'suzuka': ('Suzuka', 34.8431, 136.5410, 80.0),
    'spa': ('Spa-Francorchamps', 50.4372, 5.9714, 450.0),
    'singapore': ('Singapore', 1.2914, 103.8640, 20.0),
}
LAMBDA_GRID = np.logspace(-2, 0.5, 11)
LAMBDA_Z = 10.0


def load_raw(track, datadir=DATA):
    d = np.load(f'{datadir}/raw_{track}.npz')
    return {k: d[k] for k in d.files}


def _kinematics(sx, sy, t):
    vx, vy = sx(t, 1), sy(t, 1)
    ax, ay = sx(t, 2), sy(t, 2)
    v = np.hypot(vx, vy)
    vs = np.maximum(v, 1.0)
    a_long = (vx * ax + vy * ay) / vs
    a_lat = (vx * ay - vy * ax) / vs
    return vx, vy, ax, ay, v, a_long, a_lat


def build_truth(track, dt=0.1, lam=None, datadir=DATA):
    r = load_raw(track, datadir)
    t, x, y, z = r['t'], r['x'] / 10.0, r['y'] / 10.0, r['z'] / 10.0  # 1/10 m -> m
    tc, vc = r['tc'], r['speed']
    T = float(r['laptime'])
    inlap = (tc > 0.5) & (tc < T - 0.5)
    # --- smoothing weight by cross-validation against the independent speed channel ---
    cv = []
    for L in LAMBDA_GRID:
        sx, sy = make_smoothing_spline(t, x, lam=L), make_smoothing_spline(t, y, lam=L)
        v = np.hypot(sx(tc[inlap], 1), sy(tc[inlap], 1))
        cv.append(np.sqrt(np.mean((v - vc[inlap]) ** 2)))
    cv = np.array(cv)
    lam_sel = LAMBDA_GRID[np.argmin(cv)] if lam is None else lam
    sx, sy = make_smoothing_spline(t, x, lam=lam_sel), make_smoothing_spline(t, y, lam=lam_sel)
    sz = make_smoothing_spline(t, z, lam=LAMBDA_Z)
    # --- diagnostics on raw samples ---
    vx, vy, *_ = _kinematics(sx, sy, t)
    ex, ey = x - sx(t), y - sy(t)
    vn = np.maximum(np.hypot(vx, vy), 1.0)
    res_along = (ex * vx + ey * vy) / vn
    res_cross = (-ex * vy + ey * vx) / vn
    raw_fd_speed = np.hypot(np.diff(x), np.diff(y)) / np.diff(t)
    # --- truth sampled on the GNSS epoch grid over the timed lap [0, T] ---
    tg = np.arange(0.0, T + 1e-9, dt)
    vx, vy, ax, ay, v, a_long, a_lat = _kinematics(sx, sy, tg)
    psi = np.unwrap(np.arctan2(vy, vx))
    omega = a_lat / np.maximum(v, 1.0)
    p = np.column_stack([sx(tg), sy(tg), sz(tg)])
    vu = sz(tg, 1)
    vel = np.column_stack([vx, vy, vu])
    ds = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    s = np.concatenate([[0], np.cumsum(ds)])
    v_chan = np.interp(tc[inlap], tc[inlap], vc[inlap])
    v_spl = np.hypot(sx(tc[inlap], 1), sy(tc[inlap], 1))
    diag = dict(lam=lam_sel, lam_grid=LAMBDA_GRID, lam_cv=cv, res_along=res_along, res_cross=res_cross,
                raw_dt=np.diff(t), raw_fd_speed=raw_fd_speed, speed_err=v_spl - v_chan,
                n_raw=len(t), raw_t=t, raw_xy=np.column_stack([x, y]), chan_t=tc, chan_v=vc,
                brake=r['brake'], throttle=r['throttle'], z_res=z - sz(t))
    name, lat, lon, h = TRACKS[track.replace('_ref', '')]
    return dict(track=track, name=name, lat=lat, lon=lon, h0=h, t=tg, p=p, vel=vel, v=v, vu=vu, psi=psi, omega=omega,
                a_long=a_long, a_lat=a_lat, s=s, lap_time=T, driver=int(r['driver']), diag=diag,
                maneuver=classify(a_long, a_lat))


def classify(a_long, a_lat, thr_brake=-1.0 * G0, thr_lat=1.5 * G0):
    """Per-epoch maneuver label: 0 straight, 1 braking, 2 cornering (lateral dominates if both)."""
    lab = np.zeros(len(a_long), int)
    lab[a_long < thr_brake] = 1
    lab[np.abs(a_lat) > thr_lat] = 2
    return lab


MANEUVER_NAMES = ['straight', 'braking', 'cornering']


# ----------------------------------------------------------------------------------------------
# Synthetic stress manoeuvres (feedback: test motion that does NOT follow the turn model exactly)
# ----------------------------------------------------------------------------------------------
def synth_scenario(kind, dt=0.1, fs=200):
    """Integrate planar kinematics x' = v cos psi, y' = v sin psi, psi' = omega(t), v' = a(t).

    Returns truth on a dt grid plus the outage window [t_out0, t_out1]. Every scenario starts with a
    12 s steady straight so that filters have converged before the outage begins.
    """
    T_pre = 12.0
    if kind == 'constant_turn':          # in-model control case: constant radius, constant speed
        T_m = 8.0
        def prof(tt):
            v = np.full_like(tt, 70.0); a = np.zeros_like(tt)
            om = np.where(tt < T_pre, 0.0, np.where(tt < T_pre + 0.5, (tt - T_pre) / 0.5, 1.0) * 3.5 * G0 / 70.0)
            return v, a, om
        out = (T_pre + 1.0, T_pre + 6.0)
    elif kind == 'chicane':              # off-model: yaw rate reverses sign during the outage (Monza T1-2)
        T_m = 8.0
        def prof(tt):
            tm = np.clip(tt - T_pre, 0, None)
            v0, vmin = 85.0, 30.0
            v = np.where(tm < 2.0, v0 - (v0 - vmin) * (tm / 2.0), np.minimum(vmin + 6.0 * (tm - 2.0), v0))
            v = np.where(tt < T_pre, v0, v)
            a = np.gradient(v, tt)
            lat = 3.0 * G0 * np.sin(np.pi * np.clip(tm - 1.0, 0, 3.0) / 1.5) * ((tm > 1.0) & (tm < 4.0))
            return v, a, lat / np.maximum(v, 1.0)
        out = (T_pre + 1.6, T_pre + 5.6)   # starts inside the first turn: yaw rate is about to reverse
    elif kind == 'trail_brake_hairpin':  # off-model: clothoid entry (omega ramps) under combined braking
        T_m = 9.0
        def prof(tt):
            tm = np.clip(tt - T_pre, 0, None)
            v0, vmin, tb = 88.0, 18.0, 3.2
            # brake hard (aero-assisted, decaying with speed) into apex, then accelerate out
            v_in = vmin + (v0 - vmin) * np.clip(1 - tm / tb, 0, 1) ** 1.6
            v_out = vmin + 7.5 * (tm - tb) * (1 - np.exp(-(tm - tb) / 1.5))
            v = np.where(tt < T_pre, v0, np.where(tm < tb, v_in, v_out))
            a = np.gradient(v, tt)
            kappa_apex = 1.0 / 15.0  # 15 m radius hairpin
            ramp_in = np.clip((tm - 1.2) / (tb - 1.2), 0, 1) ** 2        # clothoid-like curvature build-up
            ramp_out = np.clip(1 - (tm - tb) / 2.5, 0, 1)
            kappa = np.where(tm < tb, ramp_in, ramp_out) * kappa_apex * (tt >= T_pre)
            return v, a, v * kappa
        out = (T_pre + 2.0, T_pre + 6.0)   # starts mid-entry: braking while curvature keeps ramping
    else:
        raise ValueError(kind)
    T = T_pre + T_m
    tt = np.arange(0, T + 1e-9, 1.0 / fs)
    v, a, om = prof(tt)
    psi = np.concatenate([[0], np.cumsum(0.5 * (om[1:] + om[:-1]) / fs)])
    vx, vy = v * np.cos(psi), v * np.sin(psi)
    x = np.concatenate([[0], np.cumsum(0.5 * (vx[1:] + vx[:-1]) / fs)])
    y = np.concatenate([[0], np.cumsum(0.5 * (vy[1:] + vy[:-1]) / fs)])
    tg = np.arange(0, T + 1e-9, dt)
    I = lambda q: np.interp(tg, tt, q)
    p = np.column_stack([I(x), I(y), np.zeros_like(tg)])
    vel = np.column_stack([I(vx), I(vy), np.zeros_like(tg)])
    a_lat = I(v * om)
    return dict(track=kind, name=kind, lat=37.4275, lon=-122.1697, h0=30.0, t=tg, p=p, vel=vel, v=I(v), vu=np.zeros_like(tg),
                psi=I(psi), omega=I(om), a_long=I(a), a_lat=a_lat, s=None, lap_time=T, outage=out,
                maneuver=classify(I(a), a_lat))
