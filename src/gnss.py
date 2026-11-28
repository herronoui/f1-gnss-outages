"""GNSS pseudorange simulator: nominal 24-slot GPS constellation, receiver clock, correlated + white errors."""
import numpy as np

C = 299_792_458.0
WE = 7.2921151467e-5          # Earth rotation rate [rad/s]
MU = 3.986004418e14           # [m^3/s^2]
A_GPS = 26_559_700.0          # semi-major axis [m]
WGS_A, WGS_F = 6378137.0, 1 / 298.257223563
WGS_E2 = WGS_F * (2 - WGS_F)
ELEV_MASK = np.deg2rad(10.0)

# Receiver clock: TCXO Allan-variance coefficients (Brown & Hwang) -> two-state clock PSDs in metres
H0, HM2 = 2e-19, 2e-20
Q_CLK_B = H0 / 2 * C ** 2                    # bias random-walk PSD   [m^2/s]
Q_CLK_D = 2 * np.pi ** 2 * HM2 * C ** 2      # drift random-walk PSD  [m^2/s^3]

# Pseudorange error budget (1-sigma): white (thermal + fast multipath) and first-order Gauss-Markov
# (residual iono/tropo/ephemeris/slow multipath), both elevation-scaled.
SIG_W0, SIG_W1 = 0.4, 0.8      # sigma_w(el) = sqrt(SIG_W0^2 + (SIG_W1/sin el)^2)
SIG_GM, TAU_GM = 1.2, 60.0     # sigma_gm(el) = SIG_GM/sin(el)^0.5 , correlation time [s]
SIG_DOP = 0.10                 # pseudorange-rate (Doppler) white noise at zenith [m/s], scaled 1/sqrt(sin el)


def geodetic_to_ecef(lat, lon, h):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    N = WGS_A / np.sqrt(1 - WGS_E2 * np.sin(lat) ** 2)
    return np.array([(N + h) * np.cos(lat) * np.cos(lon), (N + h) * np.cos(lat) * np.sin(lon),
                     (N * (1 - WGS_E2) + h) * np.sin(lat)])


def enu_rotation(lat, lon):
    """Rows are E, N, U unit vectors expressed in ECEF."""
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.array([[-so, co, 0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])


def constellation_ecef(t, epoch_s=0.0):
    """Nominal GPS: 6 planes (RAAN 60 deg apart), 4 sats/plane, i = 55 deg, circular, Walker-style phasing.

    t: (N,) seconds since scenario start. Returns (N, 24, 3) ECEF positions.
    """
    n = np.sqrt(MU / A_GPS ** 3)
    inc = np.deg2rad(55.0)
    raan = np.deg2rad(np.repeat(np.arange(6) * 60.0, 4))
    phase = np.deg2rad(np.tile(np.arange(4) * 90.0, 6) + np.repeat(np.arange(6) * 15.0, 4))
    tt = (t + epoch_s)[:, None]
    u = phase[None] + n * tt
    xo, yo = A_GPS * np.cos(u), A_GPS * np.sin(u)
    lon_node = raan[None] - WE * tt                       # ECEF longitude of ascending node
    x = xo * np.cos(lon_node) - yo * np.cos(inc) * np.sin(lon_node)
    y = xo * np.sin(lon_node) + yo * np.cos(inc) * np.cos(lon_node)
    z = yo * np.sin(inc)
    return np.stack([x, y, z], -1)


def sigma_white(el):
    return np.sqrt(SIG_W0 ** 2 + (SIG_W1 / np.sin(el)) ** 2)


def sigma_gm(el):
    return SIG_GM / np.sqrt(np.sin(el))


class Scenario:
    """Holds truth + synthetic pseudoranges for one trajectory."""

    def __init__(self, truth, seed=0, epoch_s=None, doppler=True):
        rng = np.random.default_rng(seed)
        self.truth = truth
        t, p = truth['t'], truth['p']
        self.t, self.dt = t, t[1] - t[0]
        self.r0 = geodetic_to_ecef(truth['lat'], truth['lon'], truth['h0'])
        self.Renu = enu_rotation(truth['lat'], truth['lon'])
        if epoch_s is None:
            epoch_s = rng.uniform(0, 43082.0)          # random place in the 11h58m ground-track period
        self.sat_ecef = constellation_ecef(t, epoch_s)              # (N,24,3)
        sat_enu = (self.sat_ecef - self.r0) @ self.Renu.T          # (N,24,3)
        self.sat_enu = sat_enu
        h = 0.05
        self.sat_vel = ((constellation_ecef(t + h, epoch_s) - constellation_ecef(t - h, epoch_s)) / (2 * h)) @ self.Renu.T
        self.doppler = doppler
        rel = sat_enu - p[:, None, :]
        rng_true = np.linalg.norm(rel, axis=-1)
        self.el = np.arcsin(rel[..., 2] / rng_true)
        self.vis = self.el > ELEV_MASK
        N, S = self.el.shape
        # receiver clock (two-state random walk), metres
        b = np.empty(N); d = np.empty(N)
        b[0], d[0] = rng.uniform(-3e5, 3e5), rng.normal(0, 100.0)
        for k in range(1, N):
            b[k] = b[k - 1] + d[k - 1] * self.dt + rng.normal(0, np.sqrt(Q_CLK_B * self.dt))
            d[k] = d[k - 1] + rng.normal(0, np.sqrt(Q_CLK_D * self.dt))
        self.clk_b, self.clk_d = b, d
        # correlated (Gauss-Markov) + white errors
        phi = np.exp(-self.dt / TAU_GM)
        gm = np.empty((N, S))
        gm[0] = rng.normal(size=S)
        for k in range(1, N):
            gm[k] = phi * gm[k - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=S)
        el_c = np.clip(self.el, np.deg2rad(5), None)
        self.err = gm * sigma_gm(el_c) + rng.normal(size=(N, S)) * sigma_white(el_c)
        self.rho = rng_true + b[:, None] + self.err
        self.R_var = sigma_white(el_c) ** 2 + sigma_gm(el_c) ** 2   # what the filter assumes (white)
        u = rel / rng_true[..., None]
        sd = SIG_DOP / np.sqrt(np.sin(el_c))
        self.rr = np.einsum('nsk,nsk->ns', self.sat_vel - truth['vel'][:, None, :], u) + d[:, None] \
            + rng.normal(size=(N, S)) * sd
        self.rr_var = sd ** 2

    def epoch(self, k, sats=None):
        """Pseudoranges at epoch k: (sat_enu (m,3), rho (m,), var (m,)) restricted to visible `sats`."""
        idx = self._idx(k, sats)
        return self.sat_enu[k, idx], self.rho[k, idx], self.R_var[k, idx]

    def _idx(self, k, sats):
        idx = np.flatnonzero(self.vis[k])
        if sats is not None:
            idx = sats(k, idx, self.el[k, idx])
        return idx

    def epoch_doppler(self, k, sats=None):
        idx = self._idx(k, sats)
        return self.sat_enu[k, idx], self.sat_vel[k, idx], self.rr[k, idx], self.rr_var[k, idx]


def wls_fix(sat_enu, rho, var, x0=None, iters=10):
    """Single-epoch weighted least squares for [e, n, u, b] (Gauss-Newton)."""
    x = np.zeros(4) if x0 is None else x0.copy()
    W = 1 / var
    for _ in range(iters):
        rel = sat_enu - x[:3]
        r = np.linalg.norm(rel, axis=1)
        H = np.column_stack([-rel / r[:, None], np.ones(len(r))])
        dz = rho - (r + x[3])
        dx = np.linalg.solve(H.T @ (W[:, None] * H), H.T @ (W * dz))
        x += dx
        if np.linalg.norm(dx) < 1e-4:
            break
    P = np.linalg.inv(H.T @ (W[:, None] * H))
    return x, P


def keep_highest(K):
    """Partial-visibility mask: keep only the K highest-elevation satellites (grandstand / canyon)."""
    def f(k, idx, el):
        return idx[np.argsort(-el)[:K]] if K > 0 else idx[:0]
    return f
