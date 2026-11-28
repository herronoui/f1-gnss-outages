"""Motion models for a tightly coupled (pseudorange-level) EKF.

Every state ends with the receiver clock [b, d] (bias and drift, in metres and m/s). All models are
written in continuous time  x' = f(x) + G w,  w ~ white with PSD diag(qc); the discrete transition is
obtained by RK4 integration and the discrete process noise by a truncated Van Loan series, so the
comparison between models is not confounded by different discretisation shortcuts.
"""
import numpy as np
from gnss import Q_CLK_B, Q_CLK_D

G0 = 9.80665
Q_VU = 0.5            # vertical-velocity random-walk PSD [m^2/s^3] (track grades are small)


class Model:
    name = 'base'
    labels = ()
    ipos = (0, 1, 2)
    angle_idx = ()

    def __init__(self, **q):
        self.q = dict(self.q_default)
        self.q.update(q)
        self.n = len(self.labels)
        self.ib, self.id = self.n - 2, self.n - 1

    # --- to be specialised -------------------------------------------------------------------
    def f(self, X):
        raise NotImplementedError

    def noise(self):
        """Returns (G (n x m), qc (m,))."""
        raise NotImplementedError

    def from_kinematics(self, p, vel, acc, b, d):
        raise NotImplementedError

    def constrain(self, X):
        return X

    # --- shared numerics -----------------------------------------------------------------------
    def step(self, X, dt, nsub=2):
        h = dt / nsub
        for _ in range(nsub):
            k1 = self.f(X)
            k2 = self.f(X + 0.5 * h * k1)
            k3 = self.f(X + 0.5 * h * k2)
            k4 = self.f(X + h * k3)
            X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return X

    def _jac(self, fun, X, eps=1e-5):
        B, n = X.shape
        E = np.eye(n) * eps
        Xp = (X[:, None, :] + E[None]).reshape(-1, n)
        Xm = (X[:, None, :] - E[None]).reshape(-1, n)
        J = (fun(Xp) - fun(Xm)).reshape(B, n, n) / (2 * eps)   # J[b, j, :] = d fun / d x_j
        return np.swapaxes(J, 1, 2)

    def predict(self, X, P, dt):
        """Batch EKF prediction. X: (B,n), P: (B,n,n)."""
        Phi = self._jac(lambda Z: self.step(Z, dt), X)
        A = self._jac(self.f, X)
        G, qc = self.noise()
        Qc = (G * qc) @ G.T
        # Qd = sum_k dt^{k+1}/(k+1)! C_k,  C_0 = Qc, C_k = A C_{k-1} + C_{k-1} A^T  (Van Loan series)
        Ck = np.broadcast_to(Qc, P.shape).copy()
        Qd = Ck * dt
        fact = 1.0
        for k in range(1, 6):
            Ck = A @ Ck + Ck @ np.swapaxes(A, 1, 2)
            fact *= (k + 1)
            Qd = Qd + Ck * dt ** (k + 1) / fact
        Xn = self.constrain(self.step(X, dt))
        Pn = Phi @ P @ np.swapaxes(Phi, 1, 2) + Qd
        return Xn, 0.5 * (Pn + np.swapaxes(Pn, 1, 2)), Phi

    def position(self, X):
        """Batch ENU position (B,3) and Jacobian (B,3,n)."""
        J = np.zeros((len(X), 3, self.n)); J[:, 0, 0] = J[:, 1, 1] = J[:, 2, 2] = 1
        return X[:, :3], J

    def velocity(self, x):
        """ENU receiver velocity (3,) and its Jacobian (3, n) w.r.t. the state."""
        J = np.zeros((3, self.n))
        if 'psi' in self.labels:
            iv, ip, iu = self.labels.index('v'), self.labels.index('psi'), self.labels.index('vu')
            v, psi = x[iv], x[ip]
            vel = np.array([v * np.cos(psi), v * np.sin(psi), x[iu]])
            J[0, iv], J[1, iv] = np.cos(psi), np.sin(psi)
            J[0, ip], J[1, ip] = -v * np.sin(psi), v * np.cos(psi)
            J[2, iu] = 1
        else:
            vel = x[3:6].copy(); J[0, 3] = J[1, 4] = J[2, 5] = 1
        return vel, J

    def clock_noise(self):
        return Q_CLK_B, Q_CLK_D


class CV(Model):
    name, labels = 'CV', ('e', 'n', 'u', 've', 'vn', 'vu', 'b', 'd')
    q_default = dict(q_a=40.0)

    def f(self, X):
        F = np.zeros_like(X)
        F[:, 0:3] = X[:, 3:6]
        F[:, 6] = X[:, 7]
        return F

    def noise(self):
        G = np.zeros((8, 5)); G[3, 0] = G[4, 1] = G[5, 2] = G[6, 3] = G[7, 4] = 1
        return G, np.array([self.q['q_a'], self.q['q_a'], Q_VU, Q_CLK_B, Q_CLK_D])

    def from_kinematics(self, p, vel, acc, b, d):
        return np.r_[p, vel, b, d]


class CA(Model):
    name, labels = 'CA', ('e', 'n', 'u', 've', 'vn', 'vu', 'ae', 'an', 'b', 'd')
    q_default = dict(q_j=400.0)

    def f(self, X):
        F = np.zeros_like(X)
        F[:, 0:3] = X[:, 3:6]
        F[:, 3:5] = X[:, 6:8]
        F[:, 8] = X[:, 9]
        return F

    def noise(self):
        G = np.zeros((10, 5)); G[6, 0] = G[7, 1] = G[5, 2] = G[8, 3] = G[9, 4] = 1
        return G, np.array([self.q['q_j'], self.q['q_j'], Q_VU, Q_CLK_B, Q_CLK_D])

    def from_kinematics(self, p, vel, acc, b, d):
        return np.r_[p, vel, acc[:2], b, d]


class CTRV(Model):
    """Constant turn rate and (scalar) velocity; heading psi measured from East."""
    name, labels = 'CTRV', ('e', 'n', 'u', 'v', 'psi', 'om', 'vu', 'b', 'd')
    angle_idx = (4,)
    q_default = dict(q_a=40.0, q_om=0.05)

    def f(self, X):
        F = np.zeros_like(X)
        v, psi = X[:, 3], X[:, 4]
        F[:, 0], F[:, 1], F[:, 2] = v * np.cos(psi), v * np.sin(psi), X[:, 6]
        F[:, 4] = X[:, 5]
        F[:, 7] = X[:, 8]
        return F

    def noise(self):
        G = np.zeros((9, 5)); G[3, 0] = G[5, 1] = G[6, 2] = G[7, 3] = G[8, 4] = 1
        return G, np.array([self.q['q_a'], self.q['q_om'], Q_VU, Q_CLK_B, Q_CLK_D])

    def from_kinematics(self, p, vel, acc, b, d):
        v = np.hypot(vel[0], vel[1]); psi = np.arctan2(vel[1], vel[0])
        om = (vel[0] * acc[1] - vel[1] * acc[0]) / max(v, 1.0) ** 2
        return np.r_[p, v, psi, om, vel[2], b, d]


class CTRA(Model):
    """Constant turn rate and (tangential) acceleration: captures braking *and* turning."""
    name, labels = 'CTRA', ('e', 'n', 'u', 'v', 'a', 'psi', 'om', 'vu', 'b', 'd')
    angle_idx = (5,)
    q_default = dict(q_j=400.0, q_om=0.05)

    def f(self, X):
        F = np.zeros_like(X)
        v, psi = X[:, 3], X[:, 5]
        F[:, 0], F[:, 1], F[:, 2] = v * np.cos(psi), v * np.sin(psi), X[:, 7]
        F[:, 3] = X[:, 4]
        F[:, 5] = X[:, 6]
        F[:, 8] = X[:, 9]
        return F

    def noise(self):
        G = np.zeros((10, 5)); G[4, 0] = G[6, 1] = G[7, 2] = G[8, 3] = G[9, 4] = 1
        return G, np.array([self.q['q_j'], self.q['q_om'], Q_VU, Q_CLK_B, Q_CLK_D])

    def from_kinematics(self, p, vel, acc, b, d):
        v = np.hypot(vel[0], vel[1]); psi = np.arctan2(vel[1], vel[0])
        vs = max(v, 1.0)
        a = (vel[0] * acc[0] + vel[1] * acc[1]) / vs
        om = (vel[0] * acc[1] - vel[1] * acc[0]) / vs ** 2
        return np.r_[p, v, a, psi, om, vel[2], b, d]


class CTRAPhys(CTRA):
    """CTRA + physical priors (Ryu 2004-style vehicle checks) for long open-loop prediction.

    1. Manoeuvres are transient: tangential acceleration and yaw rate are first-order Gauss-Markov
       (Singer-type) processes,  a' = -a/tau_a + w,  om' = -om/tau_om + w, with tau's fitted from the
       autocorrelation of the *training* laps.
    2. Friction-ellipse / powertrain envelope on the predicted mean:
         0 <= v <= v_max,   a_brake_max <= a <= a_drive_max(v),   (a/a_x)^2 + (v om / a_y)^2 <= 1.
    """
    name = 'CTRA-P'
    q_default = dict(q_j=400.0, q_om=0.05, tau_a=2.0, tau_om=2.0,
                     a_y=5.5 * G0, a_brake=-5.5 * G0, p_drive=750e3 / 800.0, v_max=100.0)

    def f(self, X):
        F = super().f(X)
        F[:, 4] -= X[:, 4] / self.q['tau_a']
        F[:, 6] -= X[:, 6] / self.q['tau_om']
        return F

    def noise(self):
        G, qc = super().noise()
        return G, qc

    def constrain(self, X):
        X = X.copy()
        q = self.q
        v = np.clip(X[:, 3], 0.0, q['v_max'])
        a_drive = np.minimum(1.6 * G0, q['p_drive'] / np.maximum(v, 1.0))   # traction- then power-limited
        a = np.clip(X[:, 4], q['a_brake'], a_drive)
        a_x = np.where(a < 0, -q['a_brake'], a_drive)
        lat = v * X[:, 6]
        r = np.sqrt((a / a_x) ** 2 + (lat / q['a_y']) ** 2)
        s = np.where(r > 1, 1 / np.maximum(r, 1e-9), 1.0)
        X[:, 3], X[:, 4], X[:, 6] = v, a * s, X[:, 6] * s
        return X


class TrackPrior(Model):
    """Lap-prior (map-aided) model in path coordinates, built from a DIFFERENT driver's lap.

    State [s, l, vl, u, v, vu, b, d]: arc length along the reference line, lateral offset from it and
    its rate, height, speed, vertical speed, clock. Position p = m(s) + l n(s), velocity
    v t(s) + vl n(s). Turning is not extrapolated: it is supplied by the reference geometry. Speed
    relaxes to the reference speed profile and lateral motion is a Gauss-Markov wander:
        s' = v,  l' = vl,  vl' = -vl/tau_l + w_l,  v' = a_ref(s) + (v_ref(s) - v)/tau_v + w_v.
    """
    name, labels = 'MAP', ('s', 'l', 'vl', 'u', 'v', 'vu', 'b', 'd')
    q_default = dict(q_v=10.0, q_l=1.0, tau_v=3.0, tau_l=1.0)

    def __init__(self, ref=None, **q):
        super().__init__(**q)
        self.ref = ref
        if ref is not None:
            self._build(ref)

    def _build(self, ref):
        p, vel = ref['p'], ref['vel']
        ds = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
        s = np.concatenate([[0], np.cumsum(ds)])
        self.L = s[-1] + np.hypot(*(p[0, :2] - p[-1, :2]))
        self.S = s
        self.mx, self.my = p[:, 0], p[:, 1]
        sp = np.maximum(ref['v'], 1.0)
        self.tx, self.ty = vel[:, 0] / sp, vel[:, 1] / sp
        self.kap = ref['omega'] / sp
        self.vref, self.aref = ref['v'], ref['a_long']

    def _i(self, arr, s):
        return np.interp(s, self.S, arr, period=self.L)

    def frame(self, s):
        tx, ty = self._i(self.tx, s), self._i(self.ty, s)
        nrm = np.hypot(tx, ty); tx, ty = tx / nrm, ty / nrm
        return self._i(self.mx, s), self._i(self.my, s), tx, ty, self._i(self.kap, s)

    def f(self, X):
        F = np.zeros_like(X)
        s, v = X[:, 0], X[:, 4]
        F[:, 0] = v
        F[:, 1] = X[:, 2]
        F[:, 2] = -X[:, 2] / self.q['tau_l']
        F[:, 3] = X[:, 5]
        F[:, 4] = self._i(self.aref, s) + (self._i(self.vref, s) - v) / self.q['tau_v']
        F[:, 6] = X[:, 7]
        return F

    def noise(self):
        G = np.zeros((8, 5)); G[2, 0] = G[4, 1] = G[5, 2] = G[6, 3] = G[7, 4] = 1
        return G, np.array([self.q['q_l'], self.q['q_v'], Q_VU, Q_CLK_B, Q_CLK_D])

    def position(self, X):
        s, l = X[:, 0], X[:, 1]
        mx, my, tx, ty, k = self.frame(s)
        nx, ny = -ty, tx
        P = np.column_stack([mx + l * nx, my + l * ny, X[:, 3]])
        J = np.zeros((len(X), 3, self.n))
        J[:, 0, 0], J[:, 1, 0] = tx * (1 - k * l), ty * (1 - k * l)   # d m/ds = t, d n/ds = -k t
        J[:, 0, 1], J[:, 1, 1] = nx, ny
        J[:, 2, 3] = 1
        return P, J

    def velocity(self, x):
        mx, my, tx, ty, k = self.frame(np.array([x[0]]))
        tx, ty, k = tx[0], ty[0], k[0]
        nx, ny = -ty, tx
        J = np.zeros((3, self.n))
        v, vl = x[4], x[2]
        vel = np.array([v * tx + vl * nx, v * ty + vl * ny, x[5]])
        J[0, 4], J[1, 4] = tx, ty
        J[0, 2], J[1, 2] = nx, ny
        J[0, 0], J[1, 0] = v * k * nx - vl * k * tx, v * k * ny - vl * k * ty   # dt/ds = k n, dn/ds = -k t
        J[2, 5] = 1
        return vel, J

    def from_kinematics(self, p, vel, acc, b, d):
        d2 = (self.mx - p[0]) ** 2 + (self.my - p[1]) ** 2
        i = int(np.argmin(d2))
        tx, ty = self.tx[i], self.ty[i]
        ex, ey = p[0] - self.mx[i], p[1] - self.my[i]
        s = self.S[i] + ex * tx + ey * ty
        l = -ex * ty + ey * tx
        return np.r_[s, l, -vel[0] * ty + vel[1] * tx, p[2], vel[0] * tx + vel[1] * ty, vel[2], b, d]


MODELS = {'CV': CV, 'CA': CA, 'CTRV': CTRV, 'CTRA': CTRA, 'CTRA-P': CTRAPhys, 'MAP': TrackPrior}
