"""Tightly coupled EKF on raw pseudoranges, open-loop (outage) prediction and extended RTS smoother."""
import numpy as np
from gnss import wls_fix

CHI2_2D_95 = 5.991464547107979


def initialise(model, scn, k0=0, lag=5):
    """Initialise from two single-epoch WLS fixes (k0 and k0+lag): position, finite-difference velocity."""
    s0 = scn.epoch(k0); s1 = scn.epoch(k0 + lag)
    x0, P0 = wls_fix(*s0)
    x1, _ = wls_fix(*s1, x0=x0)
    T = lag * scn.dt
    vel = (x1[:3] - x0[:3]) / T
    x = model.from_kinematics(x0[:3], vel, np.zeros(3), x0[3], (x1[3] - x0[3]) / T)
    sd = {'s': 10, 'l': 5, 'vl': 3, 'e': 10, 'n': 10, 'u': 15, 've': 15, 'vn': 15, 'vu': 3, 'ae': 20, 'an': 20, 'v': 15, 'a': 20,
          'psi': 0.5, 'om': 0.6, 'b': 15, 'd': 20}
    P = np.diag([sd[l] ** 2 for l in model.labels])
    return x, P


def update(model, x, P, sat, rho, var, dop=None):
    """EKF update with pseudoranges and (optionally) pseudorange rates dop = (sat_vel, rr, rr_var)."""
    if len(rho) == 0:
        return x, P, 0.0, 0
    p, Jp = model.position(x[None])
    p, Jp = p[0], Jp[0]
    rel = sat - p
    r = np.linalg.norm(rel, axis=1)
    u = rel / r[:, None]
    H = -u @ Jp
    H[:, model.ib] += 1.0
    y = rho - (r + x[model.ib])
    if dop is not None:
        sv, rr, rvar = dop
        vel, Jv = model.velocity(x)
        Hd = -u @ Jv                      # LOS-geometry sensitivity to position neglected (|v|/r ~ 1e-6)
        Hd[:, model.id] += 1.0
        H = np.vstack([H, Hd])
        y = np.r_[y, rr - (np.einsum('ij,ij->i', sv - vel, u) + x[model.id])]
        var = np.r_[var, rvar]
    S = H @ P @ H.T + np.diag(var)
    K = np.linalg.solve(S, H @ P).T
    xn = x + K @ y
    IKH = np.eye(model.n) - K @ H
    Pn = IKH @ P @ IKH.T + K @ np.diag(var) @ K.T            # Joseph form
    sign, logdet = np.linalg.slogdet(S)
    nll = 0.5 * (y @ np.linalg.solve(S, y) + logdet + len(y) * np.log(2 * np.pi))
    return xn, Pn, nll, len(y)


def run_filter(model, scn, sat_mask=None, k_start=0, x0=None, P0=None, k_end=None):
    """Run the EKF over epochs [k_start, k_end). sat_mask(k) -> None (all visible) or selector fn.

    Returns dict with filtered X, P, predicted Xp, Pp, transition Phi, NLL and #measurements per epoch.
    """
    N = len(scn.t) if k_end is None else k_end
    if x0 is None:
        x0, P0 = initialise(model, scn, k_start)
    n = model.n
    K = N - k_start
    X = np.zeros((K, n)); P = np.zeros((K, n, n)); Xp = np.zeros((K, n)); Pp = np.zeros((K, n, n))
    Phi = np.zeros((K, n, n)); nll = np.zeros(K); nm = np.zeros(K, int)
    x, Pk = x0.copy(), P0.copy()
    for i, k in enumerate(range(k_start, N)):
        if i > 0:
            xb, Pb, F = model.predict(x[None], Pk[None], scn.dt)
            x, Pk = xb[0], Pb[0]
            Phi[i] = F[0]
        Xp[i], Pp[i] = x, Pk
        sel = None if sat_mask is None else sat_mask(k)
        if sel is not False:
            sat, rho, var = scn.epoch(k, sel)
            dop = scn.epoch_doppler(k, sel)[1:] if scn.doppler else None
            x, Pk, nll[i], nm[i] = update(model, x, Pk, sat, rho, var, dop)
        X[i], P[i] = x, Pk
    return dict(X=X, P=P, Xp=Xp, Pp=Pp, Phi=Phi, nll=nll, nm=nm, k0=k_start)


def open_loop(model, X0, P0, steps, dt):
    """Pure prediction (complete outage) from a batch of filtered states. Returns horizontal mean/cov."""
    X, P = X0.copy(), P0.copy()
    M = np.zeros((steps + 1, len(X), 2)); C = np.zeros((steps + 1, len(X), 2, 2))

    def hp(X, P):
        p, J = model.position(X)
        J = J[:, :2]
        return p[:, :2], J @ P @ np.swapaxes(J, 1, 2)
    M[0], C[0] = hp(X, P)
    for h in range(1, steps + 1):
        X, P, _ = model.predict(X, P, dt)
        M[h], C[h] = hp(X, P)
    return M, C, X, P


def rts_smooth(model, out):
    """Extended Rauch-Tung-Striebel smoother over a run_filter result (Saerkkae & Svensson, Alg. 9.3)."""
    X, P, Xp, Pp, Phi = out['X'], out['P'], out['Xp'], out['Pp'], out['Phi']
    K = len(X)
    Xs, Ps = X.copy(), P.copy()
    for k in range(K - 2, -1, -1):
        Ck = np.linalg.solve(Pp[k + 1].T, (P[k] @ Phi[k + 1].T).T).T
        dx = Xs[k + 1] - Xp[k + 1]
        Xs[k] = X[k] + Ck @ dx
        Ps[k] = P[k] + Ck @ (Ps[k + 1] - Pp[k + 1]) @ Ck.T
    return Xs, Ps


def horiz_metrics(M, C, truth_xy):
    """Horizontal error norm, 2-D NEES and 95% containment for arrays (..., 2), (..., 2, 2)."""
    e = M - truth_xy
    err = np.linalg.norm(e, axis=-1)
    nees = np.einsum('...i,...ij,...j->...', e, np.linalg.inv(C), e)
    return err, nees, nees <= CHI2_2D_95
