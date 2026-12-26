"""Regularized integral critic for the two-link arm."""

from sim import *
import sim
from model import features
from scipy.optimize import minimize


def critic(X, D, Y, ridge=0.25, lam=0.1, c1=0.2, c2=2.4):
    F = np.stack([features(v, sim.ORIENTATION) for v in X])
    a = c1 * ((X[:, 0] + 2.2) ** 2 + X[:, 1] ** 2)
    b = c2 * ((X[:, 12] + 2.2) ** 2 + X[:, 13] ** 2 + 2 * X[:, 14])
    assert (a <= b + 1e-8).all()
    G = D.T @ D + ridge * np.eye(D.shape[1])
    g = D.T @ Y
    Q = np.linalg.inv(G)
    w = Q @ g
    # Average squared weighted window/jump residual plus normalized
    # ridge and mean two-sided hinge. Dual box variables implement exact hinge.
    if lam:
        A = lam * len(D) / len(X)
        B = np.vstack((-F, F))
        v = np.r_[-a, b]

        def obj(t):
            h = g - 0.5 * B.T @ t
            w = Q @ h
            return h @ w + v @ t, v - B @ w

        opt = minimize(
            obj,
            np.zeros(len(v)),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, A)] * len(v),
            options=dict(maxiter=2000, ftol=1.0e-14, gtol=1.0e-9),
        )
        w = Q @ (g - 0.5 * B.T @ opt.x)
    val = F @ w
    lyap = (np.maximum(0.0, a - val) + np.maximum(0.0, val - b)).mean()
    return w, dict(
        hinge=lyap,
        rms=np.mean((D @ w - Y) ** 2) ** 0.5,
        low=int((val < a - 1e-6).sum()),
        high=int((val > b + 1e-6).sum()),
    )
