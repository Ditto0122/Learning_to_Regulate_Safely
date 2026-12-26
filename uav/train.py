"""UAV critic features and the regularized integral value fit."""

from stream import *
from scipy.optimize import minimize


@njit(cache=True)
def critic_features(s, mem, target, atoms, cs):
    f, jac = features(s[21:24], s[24], target, atoms)
    X = np.empty(87)
    X[:24] = f
    X[24:45] = s[:21]
    X[24:27] -= target
    X[45:86] = mem
    X[86] = np.dot(X[24:27], X[24:27])
    j = np.zeros((87, 4))
    j[:24] = jac
    for i in range(3):
        j[24:, i] = cs * 0.04 * (s[21 + i] - target[i]) * X[24:]
    X[24:] *= cs * (1.0 + 0.02 * f[0])
    return X, j


def fit(data, ridge, lyap):
    X, y, Z, JA, F, lo, hi, As, bs = data
    reg = np.ones(87)
    reg[[2, 5]] = 30
    reg[4] = 2
    Hess = X.T @ X / len(y) + ridge * np.diag(reg)
    rhs = X.T @ y / len(y)
    L = np.linalg.cholesky(Hess)
    P = np.linalg.inv(L.T)
    w0 = P @ (P.T @ rhs)
    z0 = Z @ w0
    D = Z @ P

    def objective(u):
        z = D @ u + z0
        hinge = np.maximum(lo - z, 0) + np.maximum(z - hi, 0)
        sign = (z > hi) * 1.0 - (z < lo) * 1.0
        return u @ u + lyap * hinge.mean(), 2 * u + lyap / len(lo) * D.T @ sign

    ans = minimize(
        objective,
        np.zeros(len(w0)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1.0e-11},
    )
    w = w0 + P @ ans.x
    z = Z @ w
    return w, dict(
        mean_hinge=(np.maximum(lo - z, 0) + np.maximum(z - hi, 0)).mean(),
        residual_rms=np.mean((X @ w - y) ** 2) ** 0.5,
        steps=ans.nit,
    )
