"""Vehicle windows and optional known-drift differential comparison."""

from train import (
    BASE,
    MAIN,
    CAP,
    TASK,
    OFF,
    TRAIN_TRUTH,
    VSTART,
    GOALPOL,
    THETAS,
    FREEZE,
    ATOMS,
    stream,
    critic_features,
    actor_features,
    fit,
    reference_constraints,
    regulator,
    pack,
    advance,
    np,
    write,
    ThreadPoolExecutor,
)
from core import regressor
from time import perf_counter

OUT = BASE / "rounds"
TRAIN = [(TRAIN_TRUTH, TASK.start + d) for d in OFF]
SHIFT = 0.8 * (MAIN.theta_high - MAIN.estimate0)
VAL = [(TRAIN_TRUTH, pos) for pos in VSTART] + [
    (MAIN.estimate0 + d, TASK.start) for d in (0.0, SHIFT, -SHIFT)
]
HALF = 0.5 * (MAIN.theta_high - MAIN.theta_low)
CENTER = MAIN.estimate0
GAINS, LAM, TA, LIMITS = MAIN.gains, MAIN.lam, MAIN.time_a, MAIN.limits
ZERO_G, ZERO_P = np.zeros((9, 9)), np.zeros(9)


def phi(s, mem):
    return critic_features(s, mem, TASK.target, ATOMS, 1.0)


def rhs(s, rho, active):
    """Privileged flow, including partial integrals. No jumps in the RHS."""
    v, a = s[3:6], s[6:9]
    u, hdot, Z, diss, nu = regulator(s, GAINS, LAM, TA, MAIN.eps)
    applied = np.clip(u, -LIMITS, LIMITS)
    Phi = regressor(v, MAIN.eps)[0]
    ds = np.empty(25)
    ds[:3] = v
    ds[3:6] = a + Phi @ TRAIN_TRUTH
    ds[6:9] = (applied - a) / TA
    ds[9:12] = v - MAIN.mu * s[9:12]
    ds[12:21] = hdot
    ds[21:24] = rho
    ds[24] = -diss + nu @ rho + Z[9:] @ ((applied - u) / TA)
    dm = np.zeros(41)
    if active:
        # Between resets the discrete Gram matrix, product and phase are constant.
        pack(dm, ZERO_G, ZERO_P, Phi * HALF, Phi @ (TRAIN_TRUTH - CENTER), 1.0, 0.0)
    return ds, dm


def feature_rate(z, f, jac):
    s, rho = z[11:36], z[36:39]
    active = z[0] < FREEZE
    ds, dm = rhs(s, rho, active)
    # jac holds partials for (g,S). The final 63 rows also depend on z,m.
    df = jac @ ds[21:25]
    scale = 1.0 + 0.02 * f[0]
    df[24:45] += scale * ds[:21]
    df[45:86] += scale * dm
    df[86] += (scale * 2.0 * (s[:3] - TASK.target)) @ ds[:3]
    return df


def check_rate(z, df):
    """Independent centered derivative via forward/backward local RK4 flows."""
    s, m, rho = z[11:36], z[54:95], z[36:39]
    active = z[0] < FREEZE

    def local(dt):
        A, a = np.zeros((3, 9)), np.zeros(3)
        q = advance(
            s, rho, TRAIN_TRUTH, GAINS, LAM, TA, MAIN.eps, LIMITS, dt, 1, CENTER, HALF, A, a, active
        )
        delta = np.zeros(41)
        if active:
            pack(delta, ZERO_G, ZERO_P, A, q[3:6] - s[3:6] - a, dt, 0.0)
        return phi(q, m + delta)[0]

    step = 1.0e-5
    fd = (local(step) - local(-step)) / (2.0 * step)
    return np.max(np.abs(fd - df) / (1.0 + np.abs(df)))


def dataset(batch, method):
    """Use the same 2,255 regular samples and 200 reset pairs in both fits."""
    assert method in ("integral", "model") and len(batch) == len(TRAIN)
    X, Y, Z, JA, F, lo, hi, As, bs = ([] for _ in range(9))
    max_error = 0.0
    for _, h, prejump in batch:
        x, rates = [], []
        for i, z in enumerate(h[::20]):
            s, mem = z[11:36], z[54:95]
            f, j = phi(s, mem)
            x.append(f)
            JA.append(j[:, :3] + j[:, 3, None] * z[95:98])
            F.append(actor_features(s, mem, TASK.target, ATOMS, 0.01))
            A, b, _ = reference_constraints(
                s,
                GAINS,
                LAM,
                TA,
                MAIN.eps,
                TASK.low,
                TASK.high,
                TASK.obstacle,
                CAP,
                MAIN.kappa,
                MAIN.decay,
                MAIN.rate,
                True,
                MAIN.reserve_guard,
            )
            As.append(A)
            bs.append(b)
            lo.append(4.0 * np.sum((s[:3] - TASK.target) ** 2))
            hi.append(15.0 * (np.sum((s[21:24] - TASK.target) ** 2) + 2 * s[24]))
            if method == "model" and i < 450:
                df = feature_rate(z, f, j)
                error = check_rate(z, df)
                assert np.isfinite(error)
                max_error = max(max_error, error)
                rates.append(df)
        f = np.asarray(x)
        Z.append(f)
        jump = np.array([phi(row[:25], row[25:])[0] for row in prejump]) - f[2:81:2]
        cost = h[:, 9]
        if method == "integral":
            G = np.r_[np.cumsum((0.5 * MAIN.dt * (cost[1:] + cost[:-1]))[::-1])[::-1], 0.0][::20]
            X.append(np.vstack((f[:-10] - f[10:], 0.2 * (f[:-1] - f[-1]), jump)))
            Y.append(np.r_[G[:-10] - G[10:], 0.2 * (G[:-1] - G[-1]), np.zeros(len(jump))])
        else:
            # The sign is chosen so -dot(phi) w approximates the running cost.
            weight = np.sqrt(4455.0 / 2250.0)
            X.append(np.vstack((-weight * np.array(rates), jump)))
            Y.append(np.r_[weight * cost[:-1:20], np.zeros(len(jump))])
    if method == "model":
        # fit() divides by the row count. Zero-padding preserves denominator 4655.
        assert sum(map(len, Y)) == 2450 and max_error < 1.0e-5, max_error
        X.append(np.zeros((2205, 87)))
        Y.append(np.zeros(2205))
    assert sum(map(len, Y)) == 4655
    data = tuple(map(np.asarray, (np.vstack(X), np.hstack(Y), np.vstack(Z), JA, F, lo, hi, As, bs)))
    return data, max_error if method == "model" else ""


def collect(pool, policy, cases):
    def one(case):
        params, pos = case
        return stream(policy, params=params, pos=pos, kind=2)

    return list(pool.map(one, cases))
