"""Online joint-information study on the two-link arm. Run from this directory."""

from pathlib import Path
import os, csv, itertools, argparse, time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import tempfile

CACHE = tempfile.TemporaryDirectory()
os.environ["NUMBA_CACHE_DIR"] = CACHE.name
import numpy as np
from numba import njit
from qstage import stage
from arm_core import LAM, LOW, HIGH, GUARD, START, ESTIMATE0, TRUTH, TARGET
from model import actor_features, quantities

HERE = Path(__file__).resolve().parent
ORIENTATION = 1.0  # Set from the goal-policy record, then saved with the actor.
HALF = 0.5 * (HIGH - LOW)
DELTA = 1.0e-8
PAD = 1.0e-10
EPS = 1.0e-13
NUM = 2.0e-7


@njit(cache=True)
def interval(G, p, qabs, delta):
    inv = np.linalg.inv(G + delta * np.eye(6))
    centre = inv @ p
    radius = delta * np.sum(np.abs(inv), axis=1) + EPS * (np.abs(inv) @ qabs) + PAD
    lo = np.maximum(-1.0, centre - radius)
    hi = np.minimum(1.0, centre + radius)
    return lo, hi


@njit(cache=True)
def state(s, start_v, G, p, qabs, i):
    X = np.empty(64)
    X[:29] = s
    X[27:29] += start_v - s[2:4]
    j = 29
    for a in range(6):
        for b in range(a, 6):
            X[j] = G[a, b]
            j += 1
    X[50:56] = p
    X[56:62] = qabs
    X[62] = (i % 10) * 0.02
    X[63] = i // 10
    return X


@njit(nogil=True, cache=True)
def run(s0, truth, sub, weights, rule, sign):
    dt = 0.02 / sub
    s = s0.copy()
    data = np.zeros((2001, 64))
    pre = np.zeros((200, 64))
    hist = np.zeros((2001, 12))
    G = np.zeros((6, 6))
    p = np.zeros(6)
    qabs = np.zeros(6)
    start_v = s[2:4].copy()
    theta_norm = (truth - ESTIMATE0) / HALF
    DM = 1.0e4
    UTIL = 0.0
    BMIN = 1.0e4
    HMIN = 1.0e4
    err = 0.0
    vio = 0.0
    I = 0.0
    U = 0.0
    gap = 0.0
    fails = 0
    beta = np.zeros(6)
    beta[:4] = weights[:2].flatten()
    nonlinear = np.any(weights[2:] != 0.0)
    for i in range(2001):
        if i > 0 and i % 10 == 0:
            X = state(s, start_v, G, p, qabs, i)
            X[62] = 0.2
            X[63] -= 1
            pre[i // 10 - 1] = X
            A = s[15:27].reshape((2, 6))
            b = s[27:29] - s[2:4] + start_v
            Gj = A.T @ A
            pj = A.T @ b
            abj = np.sum(np.abs(A), axis=0)
            G += Gj
            p += pj
            qabs += abj
            lo, hi = interval(Gj, pj, abj, DELTA)
            if rule == 2:
                L, VV = interval(G, p, qabs, DELTA)
                lo = np.maximum(lo, L)
                hi = np.minimum(hi, VV)
            assert np.all(lo <= hi)
            E = (
                0.5
                * np.sum(
                    np.maximum(
                        (ESTIMATE0 + lo * HALF - s[6:12]) ** 2,
                        (ESTIMATE0 + hi * HALF - s[6:12]) ** 2,
                    )
                )
                / LAM
            )
            if rule > 0:
                e = s[:2] - s[12:14]
                e0 = s[4:6] - e
                z = s[2:4] + 2 * e - 0.02 * e0
                v0 = 0.5 * (0.01 * (e0 @ e0) + e @ e + z @ z / 9)
                s[14] = min(s[14], v0 + E + NUM)
            vio = max(vio, np.max(lo - theta_norm), np.max(theta_norm - hi))
            err = max(err, np.max(np.abs(A @ theta_norm - b)))
            s[15:29] = 0.0
            start_v = s[2:4].copy()
        X = state(s, start_v, G, p, qabs, i)
        data[i] = X
        if nonlinear:
            beta[4:] = actor_features(X, sign)[2:] @ weights[2:]
        for j in range(sub):
            k1, f1, sm, su, sb, sh = stage(s, truth, s, beta)
            DM = min(DM, sm)
            UTIL = max(UTIL, su)
            BMIN = min(BMIN, sb)
            HMIN = min(HMIN, sh)
            if j == 0:
                hist[i] = np.array(
                    [
                        i * 0.02,
                        np.linalg.norm(s[:2] - TARGET),
                        np.linalg.norm(s[12:14] - TARGET),
                        np.linalg.norm(s[2:4]),
                        0.4 * I + 0.35 * U,
                        I,
                        U,
                        sb,
                        sm,
                        su,
                        k1[12],
                        k1[13],
                    ]
                )
            if i == 2000:
                break
            s2 = s + 0.5 * dt * k1
            k2, f2, _, _, _, _ = stage(s2, truth, s, beta)
            s3 = s + 0.5 * dt * k2
            k3, f3, _, _, _, _ = stage(s3, truth, s, beta)
            s4 = s + dt * k3
            k4, f4, _, _, _, _ = stage(s4, truth, s, beta)
            for x, d, w in ((s, k1, 1.0), (s2, k2, 2.0), (s3, k3, 2.0), (s4, k4, 1.0)):
                I += dt * w / 6 * ((x[0] + 2.2) ** 2 + x[1] ** 2)
                U += dt * w / 6 * (d[12] ** 2 + d[13] ** 2)
            gap += dt * sb
            s += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            s[6:12] = np.minimum(HIGH, np.maximum(LOW, s[6:12]))
            fails += f1 + f2 + f3 + f4
    return hist, data, pre, np.array([DM, UTIL, BMIN, HMIN, float(fails), err, vio, gap / 40.0])


def trial(weights, truth=TRUTH, offset=(0.0, 0.0), sub=8, rule=2):
    assert weights.shape == (84, 2)
    start = START + offset
    s0 = np.r_[
        start, np.zeros(4), ESTIMATE0, start, np.sum(HALF**2) / (2 * LAM) + NUM, np.zeros(14)
    ]
    h, x, pre, meta = run(s0, truth, sub, weights, rule, ORIENTATION)
    done = (h[:, 1] < 0.04) & (h[:, 2] < 0.04) & (h[:, 3] < 0.035)
    ts = (1 + np.where(~done)[0][-1]) * 0.02 if done[-1] else np.nan
    result = dict(
        zip("minDSM maxUtil minGap minPhysical fails residual violation meanGap".split(), meta)
    )
    result.update(
        J=h[-1, 4],
        J5=h[250, 4],
        Iq=h[-1, 5],
        Ir=h[-1, 6],
        ts=ts,
        settled=int(done[-1]),
        final=h[-1, 1],
    )
    return h, x, pre, result
