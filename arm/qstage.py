"""Scalar implementation of arm_core dynamics and QP for repeated RK4 stages."""

import numpy as np
import math

from numba import njit
from arm_core import CV, CB, AE, AZ0, AZ2, COR, LOW, HIGH, ESTIMATE0, LAM, LIMITS, GUARD


@njit(cache=True)
def bound(x, y, i):
    if i == 0:
        a, b = 1.88 + 0.8 * math.cos(y), 16.0 / 75 + 0.4 * math.cos(y)
        da, db = -0.8 * math.sin(y), -0.4 * math.sin(y)
        Q = CB * math.sqrt(0.8) + COR[0]
        gj = x
    else:
        a, b = 16.0 / 75 + 0.4 * math.cos(y), 16.0 / 75
        da, db = -0.4 * math.sin(y), 0.0
        Q = CB * 0.4 + COR[1]
        gj = y
    ls = np.empty(4)
    dl = np.empty(4)
    k = 0
    maxval = -1.0e10
    for kap in (0.8, 1.2):
        for dc in (0.1, 0.3):
            e1 = AE * a + (kap - 2 * dc if i == 0 else 0.0)
            e2 = AE * b + (kap - 2 * dc if i == 1 else 0.0)
            h1 = AZ0 / 0.1 * a + (0.2 * dc if i == 0 else 0.0)
            h2 = AZ0 / 0.1 * b + (0.2 * dc if i == 1 else 0.0)
            z1 = AZ2 * 3 * a + (3 * dc if i == 0 else 0.0)
            z2 = AZ2 * 3 * b + (3 * dc if i == 1 else 0.0)
            ls[k] = e1 * e1 + e2 * e2 + h1 * h1 + h2 * h2 + z1 * z1 + z2 * z2
            dl[k] = 2.0 * (
                AE * (e1 * da + e2 * db)
                + (AZ0 / 0.1) * (h1 * da + h2 * db)
                + 3 * AZ2 * (z1 * da + z2 * db)
            )
            maxval = max(maxval, ls[k])
            k += 1
    sm = 0.0
    dx = 0.0
    for k in range(4):
        wt = math.exp((ls[k] - maxval) * 10.0)
        sm += wt
        dx += wt * dl[k]
    L = math.sqrt(maxval + 0.1 * math.log(sm))
    dL = dx / (2 * L * sm)
    sj = math.sqrt(gj * gj + 0.0025)
    head = LIMITS[i] - 1.2 * sj - 0.15
    r = 2 * head / (L + math.sqrt(L * L + 4 * Q * head))
    z = -r / (L + 2 * Q * r)
    return (
        0.5 * r * r,
        (z * 1.2 * gj / sj if i == 0 else 0.0),
        z * (dL * r + (1.2 * gj / sj if i == 1 else 0.0)),
    )


@njit(cache=True)
def walls(x, y, i):
    a, b = math.cos(x), math.sin(x)
    L = 1.0
    dx = 0.0
    dy = 0.0
    if i == 1:
        p = 0.8 * math.cos(x + y)
        q = 0.8 * math.sin(x + y)
        a += p
        b += q
        dx = -q
        dy = p
        L = 3.88
    h = 1.45 - 0.35 * b * b - a
    hx = b - 0.7 * b * a
    hy = -dx - 0.7 * b * dy
    A = math.sqrt(1 + 0.49 * b * b)
    eps = (math.sqrt(A * A + 1.4 * max(0.0, h)) - A) / 0.7
    d = eps / (L * (A + 0.7 * eps))
    return (
        h,
        hx,
        hy,
        0.5 * eps * eps / L,
        d * (hx - eps * 0.49 * b * a / A),
        d * (hy - eps * 0.49 * b * dy / A),
    )


@njit(cache=True)
def rows(x, y, d, n1, n2, S):
    a = np.empty((18, 3))
    for i in range(2):
        h, hx, hy, gm, gx, gy = walls(x, y, i)
        a[i, 0] = hx
        a[i, 1] = hy
        a[i, 2] = -2 * h
        a[6 + i, 0] = gx - n1
        a[6 + i, 1] = gy - n2
        a[6 + i, 2] = -d - 3 * (gm - S - GUARD)
        gm, gx, gy = bound(x, y, i)
        a[12 + i, 0] = gx - n1
        a[12 + i, 1] = gy - n2
        a[12 + i, 2] = -d - 3 * (gm - S - GUARD)
    for j in range(4):
        t = 1.0 if j % 2 == 0 else -1.0
        h = 2.6 + t * x if j < 2 else 2.8 + t * y
        hx = t if j < 2 else 0.0
        hy = t if j >= 2 else 0.0
        a[j + 2, 0] = hx
        a[j + 2, 1] = hy
        a[j + 2, 2] = -2 * h
        a[8 + j, 0] = h * hx - n1
        a[8 + j, 1] = h * hy - n2
        a[8 + j, 2] = -d - 3 * (0.5 * h * h - S - GUARD)
        a[14 + j, 0] = hx
        a[14 + j, 1] = hy
        a[14 + j, 2] = -0.8
    return a


@njit(cache=True)
def feasible(a, x, y):
    for i in range(18):
        if a[i, 0] * x + a[i, 1] * y + 2.0e-9 < a[i, 2]:
            return False
    return True


@njit(cache=True)
def qp(a, x, y):
    beta = np.empty(18)
    for i in range(18):
        norm = math.sqrt(a[i, 0] ** 2 + a[i, 1] ** 2)
        if norm <= 1.0e-12:
            if a[i, 2] > 2.0e-9:
                return 0.0, 0.0, 1
            a[i, 0] = 0.0
            a[i, 1] = 0.0
            a[i, 2] = -1.0
        else:
            for j in range(3):
                a[i, j] /= norm
        beta[i] = a[i, 2] - a[i, 0] * x - a[i, 1] * y
    if feasible(a, x, y):
        return x, y, 0
    for i in range(18):
        if beta[i] < -1.0e-9:
            continue
        X = x + beta[i] * a[i, 0]
        Y = y + beta[i] * a[i, 1]
        if feasible(a, X, Y):
            return X, Y, 0
    for i in range(18):
        for j in range(i + 1, 18):
            det = a[i, 0] * a[j, 1] - a[j, 0] * a[i, 1]
            if abs(det) < 1.0e-10:
                continue
            dx = (beta[i] * a[j, 1] - beta[j] * a[i, 1]) / det
            dy = (a[i, 0] * beta[j] - a[j, 0] * beta[i]) / det
            li = (dx * a[j, 1] - dy * a[j, 0]) / det
            lj = (a[i, 0] * dy - a[i, 1] * dx) / det
            if li < -1.0e-8 or lj < -1.0e-8:
                continue
            if feasible(a, x + dx, y + dy):
                return x + dx, y + dy, 0
    return 0.0, 0.0, 1


@njit(cache=True)
def stage(s, truth, anchor, beta):
    q1, q2, v1, v2, e1, e2 = s[:6]
    x = s[12]
    y = s[13]
    S = s[14]
    ha = np.empty(6)
    for i in range(6):
        ha[i] = min(HIGH[i], max(LOW[i], s[6 + i]))
    r1 = q1 - x
    r2 = q2 - y
    h1 = e1 - r1
    h2 = e2 - r2
    z1 = v1 + 2 * r1 - 0.02 * h1
    z2 = v2 + 2 * r2 - 0.02 * h2
    d = 0.02 * (h1 * h1 + h2 * h2) + 2.0 * (r1 * r1 + r2 * r2) + (z1 * z1 + z2 * z2) / 3
    n1 = 0.01 * h1 - r1 - 2.02 * z1 / 9
    n2 = 0.01 * h2 - r2 - 2.02 * z2 / 9
    a = rows(x, y, d, n1, n2, S)
    ex = x + 2.2
    ey = y
    # First two rows of the current actor, plus the sampled nonlinear part.
    nx = ex * beta[0] + ey * beta[2] + beta[4]
    ny = ex * beta[1] + ey * beta[3] + beta[5]
    dm = 1.0e4
    for j in range(6, 14):
        dm = min(dm, (-a[j, 2] - d) / 3.0 + GUARD)
    vx, vy, f = qp(a, nx, ny)
    M = 1.88 + 0.8 * math.cos(q2)
    N = 16.0 / 75 + 0.4 * math.cos(q2)
    T = 16.0 / 75
    det = M * T - N * N
    U = T / det
    V = -N / det
    W = M / det
    cv1 = 0.4 * math.sin(q2) * (-2 * v1 * v2 - v2 * v2)
    cv2 = 0.4 * math.sin(q2) * v1 * v1
    p1 = -2 * v1 - 0.04 * e1 - 9 * r1 - 3 * z1
    p2 = -2 * v2 - 0.04 * e2 - 9 * r2 - 3 * z2
    u1 = cv1 + ha[0] * q1 + ha[2] * v1 + ha[4] + M * p1 + N * p2
    u2 = cv2 + ha[1] * q2 + ha[3] * v2 + ha[5] + N * p1 + T * p2
    util = max(abs(u1) / 16.0, abs(u2) / 10.0)
    u1 = min(16.0, max(-16.0, u1))
    u2 = min(10.0, max(-10.0, u2))
    l1 = u1 - cv1 - truth[0] * q1 - truth[2] * v1 - truth[4]
    l2 = u2 - cv2 - truth[1] * q2 - truth[3] * v2 - truth[5]
    out = np.empty(29)
    out[0] = v1
    out[1] = v2
    out[2] = U * l1 + V * l2
    out[3] = V * l1 + W * l2
    out[4] = -2 * e1 + v1
    out[5] = -2 * e2 + v2
    b1 = -5 * (U * z1 + V * z2)
    b2 = -5 * (V * z1 + W * z2)
    out[6] = q1 * b1
    out[7] = q2 * b2
    out[8] = v1 * b1
    out[9] = v2 * b2
    out[10] = b1
    out[11] = b2
    out[12] = vx
    out[13] = vy
    out[14] = -d + n1 * vx + n2 * vy
    for i in range(6):
        j = i + 6
        if (anchor[j] <= LOW[i] + 1.0e-13 and s[j] <= LOW[i] + 1.0e-13 and out[j] < 0) or (
            anchor[j] >= HIGH[i] - 1.0e-13 and s[j] >= HIGH[i] - 1.0e-13 and out[j] > 0
        ):
            out[j] = 0.0
        else:
            out[14] += (s[j] - ha[i]) * out[j] / LAM
    for i in range(2):
        t = U if i == 0 else V
        r = V if i == 0 else W
        j = 15 + 6 * i
        out[j] = t * q1 * 0.2
        out[j + 1] = r * q2 * 0.2
        out[j + 2] = t * v1 * 0.1
        out[j + 3] = r * v2 * 0.1
        out[j + 4] = t * 0.15
        out[j + 5] = r * 0.15
        out[27 + i] = t * (u1 - cv1 - q1 - 0.2 * v1) + r * (u2 - cv2 - q2 - 0.2 * v2)
    # Audits only: these quantities are never read by the controller.
    B = S - 0.5 * (0.01 * (h1 * h1 + h2 * h2) + r1 * r1 + r2 * r2 + (z1 * z1 + z2 * z2) / 9.0)
    for j in range(6):
        B -= 0.5 * (ha[j] - truth[j]) ** 2 / LAM
    cp = math.cos(q1)
    sp = math.sin(q1)
    H = min(
        2.6 - abs(q1),
        2.8 - abs(q2),
        1.45 - 0.35 * sp * sp - cp,
        1.45 - 0.35 * (sp + 0.8 * math.sin(q1 + q2)) ** 2 - cp - 0.8 * math.cos(q1 + q2),
    )
    return out, f, dm, util, B, H
