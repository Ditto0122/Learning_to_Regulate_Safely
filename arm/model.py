"""Fixed hidden features. Only output weights are fit. Inputs are measured."""

import math
import numpy as np
from numba import njit
from qstage import rows, qp
from arm_core import ESTIMATE0, LOW, HIGH


@njit(cache=True)
def encode(s):
    z = np.empty(64)
    for i in range(2):
        z[i] = s[i] / 2.5
        z[i + 2] = s[i + 2]
        z[i + 4] = 2 * s[i + 4]
        z[i + 12] = s[i + 12] / 2.5
    for j in range(6):
        z[j + 6] = 2 * (s[j + 6] - ESTIMATE0[j]) / (HIGH[j] - LOW[j])
    z[14] = 10 * s[14]
    for j in range(15, 62):
        z[j] = s[j] / (1.0 + abs(s[j]))
    z[62] = s[62] / 0.2
    z[63] = s[63] / 200.0
    return z


@njit(cache=True)
def quantities(s, sign=1.0):
    x, y = s[12:14]
    ex = x + 2.2
    ey = y
    ang = math.atan2(sign * y, x)
    if ang < -math.pi / 2:
        ang += 2 * math.pi
    a = math.pi - ang
    r1 = s[0] - x
    r2 = s[1] - y
    h1 = s[4] - r1
    h2 = s[5] - r2
    z1 = s[2] + 2 * r1 - 0.02 * h1
    z2 = s[3] + 2 * r2 - 0.02 * h2
    d = 0.02 * (h1 * h1 + h2 * h2) + 2.0 * (r1 * r1 + r2 * r2) + (z1 * z1 + z2 * z2) / 3
    n1 = 0.01 * h1 - r1 - 2.02 * z1 / 9
    n2 = 0.01 * h2 - r2 - 2.02 * z2 / 9
    return a, ex, ey, 0.5 * (ex * ex + ey * ey), d, n1, n2


@njit(cache=True)
def features(s, sign):
    a, ex, ey, E, d, n1, n2 = quantities(s, sign)
    f = np.empty(71)
    t = a / math.pi
    f[:7] = np.array(
        [
            math.sqrt(a * a + 0.04) - 0.2,
            0.03 * a * t,
            0.03 * a * t * t,
            0.02 * E * t**3,
            0.02 * E,
            0.04 * ((s[0] + 2.2) ** 2 + s[1] ** 2),
            s[14],
        ]
    )
    f[7:] = 0.0075 * E * encode(s)
    return f


@njit(cache=True)
def direction(s, w, sign):
    x, y = s[12:14]
    a, ex, ey, E, d, n1, n2 = quantities(s, sign)
    u = a / math.pi
    rad = 0.02 * w[3] * u**3 + 0.02 * w[4] + 0.0075 * (w[7:] @ encode(s))
    ang = (
        w[0] * a / math.sqrt(a * a + 0.04)
        + 0.03 * w[1] * 2 * u
        + 0.03 * w[2] * 3 * u * u
        + 0.02 * w[3] * E * 3 * u * u / math.pi
    )
    ang = sign * ang / max(1.0e-10, x * x + y * y)
    en = w[6] + 0.075 * E * w[21]
    return (
        rad * ex + ang * y + en * n1 + 0.003 * E * w[19],
        rad * ey - ang * x + en * n2 + 0.003 * E * w[20],
    )


@njit(cache=True)
def actor_features(s, sign):
    a, ex, ey, E, d, n1, n2 = quantities(s, sign)
    f = np.empty(84)
    f[0] = ex
    f[1] = ey
    scale = E / (0.12 + E)
    for j in range(18):
        f[2 + j] = scale * math.exp(-0.5 * ((a - 0.19 * j) / 0.22) ** 2)
    f[20:] = scale * 0.05 * encode(s)
    return f
