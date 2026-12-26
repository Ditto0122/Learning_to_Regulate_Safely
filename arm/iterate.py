"""Integral policy evaluation with partial records and reset matching."""

import itertools
from sim import HALF, ESTIMATE0, TRUTH, trial
import sim
import model
from train import critic
import numpy as np

TRAIN = [(TRUTH, off) for off in [(0.0, 0.0), *itertools.product([-0.12, 0.12], [-0.08, 0.08])]]
VALID = [(TRUTH, off) for off in [(0.06, 0.04), (-0.06, -0.04)]] + [
    (ESTIMATE0 + v * HALF, (0.0, 0.0)) for v in (0.0, 0.8, -0.8)
]
GRID = np.arange(0, 2000, 5)


def actor_features(x):
    return model.actor_features(x, sim.ORIENTATION)


def build(trajectories, policy, method):
    assert method == "integral"
    states, rows, labels, jumps = [], [], [], []
    for h, x, pre, _ in trajectories:
        states.append(x[::5])
        f = np.array([model.features(v, sim.ORIENTATION) for v in x])
        for step, weight in [(50, 1.0), (2000, 0.2)]:
            j = np.minimum(GRID + step, 2000)
            rows.append(weight * (f[GRID] - f[j]))
            labels.append(weight * (h[j, 4] - h[GRID, 4]))
        jumps.append(np.array([model.features(v, sim.ORIENTATION) for v in pre]) - f[10::10])
    return (
        np.vstack(states),
        np.vstack(rows + jumps),
        np.r_[np.concatenate(labels), np.zeros(1000)],
        0.0,
    )
