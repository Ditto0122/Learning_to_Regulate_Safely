"""Audit the independently filtered diagonal target command in the arm test.

Run python -B arm/audit_diagonal.py from the repository root.
The output CSV has one row per plant. Constraint residuals use the original
unnormalized rows, with the endpoint samples at 20 and 40 s both included.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sim
import qstage
import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-8
GOAL = np.zeros((84,2))
GOAL[:2] = -0.65*np.eye(2)


def audit(truth):
    hist, state, _, metrics = sim.trial(GOAL, truth=truth, sub=16, rule=2)
    assert metrics["fails"] == 0
    window = (hist[:, 0] >= 20.0) & (hist[:, 0] <= 40.0)
    sample = state[window]
    rho = hist[window, 10:12]
    v = -0.65 * (sample[:, 12:14] - sim.TARGET)
    rows = []
    for s in sample:
        _, _, _, _, d, n1, n2 = sim.quantities(s)
        rows.append(qstage.rows(*s[12:14], d, n1, n2, s[14]))
    C = np.stack(rows)
    a = C[:, 7, :2]  # The tip dynamic safety margin is row 7 (zero-based).
    slack = np.einsum("ijk,ik->ij", C[:, :, :2], rho) - C[:, :, 2]
    active = np.abs(slack) < TOL
    sole_tip = active[:, 7] & (active.sum(axis=1) == 1)
    speed = np.linalg.norm(rho, axis=1)
    ratio = speed / np.linalg.norm(v, axis=1)
    cos = -(a * v).sum(axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(v, axis=1)
    angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return [
        len(sample),
        sole_tip.sum(),
        np.max(np.abs(slack[:, 7])),
        cos.min(),
        angle.max(),
        ratio.max(),
        speed.min(),
        speed.max(),
        speed[-1],
        ratio[-1],
        hist[-1, 1],
        hist[-1, 2],
    ]


if __name__ == "__main__":
    plants = np.loadtxt(HERE / "plants.csv", delimiter=",", skiprows=1)
    first = audit(plants[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        res = np.array([first, *pool.map(audit, plants[1:])])
    names = (
        "samples,sole_tip,max_abs_tip_slack,min_cos,max_angle_deg,max_ratio,"
        "min_speed,max_speed,end_speed,end_ratio,end_q_error,end_g_error"
    )
    np.savetxt(
        HERE.parent / "study" / "arm" / "audit_diagonal.csv",
        np.c_[np.arange(len(res)), res],
        delimiter=",",
        header="case," + names,
        comments="",
    )
    print("Sole tip active:", int(res[:, 1].sum()), "/", int(res[:, 0].sum()))
    for name, col in zip(names.split(",")[2:], res.T[2:]):
        print(name, col.min(), col.max())
