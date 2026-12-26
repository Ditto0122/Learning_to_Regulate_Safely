"""Replay the same-state projections and verify narrow-passage feasibility.

Run python -B audit.py in the extracted data archive.
"""
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "uav"), str(root / "arm")]
import stream as vehicle
import sim
import qstage
import numpy as np
from numba import njit
from scipy.optimize import linprog

WORKERS = int(os.environ.get("PI_WORKERS", "3"))
TOL = 1.e-6


def records(filename):
    with (root / "study" / filename).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def weights(task):
    with np.load(root / "study" / task / "refit.npz") as archive:
        if task == "arm":
            sim.ORIENTATION = float(archive["orientation"])
        return archive["actor"][100]


arm_w, uav_w = weights("arm"), weights("uav")
plants = np.loadtxt(root / "arm" / "plants.csv", delimiter=",", skiprows=1)
cfg, task = vehicle.MAIN, vehicle.TASK
MAX_RATE, KG, GUARD = cfg.rate_max, cfg.local_gain, cfg.reserve_guard
GA, LA, TA, EPS = cfg.gains, cfg.lam, cfg.time_a, cfg.eps
LOW, HIGH, OB = task.low, task.high, task.obstacle
CAP, KAP, DEC, RA = vehicle.CAP, cfg.kappa, cfg.decay, cfg.rate


@njit
def arm_deltas(h, states, weights, sign):
    changes = np.empty(len(h) - 1)
    active = 0
    for j in range(len(changes)):
        s = states[j]
        rho = h[j, 10:12]
        _, _, _, _, d, n1, n2 = sim.quantities(s, sign)
        a = qstage.rows(s[12], s[13], d, n1, n2, s[14])
        slack = a[:, 0]*rho[0] + a[:, 1]*rho[1] - a[:, 2]
        active += int(min(abs(slack[12]), abs(slack[13])) < 1.e-7)
        nom = sim.actor_features(s, sign) @ weights
        # Disable just the two torque rows. Preserve all velocity limits.
        a[12:14, :2] = 0.
        a[12:14, 2] = -1.
        x, y, fail = qstage.qp(a, nom[0], nom[1])
        if fail:
            raise RuntimeError("Arm projection without command constraints failed")
        changes[j] = np.hypot(x - rho[0], y - rho[1])
    return active, changes


@njit
def uav_deltas(h, weights, target, atoms):
    changes = np.empty(len(h) - 1)
    active = 0
    for j in range(len(changes)):
        z = h[j]
        s = z[11:36]
        rho = z[36:39]
        A, b, _ = vehicle.reference_constraints(
            s, GA, LA, TA, EPS, LOW, HIGH, OB, CAP, KAP, DEC, RA, True, GUARD
        )
        # In the two-cylinder task there are eight domain rows and
        # eight output barrier rows before the common command row.
        active += int(abs(A[16] @ rho.copy() - b[16]) < 1.e-7)
        nom = -MAX_RATE * np.tanh(KG * (s[21:24] - target) / MAX_RATE)
        nom += vehicle.actor_features(s, z[54:95], target, atoms, .01) @ weights
        A[16, :] = 0.
        b[16] = -1.
        v, ok = vehicle.velocity(nom, A, b)
        if not ok:
            raise RuntimeError("Vehicle projection without command constraints failed")
        changes[j] = np.linalg.norm(v - rho)
    return active, changes


def run_arm(i):
    h, states, _, r = sim.trial(arm_w, truth=plants[i], sub=16, rule=2)
    g = states[:, 12:14]
    distance = np.hypot(g[:, 0], np.maximum(0., sim.ORIENTATION * g[:, 1])).min()
    return r["J"], distance, arm_deltas(h, states, arm_w, sim.ORIENTATION)


def run_uav(i):
    r, h, _ = vehicle.stream((uav_w, .01, 4), params=vehicle.THETAS[i])
    return r["J45"], 0., uav_deltas(h, uav_w, task.target, vehicle.ATOMS)


def same_state(name, run, n, period):
    """Record one row per plant and exclude the terminal instant in the projection test."""
    rows = [r for r in records(name + "/policy_runs.csv")
            if (r["bank"], r["mode"], r["round"], r["rule"]) == ("main", "refit", "100", "2")]
    rows.sort(key=lambda r: int(r["case"]))
    result = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, (cost, chart, (active, diff)) in enumerate(pool.map(run, range(n))):
            np.testing.assert_allclose(
                (cost, chart), (float(rows[i]["J"]), float(rows[i]["chart"])),
                atol=1.e-6, rtol=1.e-8,
            )
            result.append(dict(
                task=name, case=i, dt=period, samples=len(diff), active=active,
                changed=int((diff > TOL).sum()), threshold=TOL,
                max_change=float(diff.max()), chart=float(chart),
            ))
    count = sum(r["changed"] for r in result)
    total = sum(r["samples"] for r in result)
    print(f"{name}: {count}/{total} projections changed ({count/total:.2%})")
    if name == "arm":
        print("Minimum distance to angular cut (rad)", min(r["chart"] for r in result))
    return result


def infeasibility(A, b):
    """Minimize t with A v >= b - t 1, then verify the dual bound for |v_i| <= 1.5."""
    lp = linprog(
        [0., 0., 0., 1.], A_ub=np.c_[-A, -np.ones(len(b))],
        b_ub=-b, bounds=[(None, None)]*4, method="highs",
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    lam = np.maximum(0., -lp.ineqlin.marginals)
    # Any feasible v would give lam @ b <= sum_i rate_i * |(A.T @ lam)_i|.
    lower = (lam @ b - RA @ np.abs(A.T @ lam)) / lam.sum()
    if not lower > 1.e-10 or lower > lp.fun + 1.e-8:
        raise ValueError("No strictly positive certificate of infeasibility")
    return lower


def narrow_test():
    """Rebuild the guarded and unguarded constraints at all failed projections."""
    layout = vehicle.Task("center", task.start, task.target, [[0., 0., 1.45]], task.low, task.high)
    params = vehicle.THETAS.copy()
    params[:, 7] = 0.
    symmetric = np.vstack((np.unique(params[:32], axis=0), params[32:]))
    for suffix, dt, sub in [("", .005, 3), ("_fine", .0025, 2)]:
        c = replace(cfg, dt=dt, nsub=sub)
        for line in records("uav/passage_narrow" + suffix + ".csv"):
            if int(line["fails"]) == 0:
                continue
            if line["method"] != "HJB":
                raise ValueError("Unexpected failure in a Goal QP trial")
            i = int(line["case"])
            group = line["group"]
            theta = (vehicle.THETAS if group == "box" else symmetric)[i]
            start = task.start + np.array([0., float(line["offset"]), 0.])
            r, h, _ = vehicle.stream((uav_w, .01, 4), params=theta, pos=start, cfg=c, task=layout)
            # A failed solve is logged as zero reference velocity. Confirm failure
            # by re-solving the complete QP to distinguish ordinary stops.
            samples = []
            for z in h[(h[:, 36:39] == 0.).all(axis=1)]:
                s = z[11:36]
                args = (s, GA, LA, TA, EPS, LOW, HIGH, layout.obstacle, CAP, KAP, DEC, RA, True)
                A, b, dsms = vehicle.reference_constraints(*args, c.reserve_guard)
                nom = -MAX_RATE * np.tanh(KG * (s[21:24] - task.target) / MAX_RATE)
                nom += vehicle.actor_features(s, z[54:95], task.target, vehicle.ATOMS, .01) @ uav_w
                _, ok = vehicle.velocity(nom, A, b)
                if ok:
                    continue
                _, raw, _ = vehicle.reference_constraints(*args, 0.)
                if not (0 < dsms.min() < c.reserve_guard and b.max() > 0 and raw.max() <= 1.e-9):
                    raise ValueError("Unexpected reserve or zero-velocity feasibility result")
                samples.append((z[0], dsms.min(), infeasibility(A, b), raw.max()))
            if len(samples) != r["qp_fail"] or len(samples) != int(line["fails"]):
                raise ValueError("Failure count differs from the original replay")
            time, dsm, lower, raw = np.array(samples).T
            print(f"{dt:g} s, {group} {i}: {len(time)} infeasible, minimum bound {lower.min():.8g}")
            yield dict(
                dt=dt, group=group, case=i, offset=float(line["offset"]), fails=len(time),
                first_s=time.min(), last_s=time.max(), reserve=c.reserve_guard,
                minDSM=dsm.min(), maxDSM=dsm.max(), min_lower_bound=lower.min(),
                max_unguarded_rhs=raw.max(),
            )


def write(name, rows, fields):
    with (root / "study" / name).open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields.split())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    projections = same_state("uav", run_uav, 64, cfg.dt)
    projections.extend(same_state("arm", run_arm, 96, .02))
    failures = list(narrow_test())
    write("constraint_audit.csv", projections,
          "task case dt samples active changed threshold max_change chart")
    write("feasibility_audit.csv", failures,
          "dt group case offset fails first_s last_s reserve minDSM maxDSM min_lower_bound max_unguarded_rhs")
