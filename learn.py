"""Uniform on-policy tangent updates from the original analytic controller.
Usage: python -B learn.py arm [rounds=100] [base_step=.04] [refit]
       python -B learn.py uav [rounds=100] [base_step=.003] [refit|fixed|plain|model|direct]
"""

import os, sys, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

for key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parent
TASK = sys.argv[1]
PROJECT = "--project" in sys.argv
ARGS = [a for a in sys.argv if a != "--project"]
POLICY_MODE = 5 if PROJECT else 4
REFIT = "feasible" if PROJECT else "refit"
assert TASK in ("arm", "uav")
ARM = TASK == "arm"
sys.path.insert(0, str(ROOT / TASK))
import iterate as it
import train as tr
import numpy as np

pool = ThreadPoolExecutor(int(os.environ.get("PI_WORKERS", "3")))
TRAIN = it.TRAIN
VAL = it.VALID if ARM else it.VAL
OUT = ROOT / "study" / TASK
OUT.mkdir(exist_ok=True, parents=True)


def batch(p, cases, sub=8):
    if ARM:
        return list(
            pool.map(
                lambda c: it.trial(p, truth=c[0], offset=c[1], sub=sub, rule=2),
                cases,
            )
        )
    return it.collect(pool, (p, 0.01, POLICY_MODE), cases)


def fit(b, p, frozen=None, mode="refit"):
    method = "model" if mode == "model" else "integral"
    """Integral evaluation of the sampled controller. No actor regression."""
    if ARM:
        X, D, Y, _ = it.build(b, p, method)
        if frozen is None:
            w, stats = it.critic(X, D, Y, 0.1, 0.0 if mode == "plain" else 2.0 * 5000 / len(D))
        else:
            w, stats = frozen, dict(rms=np.sqrt(np.mean((D @ frozen - Y) ** 2)))
        A = np.stack([it.actor_features(v) for v in X])
        R = np.vstack([h[::5, 10:12] for h, x, pre, r in b])
    else:
        X, _ = it.dataset(b, method)
        if frozen is None:
            w, stats = it.fit(X, 50.0, 0.0 if mode == "plain" else 25.0)
        else:
            D, Y = X[:2]
            w, stats = frozen, dict(residual_rms=np.sqrt(np.mean((D @ frozen - Y) ** 2)))
        A = X[4]
        R = np.vstack([h[::20, 36:39] for r, h, pre in b])
    return w, stats, A, R, active_direction(X, w, R, mode)


def active_direction(data, w, R, mode):
    """Project -R_cost^(-1) dH/dv onto the current face of A v >= b."""
    if ARM:
        from qstage import rows
        import sim
        from model import direction, quantities

        def constraints(s):
            _, _, _, _, d, n1, n2 = quantities(s)
            return rows(*s[12:14], d, n1, n2, s[14])

        poly = np.stack([constraints(s) for s in data])
        C, h = poly[:, :, :2], poly[:, :, 2]
        D = -np.stack([direction(s, w, sim.ORIENTATION) for s in data]) / 0.7 - R
    else:
        C, h = data[-2:]
        D = -np.einsum("nki,k->ni", data[3], w) / it.MAIN.r_action - R
    slack = np.einsum("nki,ni->nk", C, R) - h
    assert slack.min() > -1.0e-7
    M = C * (np.abs(slack) < 1.0e-7)[:, :, None]
    E = D - (np.linalg.pinv(M) @ (M @ D[:, :, None]))[:, :, 0]
    target = None
    if mode == "direct":
        assert not ARM
        opts = [tr.velocity(v, a, b) for v, a, b in zip(D + R, C, h)]
        assert all(ok for _, ok in opts)
        target = np.stack([v for v, _ in opts])
    return E, M, D, target


def metric(sample):
    if ARM:
        h, _, _, a = sample
        J, t, ok, d, u, q, g, c, y = (
            a[k]
            for k in (
                "J",
                "ts",
                "settled",
                "minDSM",
                "maxUtil",
                "fails",
                "minGap",
                "minPhysical",
                "Iq",
            )
        )
        v = h[:, 10:12]
    else:
        a, h, _ = sample
        J, t, d, u, q, g, y = (
            a[k] for k in ("J45", "ts", "min_dsm", "max_util", "qp_fail", "min_gap", "Iq")
        )
        c = min(a["clearance"], a["box"])
        ok = t >= 0 and a["final_speed"] < 0.025
        v = h[:, 36:39]
    dv = np.diff(v, axis=0)
    safe = d >= 0 and c >= 0 and g >= -1e-8 and u <= 1.0 and q == 0
    return dict(
        J=J,
        ts=t,
        settled=int(ok),
        minDSM=d,
        maxUtil=u,
        fails=int(q),
        minGap=g,
        clearance=c,
        pass_all=int(ok and safe),
        Iq=y,
        rms_dv=np.sqrt(np.mean(np.sum(dv**2, axis=1))),
        TV=np.linalg.norm(dv, axis=1).sum(),
        flips=int(((v[:-1, -1] * v[1:, -1] < 0) & (abs(dv[:, -1]) > 0.2)).sum()),
    )


def single(p, c, sub=8):
    # This function only evaluates rollouts.
    if ARM:
        return metric(it.trial(p, truth=c[0], offset=c[1], sub=sub, rule=2))
    return metric(it.stream((p, 0.01, POLICY_MODE), params=c[0], pos=c[1], kind=2))


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fp:
        wr = csv.DictWriter(fp, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def summarize(s):
    ts = [r["ts"] for r in s if r["settled"]]
    return dict(
        J=np.mean([r["J"] for r in s]),
        settled=sum(r["settled"] for r in s),
        ts=np.mean(ts) if ts else np.nan,
        passed=sum(r["pass_all"] for r in s),
        minDSM=min(r["minDSM"] for r in s),
        minGap=min(r["minGap"] for r in s),
        maxUtil=max(r["maxUtil"] for r in s),
        fails=sum(r["fails"] for r in s),
        clearance=min(r["clearance"] for r in s),
        rms_dv=np.mean([r["rms_dv"] for r in s]),
        TV=np.mean([r["TV"] for r in s]),
        flips=sum(r["flips"] for r in s),
    )


def tangent_step(A, R, geometry, p, b, alpha):
    """Ridge LS for the change in applied velocity under a fixed active face.

    P projects onto ker(M) at each training state. A row of the design Z
    maps the free actor parameters to P times the nominal increment.
    For multiple/weakly active constraints this is a local model only.
    Always use the full QP in rollouts and in the same-state check below.
    """
    E, M, D, target = geometry
    F = A
    P = np.eye(R.shape[1]) - np.linalg.pinv(M) @ M
    desired = E
    if target is not None:
        desired = target - R
        P = np.broadcast_to(np.eye(R.shape[1]), P.shape)
    Z = np.einsum("nij,nk->nikj", P, F).reshape(len(A) * R.shape[1], -1)
    H = Z.T @ Z + np.eye(Z.shape[1])
    rhs = Z.T @ desired.ravel()
    d = np.linalg.solve(H, rhs)
    v = d.reshape(F.shape[1], R.shape[1])
    nxt = p + alpha * v
    model = (Z @ d).reshape(R.shape)
    np.testing.assert_allclose(model, np.einsum("nij,nj->ni", P, A @ v), atol=1.0e-9)
    np.testing.assert_allclose(np.sum(desired * model), np.sum(model**2) + d @ d, rtol=1.0e-7)
    if ARM:
        from qstage import rows, qp
        from model import quantities

        def applied(s, z):
            _, _, _, _, d, n1, n2 = quantities(s)
            poly = rows(*s[12:14], d, n1, n2, s[14])
            x, y, failed = qp(poly, *z)
            assert not failed
            return x, y

        X = np.vstack([x[::5] for h, x, pre, r in b])
        actual = np.stack([applied(s, z) for s, z in zip(X, A @ nxt)])
    else:

        def applied(h, z):
            s = h[11:36]
            C, y, _ = it.reference_constraints(
                s,
                it.GAINS,
                it.LAM,
                it.TA,
                it.MAIN.eps,
                it.TASK.low,
                it.TASK.high,
                it.TASK.obstacle,
                it.CAP,
                it.MAIN.kappa,
                it.MAIN.decay,
                it.MAIN.rate,
                True,
                it.MAIN.reserve_guard,
            )
            base = -it.MAIN.rate_max * np.tanh(
                it.MAIN.local_gain * (s[21:24] - it.TASK.target) / it.MAIN.rate_max
            )
            if PROJECT:
                base, ok = tr.velocity(base, C, y)
                assert ok
            rho, ok = tr.velocity(base + z, C, y)
            assert ok
            return rho

        X = np.vstack([h[::20] for r, h, pre in b])
        actual = np.stack([applied(s, z) for s, z in zip(X, A @ nxt)])
    old = np.stack([applied(s, z) for s, z in zip(X, A @ p)])
    replay_error = float(np.max(abs(old - R)))
    assert replay_error < 1.0e-8, replay_error
    diff = actual - R
    ratio = 0.7 if ARM else it.MAIN.r_action
    # Describe which training states actually admit a tangent change.
    rank = np.linalg.matrix_rank(M)
    early = np.tile(np.arange(len(A) // len(TRAIN)) < 50, len(TRAIN))
    check = dict(
        full_rank=np.mean(rank == R.shape[1]),
        early_full_rank=np.mean(rank[early] == R.shape[1]),
        early_applied_rms=np.sqrt(np.mean(np.sum(diff[early] ** 2, axis=1))),
        tangent_fraction=np.linalg.norm(E) / max(1.0e-15, np.linalg.norm(D)),
        alpha=alpha,
        ridge=1.0,
        replay_error=replay_error,
        normal_error=np.max(np.abs(H @ d - rhs)),
        nominal_step_max=np.max(np.linalg.norm(A @ (nxt - p), axis=1)),
        applied_step_max=np.max(np.linalg.norm(diff, axis=1)),
        applied_step_rms=np.sqrt(np.mean(np.sum(diff**2, axis=1))),
        linear_slope=-ratio * np.mean(np.sum(D * model, axis=1)),
        predicted_H=ratio
        * np.mean(np.sum(0.5 * (alpha * model) ** 2 - D * alpha * model, axis=1)),
        measured_H=ratio * np.mean(np.sum(0.5 * diff**2 - D * diff, axis=1)),
    )
    return nxt, check


def train(count=100, alpha=0.04 if ARM else 0.003, mode="refit"):
    assert mode in (("refit",) if ARM else ("refit", "fixed", "plain", "model", "direct"))
    if ARM:
        import sim

        assert not PROJECT
    if PROJECT:
        assert mode == "refit"
    prefix = REFIT if mode == "refit" else mode
    if alpha != (0.04 if ARM else 0.003):
        prefix += "_" + str(alpha)
    p = np.zeros((84, 2) if ARM else (88, 3))
    if ARM:
        p[:2] = -0.65 * np.eye(2)
    b = batch(p, TRAIN)
    if ARM:
        # The goal policy uses only its diagonal matrix, with no angular features.
        # Orient the chart by the observed deflection under this policy.
        lateral = np.array([x[::5, 13].mean() for h, x, pre, r in b])
        sim.ORIENTATION = float(np.sign(lateral.mean()))
        if not sim.ORIENTATION:
            raise ValueError("No lateral deflection in the record.")
        print("Initial lateral reference means", lateral, "orientation", sim.ORIENTATION)
    else:
        initial = it.collect(pool, it.GOALPOL, TRAIN)
        for a, c in zip(b, initial):
            np.testing.assert_array_equal(a[1], c[1])
        del initial
    curve, records, checks = [], [], []
    actors = [p]
    critics = []

    def record(j, stats):
        row = dict(
            round=j,
            critic_rms=stats.get("rms", stats.get("residual_rms", "")),
            hinge=stats.get("hinge", stats.get("mean_hinge", "")),
            weight_norm=np.linalg.norm(p),
            linear_update=np.linalg.norm(p[:2] - actors[-2][:2]) if ARM and j else 0.0,
            local_max_real=(np.linalg.eigvals(p[:2].T).real.max() if ARM else -it.MAIN.local_gain),
        )
        for bank, rows in (
            ("train", list(map(metric, b))),
            ("val", list(pool.map(lambda c: single(p, c), VAL))),
        ):
            records.extend(dict(round=j, bank=bank, case=i, **r) for i, r in enumerate(rows))
            row.update({bank + "_" + k: v for k, v in summarize(rows).items()})
        curve.append(row)
        print(
            TASK,
            prefix,
            j,
            round(row["train_J"], 6),
            round(row["val_J"], 6),
            row["train_passed"],
            row["val_passed"],
            round(row["local_max_real"], 5),
            round(row["val_ts"], 3),
            flush=True,
        )

    record(0, {})
    for j in range(1, count + 1):
        frozen = critics[0] if mode == "fixed" and j > 1 else None
        w, stats, A, R, geo = fit(b, p, frozen, mode)
        p, check = tangent_step(A, R, geo, p, b, alpha / np.sqrt(j) if ARM else alpha)
        checks.append(dict(round=j, **check))
        actors.append(p)
        critics.append(w)
        b = batch(p, TRAIN)
        record(j, stats)
        failed = curve[-1]["train_passed"] < len(TRAIN)
        if failed or j in (1, 5, 10, 21, 50, 100, count) or j % 50 == 0:
            write(prefix + "_curve.csv", curve)
            write(prefix + "_runs.csv", records)
            write(prefix + "_hamiltonian.csv", checks)
            np.savez_compressed(
                OUT / (prefix + ".npz"),
                actor=np.stack(actors),
                critic=np.stack(critics),
                alpha=alpha,
                **(dict(orientation=sim.ORIENTATION, lateral=lateral) if ARM else {}),
            )
        if failed:
            print("Stopped after recording a failed training case.", flush=True)
            break


if __name__ == "__main__":
    train(
        int(ARGS[2]) if len(ARGS) > 2 else 100,
        float(ARGS[3]) if len(ARGS) > 3 else (0.04 if ARM else 0.003),
        ARGS[4] if len(ARGS) > 4 else "refit",
    )
    pool.shutdown()
