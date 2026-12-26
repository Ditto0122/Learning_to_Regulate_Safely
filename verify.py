"""Audit the released study tables and checkpoints without executing a simulator.

Run python -B verify.py from this directory. Requires only Python and NumPy.
A check failure raises an exception even under python -O. The saved traces
cover one main-bank plant per policy, not the full integration histories.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARM_ALPHA = 0.04
UAV_ALPHA = 0.003
ROUNDS = 100
MAIN = (0, 1, 10, 21, 50, 100)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def match(actual, expected, where, atol=1e-10):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-10, equal_nan=True, err_msg=where)


def read(path):
    """Read labels verbatim and all other populated fields as numbers."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = []
        for i, row in enumerate(csv.DictReader(stream), 2):
            for k, v in row.items():
                if k in ("mode", "bank", "method", "group", "task") or (
                    v == "" and k in ("critic_rms", "hinge")
                ):
                    continue
                x = float(v)
                require(
                    math.isfinite(x) or (math.isnan(x) and k.split("_")[-1] == "ts"),
                    f"{path.name}:{i} invalid {k}",
                )
                row[k] = x
            rows.append(row)
    require(rows, f"Empty table: {path}")
    return rows


def banks(folder, arm):
    if arm:
        lo, hi = [0.8, 0.8, 0.1, 0.1, -0.15, -0.15], [1.2, 1.2, 0.3, 0.3, 0.15, 0.15]
        name, seed, radius = "plants.csv", 550321, np.array([0.12, 0.08])
    else:
        lo, hi = [0.1] * 3 + [0.02] * 3 + [-0.25] * 3, [0.3] * 3 + [0.06] * 3 + [0.25] * 3
        name, seed, radius = "robustness_parameters_offline.csv", 20261706, np.full(3, 0.1)
    main = np.loadtxt(ROOT / folder.name / name, delimiter=",", skiprows=1)
    corners = 64 if arm else 32
    require(
        main.shape == (corners + 32, len(lo)) and len(np.unique(main, axis=0)) == len(main),
        f"{name}: invalid bank size or repeated plant",
    )
    require(np.all((main[:corners] == lo) | (main[:corners] == hi)), f"{name}: invalid vertices")
    match(main[corners:], np.random.default_rng(seed).uniform(lo, hi, (32, len(lo))), name)
    rng = np.random.default_rng(260102 if arm else 260101)
    theta = rng.uniform(lo, hi, (64, len(lo)))
    delta = rng.uniform(-radius, radius, (64, len(radius)))
    match(
        np.loadtxt(folder / "offsets.csv", delimiter=",", skiprows=1),
        np.c_[theta, delta],
        "offsets.csv",
    )
    return len(main)


def runs(path, arm):
    """Check individual decisions before aggregating costs and settling times."""
    grouped = defaultdict(list)
    q, r = (0.4, 0.35) if arm else (2.0, 0.2)
    for i, row in enumerate(read(path), 2):
        loc = f"{path.name}:{i}"
        key = (row["bank"], row["round"])
        if "mode" in row:
            key += (row["mode"], row["rule"])
        grouped[key].append(row)
        safe = (
            row["minDSM"] >= 0
            and row["clearance"] >= 0
            and row["minGap"] >= -1e-8
            and row["maxUtil"] <= 1
            and row["fails"] == 0
        )
        require(
            row["settled"] in (0, 1) and row["pass_all"] == int(row["settled"] and safe),
            loc + " incorrect pass flag",
        )
        if row["settled"]:
            require(0 <= row["ts"] <= (40 if arm else 45), loc + " invalid settling time")
        elif arm:
            require(math.isnan(row["ts"]), loc + " expected missing settling time")
        require(
            min(row[k] for k in ("maxUtil", "fails", "Iq", "TV", "flips", "rms_dv")) >= 0
            and row["J"] + 1e-9 >= q * row["Iq"],
            loc + " invalid cost or diagnostic",
        )
        if "Ir" in row:
            require(
                row["Ir"] >= 0 and row["meanB"] >= row["minGap"] - 1e-10, loc + " invalid integral"
            )
            require(
                math.isclose(row["J"], q * row["Iq"] + r * row["Ir"], rel_tol=1e-10),
                loc + " cost mismatch",
            )
    return grouped


def aggregate(rows, summary, n, loc, prefix=""):
    require(
        [r["case"] for r in rows] == list(range(n)), loc + " missing, unordered or repeated cases"
    )
    times = [r["ts"] for r in rows if r["settled"]]
    values = dict(ts=np.mean(times) if times else np.nan, passed=sum(r["pass_all"] for r in rows))
    for op, columns in [
        (sum, "settled fails flips"),
        (np.mean, "J TV rms_dv Iq Ir meanB"),
        (min, "minDSM minGap clearance chart"),
        (max, "maxUtil miss"),
    ]:
        for col in columns.split():
            if not prefix or col not in ("Iq", "Ir", "meanB", "chart", "miss"):
                values[col] = op([r[col] for r in rows])
    if not prefix:
        values["n"] = n
    match([summary[prefix + k] for k in values], list(values.values()), loc + " " + ",".join(values))


def train(folder, arm, mode):
    curve = read(folder / f"{mode}_curve.csv")
    checks = read(folder / f"{mode}_hamiltonian.csv")
    records = runs(folder / f"{mode}_runs.csv", arm)
    with np.load(folder / f"{mode}.npz", allow_pickle=False) as z:
        w, c = z["actor"], z["critic"]
        base_alpha = ARM_ALPHA if arm else UAV_ALPHA
        match(z["alpha"], base_alpha, mode)
        if arm:
            means = z["lateral"]
            require(means.shape == (5,) and np.isfinite(means).all(), "Invalid goal-policy record")
            require(abs(z["orientation"]) == 1, "Missing angle orientation")
            match(z["orientation"], np.sign(means.mean()), "Angle orientation from Goal QP")
            match(round(float(means.mean()), 3), 0.375, "Initial mean in Appendix C")
    n = len(curve) - 1
    shape = (84, 2) if arm else (88, 3)
    require(
        n == ROUNDS
        and len(checks) == n
        and w.shape == (n + 1, *shape)
        and c.shape == (n, 71 if arm else 87)
        and np.isfinite(c).all()
        and np.isfinite(w).all(),
        f"{mode}: inconsistent checkpoints",
    )
    initial = np.zeros(shape)
    if arm:
        # The actor includes its linear block. No separate feedback is added.
        initial[:2] = -0.65 * np.eye(2)
        require(
            curve[0]["train_settled"] == curve[0]["val_settled"] == 0,
            "Unexpected settling for the initial arm policy",
        )
        for bank in ("train", "val"):
            require(
                all(row[bank + "_passed"] == 5 for row in curve[1:]),
                f"{mode} failed arm case after initialization in {bank}",
            )
    else:
        require(all(row["train_passed"] == 5 for row in curve), mode + " failed training case")
    require(
        np.array_equal(w[0], initial) and len(records) == 2 * (n + 1),
        mode + " bad initialization or bank count",
    )
    for j, row in enumerate(curve):
        loc = f"{mode} round {j}"
        diff = w[j] - w[max(0, j - 1)]
        local = np.linalg.eigvals(w[j, :2].T).real.max() if arm else -1.2
        match(
            [row["round"], row["weight_norm"], row["linear_update"], row["local_max_real"]],
            [j, np.linalg.norm(w[j]), np.linalg.norm(diff[:2]) if arm else 0, local],
            loc,
        )
        for bank in ("train", "val"):
            aggregate(records[bank, j], row, 5, loc + " " + bank, bank + "_")
        if j == 0:
            require(row["critic_rms"] == row["hinge"] == "", loc + " unexpected critic")
            continue
        require(
            row["critic_rms"] >= 0
            and (row["hinge"] == "" if mode == "fixed" and j > 1 else row["hinge"] >= 0),
            loc + " invalid critic diagnostics",
        )
        require(np.any(diff) and (not arm or np.any(diff[:2])), loc + " unchanged actor or arm gain")
        h = checks[j - 1]
        alpha = base_alpha / math.sqrt(j) if arm else base_alpha
        match([h["round"], h["alpha"], h["ridge"]], [j, alpha, 1], loc)
        require(
            0 <= h["replay_error"] < 1e-8
            and 0 <= h["normal_error"] < 1e-8
            and 0 <= h["applied_step_rms"] <= h["applied_step_max"] + 1e-10
            and 0 <= h["early_applied_rms"] <= h["applied_step_max"] + 1e-10
            and h["applied_step_max"] <= h["nominal_step_max"] + 1e-8
            and all(
                0 <= h[k] <= 1 + 1e-10 for k in ("full_rank", "early_full_rank", "tangent_fraction")
            ),
            loc + " invalid update diagnostics",
        )
        if mode != "direct":
            # The ridge normal equations eliminate ||Z d||^2 in the predicted change.
            r, samples = (0.7, 2005) if arm else (0.4, 2255)
            pred = alpha * (1 - alpha / 2) * h["linear_slope"] - r * np.sum(diff**2) / (2 * samples)
            match(h["predicted_H"], pred, loc + " ridge identity")
            require(h["linear_slope"] < 0 and pred < 0, loc + " failed tangent descent")
    if mode == "fixed":
        match(c, np.broadcast_to(c[0], c.shape), "Frozen critic changed")
    else:
        require(
            np.all(np.any(np.diff(c, axis=0) != 0, axis=1)),
            mode + " identical successive critic fits",
        )
    return w, c, curve, checks


def trace(a, row, arm, loc):
    require(
        a.shape == ((2001, 11) if arm else (9001, 14)) and np.isfinite(a).all(),
        loc + " invalid trace",
    )
    t, e, dsm, storage, gap = a[:, :5].T
    y, g, v = np.split(a[:, 5:], 3, axis=1)
    target = [-2.2, 0] if arm else [4.2, 0, 1.5]
    match(t, np.linspace(0, 40 if arm else 45, len(t)), loc + " times")
    match(y[0], [2.2, 0] if arm else [-4.2, 0, 1.2], loc + " start")
    match(g[0], y[0], loc + " initial reference")
    match(np.linalg.norm(y - target, axis=1), e, loc + " position error")
    require(
        np.max(abs(v)) <= (0.8 if arm else 1.5) + 1e-8 and storage.min() >= -1e-9,
        loc + " invalid velocity or storage",
    )
    dv = np.diff(v, axis=0)
    flips = np.count_nonzero((v[1:, -1] * v[:-1, -1] < 0) & (abs(dv[:, -1]) > 0.2))
    match(
        [np.sqrt(np.mean(np.sum(dv**2, axis=1))), np.linalg.norm(dv, axis=1).sum(), flips],
        [row["rms_dv"], row["TV"], row["flips"]],
        loc + " velocity variation",
    )
    if arm:
        # Arm traces are decimated; minima over the internal grid can be lower.
        require(
            dsm.min() >= row["minDSM"] - 1e-9 and gap.min() >= row["minGap"] - 1e-9, loc + " minima"
        )
        match(np.hypot(g[:, 0], np.maximum(0, g[:, 1])).min(), row["chart"], loc + " chart")
        if row["settled"]:
            at = t >= row["ts"] - 1e-9
            require(
                e[at].max() < 0.04 and np.linalg.norm(g[at] - target, axis=1).max() < 0.04,
                loc + " arm settling",
            )
    else:
        # The vehicle trace contains the entire cost and margin grid.
        outside = np.flatnonzero(e >= 0.06)
        ts = t[outside[-1] + 1] if outside[-1] < len(t) - 1 else -1.0
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        match(
            [
                dsm.min(),
                gap.min(),
                trap(gap, t) / t[-1],
                trap(e**2, t),
                trap(np.sum(v**2, axis=1), t),
                ts,
            ],
            [row[k] for k in ("minDSM", "minGap", "meanB", "Iq", "Ir", "ts")],
            loc + " vehicle diagnostics",
        )


def replay(folder, arm, n, group, expected):
    records = runs(folder / f"{group}_runs.csv", arm)
    summaries = read(folder / f"{group}_summary.csv")
    rows = {(r["bank"], r["round"], r["mode"], r["rule"]): r for r in summaries}
    require(
        set(rows) == set(records) == expected and len(rows) == len(summaries),
        f"{group} missing, duplicated or unexpected replay groups",
    )
    with np.load(folder / f"{group}_traces.npz", allow_pickle=False) as z:
        names = set()
        for key, summary in rows.items():
            bank, j, mode, rule = key
            loc = f"{bank} {mode} {j:g} rule {rule:g}"
            aggregate(records[key], summary, 64 if bank == "offset" else n, loc)
            if bank == "main":
                name = f"{mode}_{j:g}_{rule:g}"
                names.add(name)
                trace(z[name], records[key][n - 32], arm, loc)
        require(names == set(z.files), group + " unexpected traces")
    return rows, records


def diagonal_audit(folder, runs):
    """Check 20--40 s endpoint statistics against the diagonal-policy replay."""
    audit = read(folder / "audit_diagonal.csv")
    require(len(audit) == len(runs), "Diagonal audit: missing plants")
    for i, (a, r) in enumerate(zip(audit, runs)):
        loc = f"Diagonal audit, case {i}"
        require(
            a["case"] == r["case"] == i
            and a["samples"] == 1001
            and 0 <= a["sole_tip"] <= a["samples"]
            and a["sole_tip"].is_integer(),
            loc + " bad sample count",
        )
        require(
            0 <= a["min_speed"] <= a["end_speed"] <= a["max_speed"]
            and 0 <= a["end_ratio"] <= a["max_ratio"]
            and a["max_abs_tip_slack"] >= 0,
            loc + " inconsistent extrema",
        )
        if a["sole_tip"] == a["samples"]:
            require(a["max_abs_tip_slack"] < 1e-8, loc + " inconsistent active count")
        if a["end_q_error"] >= 0.04 or a["end_g_error"] >= 0.04:
            require(r["settled"] == 0, loc + " inconsistent terminal errors")
        match(
            math.degrees(math.acos(np.clip(a["min_cos"], -1.0, 1.0))),
            a["max_angle_deg"],
            loc + " angle",
        )
        match(a["end_speed"], a["end_ratio"] * 0.65 * a["end_g_error"], loc + " terminal speed")
    # The representative trace includes position and applied command, but
    # not all states needed to reconstruct the tip constraint normal.
    with np.load(folder / "policy_traces.npz", allow_pickle=False) as z:
        trace = z["refit_0_2"]
        match(trace[0, 9:11], [-0.8, 0.0], "Goal QP initial velocity")
        match(z["refit_100_2"][0, 9:11], [-0.8, 0.8], "HJB initial velocity")
    tail = trace[trace[:, 0] >= 20.0]
    speed = np.linalg.norm(tail[:, 9:11], axis=1)
    gerr = np.linalg.norm(tail[:, 7:9] - [-2.2, 0.0], axis=1)
    sr = speed / (0.65 * gerr)
    match(
        [len(tail), sr.max(), speed.min(), speed.max(), speed[-1], sr[-1], tail[-1, 1], gerr[-1]],
        [
            audit[64][k]
            for k in (
                "samples",
                "max_ratio",
                "min_speed",
                "max_speed",
                "end_speed",
                "end_ratio",
                "end_q_error",
                "end_g_error",
            )
        ],
        "Diagonal audit, case 64: trajectory statistics",
    )
    print(
        f"  Round 0 (Goal): settled {sum(r['settled'] for r in runs):g}/{len(runs)}, "
        f"only tip DSM active on {sum(a['sole_tip'] for a in audit):g}/"
        f"{sum(a['samples'] for a in audit):g} samples at 20-40 s"
    )
    print(
        f"    Max angle {max(a['max_angle_deg'] for a in audit):.4f} deg, "
        f"max applied/nominal speed {max(a['max_ratio'] for a in audit):.4%}, "
        f"min terminal position error {min(a['end_q_error'] for a in audit):.4f} rad"
    )


def cylinder_trace(a, row, radius, dt, loc):
    """Recompute stored axis case 16 using the stated radius and sampling period."""
    require(
        a.shape == (1 + round(45 / dt), 14) and np.isfinite(a).all(), loc + " invalid passage trace"
    )
    t, error, dsm, storage, gap = a[:, :5].T
    pos, g, rho = np.split(a[:, 5:], 3, axis=1)
    target = np.array([4.2, 0.0, 1.5])
    match(t, dt * np.arange(len(t)), loc + " time grid")
    match(pos[0], [-4.2, 0.0, 1.2], loc + " initial position")
    match(g[0], pos[0], loc + " initial reference")
    match(error, np.linalg.norm(pos - target, axis=1), loc + " error")
    speed = np.linalg.norm(rho, axis=1)
    reached = np.flatnonzero(pos[:, 0] >= 0.0)
    outside = np.flatnonzero(error >= 0.06)
    local = -1.5 * np.tanh(1.2 * (g - target) / 1.5)
    slope = -0.4 * np.sum(local * rho, axis=1)
    cost = 2 * error**2 + 0.2 * speed**2
    sqerr = error**2
    stats = dict(
        Iq=dt * (sqerr[1:-1].sum() + 0.5 * (sqerr[0] + sqerr[-1])),
        J=dt * (cost[1:-1].sum() + 0.5 * (cost[0] + cost[-1])),
        ts=t[outside[-1] + 1] if outside[-1] < len(t) - 1 else -1.0,
        minDSM=dsm.min(),
        minGap=gap.min(),
        clearance=np.linalg.norm(pos[:, :2], axis=1).min() - radius,
        box=min(np.min(pos - [-5.0, -2.0, 0.6]), np.min([5.0, 2.0, 2.4] - pos)),
        lastError=error[-1],
        lastRho=speed[-1],
        tailMaxRho=speed[t >= 40].max(),
        maxAbsY=abs(pos[:, 1]).max(),
        maxAbsG=abs(g[:, 1]).max(),
        startRho2=rho[0, 1],
        crossing=t[reached[0]] if len(reached) else -1.0,
        maxSlope=slope.max(),
        positiveTime=dt * np.count_nonzero(slope[:-1] > 1e-5),
    )
    match([row[k] for k in stats], list(stats.values()), loc + " " + ",".join(stats))


def passage(folder, stem, radius, dt):
    """Check result flags independently of how many policies succeed."""
    plants = np.loadtxt(ROOT / "uav" / "robustness_parameters_offline.csv", delimiter=",", skiprows=1)
    plants[:, 7] = 0.0
    symmetric = len(np.unique(plants[:32], axis=0)) + len(plants[32:])
    require(symmetric == 48, stem + " invalid symmetric parameter bank")
    groups = {
        "axis": (symmetric, 0.0),
        "lower": (symmetric, -0.05),
        "upper": (symmetric, 0.05),
        "box": (len(plants), 0.0),
    }
    methods = ("Goal", "HJB")
    results = defaultdict(list)
    for r in read(folder / f"{stem}.csv"):
        group, method = r["group"], r["method"]
        loc = f"{stem} {group} {method} case {r['case']:g}"
        require(
            group in groups and method in methods and r["offset"] == groups[group][1],
            loc + " invalid experiment labels",
        )
        for k in ("ts", "crossing", "positiveTime"):
            x = r[k]
            require(
                (k != "positiveTime" and x == -1.0)
                or (0 <= x <= 45 and abs(x - round(x / dt) * dt) < 1e-9),
                loc + " invalid time " + k,
            )
        require(
            0 <= r["fails"] <= 1 + round(45 / dt)
            and r["fails"].is_integer()
            and min(r[k] for k in ("lastSpeed", "lastError", "lastRho", "J", "Iq", "maxUtil")) >= 0
            and 2 * r["Iq"] <= r["J"] + 1e-9
            and r["lastRho"] <= r["tailMaxRho"] + 1e-10
            and min(r["maxAbsG"], r["maxAbsY"]) >= abs(r["offset"]) - 1e-10,
            loc + " invalid diagnostics",
        )
        require(
            (r["ts"] >= 0) == (r["lastError"] < 0.06)
            and (r["ts"] < 0 or 0 <= r["crossing"] <= r["ts"]),
            loc + " inconsistent crossing or settling",
        )
        # stream.success includes position, speed, clearance, input and QP status.
        # DSM and storage gaps are reported separately, including any violations.
        success = (
            r["ts"] >= 0
            and r["lastSpeed"] < 0.025
            and r["clearance"] >= 0
            and r["box"] >= 0
            and r["maxUtil"] <= 1 + 1e-8
            and r["fails"] == 0
        )
        require(r["settled"] == int(success), loc + " incorrect success flag")
        results[group, method].append(r)
    for group, (count, _) in groups.items():
        for m in methods:
            require(
                [r["case"] for r in results[group, m]] == list(range(count)),
                f"{stem} {group} {m} missing or repeated cases",
            )
    with np.load(folder / f"{stem}_traces.npz", allow_pickle=False) as z:
        require(set(z.files) == set(methods), stem + " missing or extra traces")
        for m in methods:
            cylinder_trace(z[m], results["axis", m][16], radius, dt, stem + " " + m)
    # Goal feedback on the two reflected initial positions preserves scalar metrics.
    for low, high in zip(results["lower", "Goal"], results["upper", "Goal"]):
        keys = [k for k in low if k not in ("method", "group", "offset", "startRho2")]
        match(
            [low[k] for k in keys] + [low["startRho2"]],
            [high[k] for k in keys] + [-high["startRho2"]],
            f"{stem} reflected Goal runs, case {low['case']:g}",
        )
    print(
        f"  Cylinder R={radius:g} m, dt={dt*1000:g} ms | axis, lower, upper, box "
        f"({', '.join(str(n) for n,_ in groups.values())} cases)"
    )
    for m in methods:
        counts = [results[g, m] for g in groups]
        allruns = [r for cohort in counts for r in cohort]

        def by_group(test):
            return "/".join(str(sum(test(r) for r in cohort)) for cohort in counts)

        unsafe = sum(
            min(r["minDSM"], r["minGap"], r["clearance"], r["box"]) < -1e-8 or r["maxUtil"] > 1
            for r in allruns
        )
        print(
            f"    {m}: crossed {by_group(lambda r:r['crossing']>=0)}, "
            f"success {by_group(lambda r:r['settled']==1)}, "
            f"QP failure cases {by_group(lambda r:r['fails']>0)} "
            f"({sum(r['fails'] for r in allruns):g} samples), margin/input flags {unsafe}"
        )
    if radius == 1.0:
        qg, qh = [results["box", m] for m in methods]
        print(
            "    Table 1, centered (Goal -> HJB): "
            + ", ".join(
                f"{k} {np.mean([r[k] for r in qg]):.4f} -> {np.mean([r[k] for r in qh]):.4f}"
                for k in ("J", "Iq")
            )
            + f", HJB mean settling time {np.mean([r['ts'] for r in qh]):.4f} s"
            + f", positive potential slope {sum(r['maxSlope']>1e-5 for r in qh)}/64"
        )
        goal, hjb = [results["axis", m] for m in methods]
        print(
            f"    Axis Goal: max lateral motion {max(r['maxAbsY'] for r in goal):.4g} m, "
            f"min final error {min(r['lastError'] for r in goal):.4f} m, "
            f"max command norm after 40 s {max(r['tailMaxRho'] for r in goal):.4g} m/s"
        )
        command = [r["startRho2"] for r in hjb]
        span = (
            f"{min(command):.4g}"
            if min(command) == max(command)
            else f"{min(command):.4g} to {max(command):.4g}"
        )
        print(
            f"    Axis HJB: initial lateral command {span} m/s, "
            f"slope above 1e-5 in {sum(r['positiveTime']>0 for r in hjb)}/{len(hjb)} cases"
        )
        print(
            "    Axis means (Goal -> HJB): "
            + ", ".join(
                f"{k} {np.mean([r[k] for r in goal]):.4f} -> {np.mean([r[k] for r in hjb]):.4f}"
                for k in ("J", "Iq")
            )
        )


def verify(task):
    folder = ROOT / "study" / task
    arm = task == "arm"
    n = banks(folder, arm)
    modes = ["refit"] if arm else ["refit", "fixed", "model", "plain", "direct"]
    results = {m: train(folder, arm, m) for m in modes}
    actor, critic, curve, checks = results["refit"]
    if not arm:
        match(results["fixed"][0][:2], actor[:2], "First update with frozen critic")
        for m in ("direct", "model", "plain", "fixed"):
            for j in range(2 if m == "fixed" else 1):
                keys = [k for k in curve[j] if k.startswith(("train_", "val_"))]
                match(
                    [results[m][2][j][k] for k in keys],
                    [curve[j][k] for k in keys],
                    m + " shared initial data",
                )
        for mode in ("fixed", "direct"):
            match(results[mode][1][0], critic[0], mode + " initial critic")
    policy = {("main", j, "refit", 2) for j in MAIN}
    policy.update(("main", 100, "refit", k) for k in (0, 1))
    policy.update(("offset", j, "refit", 2) for j in (0, 100))
    policy.add(("fine", 100, "refit", 2))
    summaries, records = replay(folder, arm, n, "policy", policy)
    extra = {}
    if not arm:
        controls = {("main", 100, m, 2) for m in ("fixed", "plain", "model")}
        ablation, _ = replay(folder, arm, n, "controls", controls)
        baseline, _ = replay(folder, arm, n, "baseline", {("main", 100, "direct", 2)})
        extra = {**baseline, **ablation}
    val = [row["val_J"] for row in curve]
    training = [row["train_J"] for row in curve]
    print(f"{task.upper()} | {len(modes)} training runs, {len(policy)+len(extra)} replay groups")
    print(
        f"  Refit: training J lower on {sum(np.diff(training)<0)}/100 updates, validation J {val[0]:.4f} -> {val[-1]:.4f} ({sum(np.diff(val)<0)}/100 decreases), "
        f"measured H lower on {sum(h['measured_H']<0 for h in checks)}/100 updates"
    )
    for bank in ("main", "offset"):
        start, end = [(bank, j, "refit", 2) for j in (0, 100)]
        a, b = summaries[start], summaries[end]
        initial_ts = f"{a['ts']:.3f} s" if a["settled"] else "unsettled"
        final_ts = f"{b['ts']:.3f} s" if b["settled"] else "unsettled"
        wins = sum(y["J"] < x["J"] for x, y in zip(records[start], records[end]))
        print(
            f"  {bank:6s} J {a['J']:.4f} -> {b['J']:.4f} ({100*(1-b['J']/a['J']):.2f}% lower, "
            f"{wins}/{b['n']:g} improved), ts {initial_ts} -> {final_ts}, "
            f"passed {a['passed']:g}/{a['n']:g} -> {b['passed']:g}/{b['n']:g}"
        )
    fine = summaries["fine", 100, "refit", 2]
    final = summaries["main", 100, "refit", 2]
    print(
        f"  Main at 100: min DSM {final['minDSM']:.4g}, min gap {final['minGap']:.4g}, "
        f"max utilization {100*final['maxUtil']:.2f}%"
    )
    print(
        f"  Fine grid: J {fine['J']:.4f}, passed {fine['passed']:g}/{n}, "
        f"min DSM {fine['minDSM']:.4g}, min gap {fine['minGap']:.4g}"
    )
    if extra:
        print(
            "  Controls at 100 (J, passed): "
            + ", ".join(
                f"{m} {row['J']:.3f} ({row['passed']:g}/{n})"
                for (_, j, m, _), row in extra.items()
                if j == 100
            )
        )

    if arm:
        first = summaries["main", 1, "refit", 2]
        print(
            f"  Main at 1: J {first['J']:.4f}, passed {first['passed']:g}/{n}, "
            f"rounds 1 to 100 cost reduction {100*(1-final['J']/first['J']):.2f}%"
        )
        diagonal_audit(folder, records["main", 0, "refit", 2])
    else:
        passage(folder, "passage", 1.0, 0.005)
        passage(folder, "passage_narrow", 1.45, 0.005)
        passage(folder, "passage_narrow_fine", 1.45, 0.0025)


def verify_constraint_audits():
    """Check projection counts, recorded chart distances and infeasibility summaries."""
    root = ROOT / "study"
    rows = read(root / "constraint_audit.csv")
    require(len(rows) == 160, "Unexpected number of projection audits")
    for task, n, period, samples in (("uav", 64, .005, 9000), ("arm", 96, .02, 2000)):
        group = sorted((r for r in rows if r["task"] == task), key=lambda r: r["case"])
        match([r["case"] for r in group], list(range(n)), task + " projection cases")
        original = {
            r["case"]: r["chart"] for r in read(root / task / "policy_runs.csv")
            if (r["bank"], r["mode"], r["round"], r["rule"]) == ("main", "refit", 100, 2)
        }
        for r in group:
            loc = f"{task} projection case {r['case']:g}"
            match([r["dt"], r["samples"], r["threshold"], r["chart"]],
                  [period, samples, 1.e-6, original[r["case"]]], loc)
            for key in ("changed", "active"):
                require(0 <= r[key] <= samples and r[key].is_integer(), loc + " count")
            require((r["max_change"] > r["threshold"]) == (r["changed"] > 0), loc + " velocity")
        changed = sum(r["changed"] for r in group)
        print(f"{task}: changed projections {changed:g}/{samples*n} ({changed/(samples*n):.2%})")
        if task == "arm":
            print(f"arm: minimum angular cut distance {min(r['chart'] for r in group):.6f} rad")

    expected = {}
    for stem, dt in (("passage_narrow", .005), ("passage_narrow_fine", .0025)):
        for r in read(root / "uav" / (stem + ".csv")):
            if r["fails"]:
                require(r["method"] == "HJB", "Unexpected Goal QP failure")
                expected[dt, r["group"], r["case"]] = r
    audits = read(root / "feasibility_audit.csv")
    for r in audits:
        key = r["dt"], r["group"], r["case"]
        loc = f"Feasibility audit {key}"
        require(key in expected, loc + " duplicate or unknown trial")
        trial = expected.pop(key)
        match([r["fails"], r["offset"], r["reserve"]], [trial["fails"], trial["offset"], .01], loc)
        require(0 <= r["first_s"] <= r["last_s"] <= 45, loc + " times")
        require(0 < trial["minDSM"] <= r["minDSM"] <= r["maxDSM"] < r["reserve"], loc + " DSM")
        require(r["min_lower_bound"] > 1.e-10 and r["max_unguarded_rhs"] <= 1.e-9,
                loc + " dual bound or zero velocity")
    require(not expected, "Missing infeasibility audit")
    print(f"Guarded constraints infeasible at {sum(r['fails'] for r in audits):g} reported samples")


def check_direction_records():
    path = ROOT / 'study' / 'uav'
    records = {int(x['case']): x for x in read(path/'passage.csv')
               if x['group']=='box' and x['method']=='HJB'}
    with (path/'direction.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows)==64 and {int(x['case']) for x in rows}==set(records),
            'Incomplete records for the direction test')
    count = 0
    for row in rows:
        trial = records[int(row['case'])]
        np.testing.assert_allclose(float(row['J']),trial['J'],rtol=1e-8,atol=1e-6)
        if row['time']:
            require(0 <= float(row['time']) < 45 and float(row['slope']) > 1e-5
                    and float(row['min_slack_at_zero']) >= 0
                    and float(row['slope']) <= float(row['max_slope'])+1e-12,
                    'Invalid example in the direction test')
            count += 1
    print(f"Centered cylinder: {count}/64 positive slopes above 1e-5 with zero feasible.")


if __name__ == "__main__":
    for name in ("arm", "uav"):
        verify(name)
    verify_constraint_audits()
    check_direction_records()
    print("Study consistency checks passed.")
