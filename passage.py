"""Head-on cylinder test using frozen governors in a shared safety QP."""

from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import csv, os, sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "uav"))
from stream import MAIN, TASK, THETAS, Task, stream, np

OUT = ROOT / "study" / "uav"
radius = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
suffix = sys.argv[2] if len(sys.argv) > 2 else ""
step = float(sys.argv[3]) if len(sys.argv) > 3 else 0.005
cfg = replace(MAIN, dt=step, nsub=3 if step == 0.005 else 2)
cylinder = Task("center", TASK.start, TASK.target, [[0.0, 0.0, radius]], TASK.low, TASK.high)
with np.load(OUT / "refit.npz") as archive:
    actors = archive["actor"][[0, 100]]
params = THETAS.copy()
params[:, 7] = 0.0
symmetric = np.vstack((np.unique(params[:32], axis=0), params[32:]))
assert symmetric.shape == (48, 9)


def trial(args):
    group, i, theta, offset, method = args
    j = int(method == "HJB")
    start = TASK.start + np.array([0.0, offset, 0.0])
    r, h, _ = stream((actors[j], 0.01, 4), params=theta, pos=start, task=cylinder, kind=2, cfg=cfg)
    g, v, t = h[:, 4:7], h[:, 36:39], h[:, 0]
    error = np.linalg.norm(h[:, 1:4] - TASK.target, axis=1)
    local = -1.5 * np.tanh(1.2 * (g - TASK.target) / 1.5)
    slope = -0.4 * np.sum(local * v, axis=1)
    vel = np.linalg.norm(v, axis=1)
    reached = np.flatnonzero(h[:, 1] >= 0.0)
    row = dict(
        group=group,
        case=i,
        offset=offset,
        method=method,
        J=r["J45"],
        Iq=r["Iq"],
        ts=r["ts"],
        settled=int(r["success"]),
        minDSM=r["min_dsm"],
        minGap=r["min_gap"],
        clearance=r["clearance"],
        box=r["box"],
        maxUtil=r["max_util"],
        fails=r["qp_fail"],
        lastError=error[-1],
        lastSpeed=r["final_speed"],
        lastRho=vel[-1],
        tailMaxRho=vel[t >= 40].max(),
        maxAbsY=np.abs(h[:, 2]).max(),
        maxAbsG=np.abs(g[:, 1]).max(),
        startRho2=v[0, 1],
        crossing=t[reached[0]] if len(reached) else -1.0,
        maxSlope=slope.max(),
        positiveTime=cfg.dt * np.count_nonzero(slope[:-1] > 1.0e-5),
    )
    if (
        min(row["clearance"], row["box"], row["minDSM"], row["minGap"]) < -1.0e-8
        or row["fails"]
        or row["maxUtil"] > 1
    ):
        print("CHECK", group, i, method, row["minDSM"], row["fails"], row["maxUtil"], flush=True)
    trace = None
    if i == 16 and group == "axis":
        trace = np.column_stack([t, error, h[:, 8], h[:, 7], h[:, 7] - h[:, 44], h[:, 1:4], g, v])
    return row, trace


if __name__ == "__main__":
    groups = [
        ("axis", symmetric, 0.0),
        ("lower", symmetric, -0.05),
        ("upper", symmetric, 0.05),
        ("box", THETAS, 0.0),
    ]
    records, lines = [], {}
    with ThreadPoolExecutor(max_workers=int(os.environ.get("PI_WORKERS", 4))) as pool:
        for group, a, offset in groups:
            for method in ["Goal", "HJB"]:
                runs = []
                for r, trace in pool.map(
                    trial, [(group, i, p, offset, method) for i, p in enumerate(a)]
                ):
                    runs.append(r)
                    if trace is not None:
                        lines[method] = trace
                records.extend(runs)
                times = [r["ts"] for r in runs if r["settled"]]
                print(
                    group,
                    method,
                    len(times),
                    len(a),
                    "ts",
                    np.mean(times) if times else "-",
                    "J",
                    np.mean([x["J"] for x in runs]),
                    "err min",
                    min(x["lastError"] for x in runs),
                    "speed max",
                    max(x["tailMaxRho"] for x in runs),
                    "slope",
                    max(x["maxSlope"] for x in runs),
                    "minDSM",
                    min(x["minDSM"] for x in runs),
                    flush=True,
                )
    with (OUT / f"passage{suffix}.csv").open("w", newline="") as file:
        wr = csv.DictWriter(file, fieldnames=records[0].keys())
        wr.writeheader()
        wr.writerows(records)
    np.savez_compressed(OUT / f"passage{suffix}_traces.npz", **lines)
