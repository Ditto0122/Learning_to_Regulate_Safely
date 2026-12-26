"""Paired tests. Runs with different feedback gains start with cleared records."""

from dataclasses import replace
from learn import TASK, ARM, it, pool, OUT, ROOT, metric, np, summarize, write, sys

if ARM:
    import sim


def bank(name):
    t = np.loadtxt(ROOT / "arm/plants.csv", delimiter=",", skiprows=1) if ARM else it.THETAS
    o = np.zeros(2) if ARM else it.TASK.start
    if name != "offset":
        return [(p, o) for p in t]
    rng = np.random.default_rng(260102 if ARM else 260101)
    lo, hi, r = (
        (sim.LOW, sim.HIGH, np.array([0.12, 0.08]))
        if ARM
        else (it.MAIN.theta_low, it.MAIN.theta_high, np.ones(3) * 0.1)
    )
    params = rng.uniform(lo, hi, (64, len(lo)))
    dev = rng.uniform(-r, r, (64, len(r)))
    np.savetxt(
        OUT / "offsets.csv",
        np.c_[params, dev],
        delimiter=",",
        header=",".join(
            [f"theta{i+1}" for i in range(len(lo))] + [f"delta{i+1}" for i in range(len(r))]
        ),
        comments="",
    )
    return list(zip(params, dev + o))


def testset(group):
    tests = []
    if group == "policy":
        for j in (0, 1, 10, 21, 50, 100):
            tests.append(("main", "refit", j, 2))
        tests.extend([("main", "refit", 100, i) for i in [0, 1]])
        tests.extend([("offset", "refit", j, 2) for j in [0, 100]])
        tests.append(("fine", "refit", 100, 2))

    if group == "direct":
        tests.append(("main", "direct", 100, 2))
    if group == "controls":
        for name in ("fixed","plain","model"):
            tests.append(("main", name, 100, 2))
    if group == "direct":
        group = "baseline"
    allrows = []
    summaries = []
    traces = {}
    for key, mode, j, rule in tests:
        cases = bank(key)
        with np.load(OUT / (mode + ".npz")) as data:
            if ARM:
                sim.ORIENTATION = float(data["orientation"])
            if j >= len(data["actor"]):
                print(
                    mode, "not evaluated after training failure", len(data["actor"]) - 1, flush=True
                )
                continue
            p = data["actor"][j]

        def run(item):
            i, (param, pos) = item
            if ARM:
                sample = it.trial(
                    p, truth=param, offset=pos, rule=rule, sub=32 if key == "fine" else 16
                )
                h, x, _, r = sample
                ts = h[:, 0]
                error = h[:, 1]
                y = x[:, :2]
                g = x[:, 12:14]
                v = h[:, 10:12]
                S = x[:, 14]
                dsm = h[:, 8]
                B = h[:, 7]
                gap = r["meanGap"]
                chart = np.hypot(g[:, 0], np.maximum(0.0, sim.ORIENTATION*g[:, 1])).min()
                ir = r["Ir"]
                maxV = r["violation"]
            else:
                cfg = replace(it.MAIN, dt=0.0025, nsub=2) if key == "fine" else it.MAIN
                sample = it.stream((p, 0.01, 4), params=param, pos=pos, cfg=cfg, kind=rule)
                r, h, _ = sample
                ts = h[:, 0]
                y = h[:, 1:4]
                g = h[:, 4:7]
                v = h[:, 36:39]
                S = h[:, 7]
                dsm = h[:, 8]
                B = S - h[:, 44]
                error = np.linalg.norm(y - it.TASK.target, axis=1)
                gap = r["meanB"]
                chart = 0.0
                ir = np.trapezoid(np.sum(v**2, axis=1), ts)
                maxV = r["miss"]
            if key == "main" and i == (64 if ARM else 32):
                name = f"{mode}_{j}_{rule}"
                traces[name] = np.column_stack([ts, error, dsm, S, B, y, g, v])
            return dict(case=i, **metric(sample), meanB=gap, Ir=ir, chart=chart, miss=maxV)

        rows = list(pool.map(run, enumerate(cases)))
        tags = dict(bank=key, mode=mode, round=j, rule=rule)
        allrows.extend(dict(**tags, **r) for r in rows)
        val = summarize(rows)
        val.update({k: np.mean([r[k] for r in rows]) for k in ("meanB", "Ir", "Iq")})
        val.update(chart=min(r["chart"] for r in rows), miss=max(r["miss"] for r in rows))
        summaries.append(dict(**tags, n=len(rows), **val))
        print(
            TASK,
            key,
            mode,
            j,
            rule,
            *(round(val[k], 7) for k in ("J", "ts", "passed", "minDSM", "meanB", "maxUtil", "Iq")),
            flush=True,
        )
        write(group + "_runs.csv", allrows)
        write(group + "_summary.csv", summaries)
        np.savez_compressed(OUT / (group + "_traces.npz"), **traces)


if __name__ == "__main__":
    for group in sys.argv[2:] or (["policy"] if ARM else ["policy", "controls", "direct"]):
        testset(group)
    pool.shutdown()
