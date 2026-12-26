"""Recompute all table means, settlement counts, and the fixed-weight comparisons."""
from pathlib import Path
import csv
from statistics import mean

root = Path(__file__).resolve().parent / "study"


def read(name):
    with (root/name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def group(task, index, rule=2):
    rows = read(task + "/policy_runs.csv")
    res = [r for r in rows if (r["bank"],r["mode"],r["round"],r["rule"])==
           ("main","refit",str(index),str(rule))]
    if len(set(r["case"] for r in res)) != len(res):
        raise ValueError("Duplicate model")
    return sorted(res, key=lambda r:int(r["case"]))


def avg(a, key="J"):
    return mean(float(r[key]) for r in a)


def success(a):
    return [r for r in a if int(r["settled"])]


def report():
    centered = [r for r in read("uav/passage.csv") if r["group"]=="box"]
    print("Table 1: task, rule, settled, mean cost, mean time among settled trials")
    for task in ("uav","centered","arm"):
        for j,method in [(0,"Goal"),(100,"HJB")]:
            a = [r for r in centered if r["method"]==method] if task=="centered" else group(task,j)
            b = success(a)
            ts = f"{avg(b,'ts'):.2f}" if b else "--"
            print(task, "Goal-directed" if method=="Goal" else "HJB-trained", f"{len(b)}/{len(a)}", f"{avg(a):.2f}", ts)
    axis = [r for r in read("uav/passage.csv") if r["group"]=="axis"]
    goal = [r for r in axis if r["method"]=="Goal"]
    learned = [r for r in axis if r["method"]=="HJB"]
    print("Section 5.1, zero lateral bias:",len(success(goal)),len(success(learned)),"settled of",len(goal))
    print("Maximum goal-directed reference speed in the last 5 s:",max(float(r["tailMaxRho"]) for r in goal))
    print("Table 2: task, rule, mean storage gap x1000, mean cost, settled")
    for task in ("uav","arm"):
        a = [group(task,100,k) for k in (0,1,2)]
        for label,d in zip(("No reset","Latest","Joint"),a):
            print(task, label, f"{1000*avg(d,'meanB'):.3f}",f"{avg(d):.2f}", f"{len(success(d))}/{len(d)}")
        print("No reset to joint, cost reduction:", f"{1-avg(a[2])/avg(a[0]):.1%}")
        print("Joint peak utilization:", f"{max(float(x['maxUtil']) for x in a[2]):.2%}")
        print("Joint min DSM:", min(float(x["minDSM"]) for x in a[2]))
    x,y = group("uav",0),group("uav",100)
    print(f"Vehicle reference effort {avg(x,'Ir'):.2f} to {avg(y,'Ir'):.2f}, cost reduction {1-avg(y)/avg(x):.2%}")
    print("Vehicle pairs with lower cost:",sum(float(u["J"])>float(v["J"]) for u,v in zip(x,y)))


if __name__=="__main__":
    report()
