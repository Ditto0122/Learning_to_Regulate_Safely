"""Reproduce the same-state directional test in Section 5.1."""
import csv
from concurrent.futures import ThreadPoolExecutor
import os
from audit import (root, vehicle, np, task, uav_w, cfg, GA, LA, TA, EPS,
                   LOW, HIGH, CAP, KAP, DEC, RA, GUARD, MAX_RATE, KG)

center = vehicle.Task('center', task.start, task.target, [[0., 0., 1.]], LOW, HIGH)


def witness(i):
    result, h, _ = vehicle.stream((uav_w, .01, 4), params=vehicle.THETAS[i],
                                  pos=task.start, task=center, kind=2, cfg=cfg)
    g, rho = h[:-1, 4:7], h[:-1, 36:39]
    grad = .4 * MAX_RATE * np.tanh(KG * (g - task.target) / MAX_RATE)
    slope = np.sum(grad*rho, axis=1)
    # K(s) = {v : A v >= b}. Test all rows at v=0 at the actual sample.
    for j in np.flatnonzero(slope > 1.e-5):
        _, b, _ = vehicle.reference_constraints(
            h[j, 11:36], GA, LA, TA, EPS, LOW, HIGH, center.obstacle, CAP,
            KAP, DEC, RA, True, GUARD)
        if np.max(b) <= 0:
            return i, result['J45'], slope.max(), h[j, 0], slope[j], -np.max(b)
    return i, result['J45'], slope.max(), None, None, None


if __name__ == '__main__':
    path = root / 'study' / 'uav'
    with open(path / 'passage.csv', newline='') as f:
        costs = {int(r['case']): float(r['J']) for r in csv.DictReader(f)
                 if r['group']=='box' and r['method']=='HJB'}
    with ThreadPoolExecutor(max_workers=int(os.environ.get('PI_WORKERS', '3'))) as pool:
        rows = list(pool.map(witness, range(64)))
    np.testing.assert_allclose([x[1] for x in rows], [costs[i] for i in range(64)],
                               rtol=1e-8, atol=1e-6)
    good = [r for r in rows if r[3] is not None]
    print(len(good), 'of 64 have a positive slope > 1e-5 with zero velocity feasible.')
    print('Minimum slack among witnesses:', min(r[-1] for r in good))
    with open(path / 'direction.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['case','J','max_slope','time','slope','min_slack_at_zero'])
        wr.writerows(rows)
