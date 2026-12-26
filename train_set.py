"""Run independent fits. One current-policy batch per iteration."""

import sys
from learn import train, pool, ARM

if __name__ == "__main__":
    modes = sys.argv[2:] or (["refit"] if ARM else ["refit", "fixed", "plain", "model", "direct"])
    for mode in modes:
        train(100, 0.04 if ARM else 0.003, mode)
    pool.shutdown()
