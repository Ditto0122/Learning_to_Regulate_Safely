"""Regenerate archived records, replay the controllers and check the tables."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="use the supplied coefficients and training records",
    )
    args = parser.parse_args()
    for task in ("uav", "arm"):
        if not args.replay_only:
            run("train_set.py", task)
        run("study_replay.py", task)
    run("arm/audit_diagonal.py")
    run("passage.py")
    run("passage.py", "1.45", "_narrow", "0.005")
    run("passage.py", "1.45", "_narrow_fine", "0.0025")
    run("audit.py")
    run("check_direction.py")
    run("plot.py")
    run("verify.py")
