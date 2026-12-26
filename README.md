# Learning to Regulate Safely under Actuator Saturation
**A CBF-Constrained HJB Approach to Optimal Reference Governors**

This repository contains the simulations, trained policies, and numerical results for the paper. The experiments compare a goal-directed reference governor with a governor trained by integral reinforcement learning. Both use the same control barrier function (CBF) constraints. The two systems are an aerial vehicle navigating around cylindrical obstacles and a two-link robotic manipulator.

## Check the results

Run the commands from the repository root. To recompute both tables from the individual trial records, only Python is needed.

```sh
git clone https://github.com/Ditto0122/Learning_to_Regulate_Safely.git
cd Learning_to_Regulate_Safely
python -B tables.py
```

The reference environment used Python 3.13.5. For the consistency checks, plotting, and simulation, install the pinned packages in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -B verify.py
```

The last line of a successful check is `Study consistency checks passed.` The checks also report infeasible projections in a separate stress test with one centered cylinder of radius 1.45 m. The centered-cylinder comparison in Table 1 uses a radius of 1 m.

## Locate the data

| Paper result | Files |
| --- | --- |
| Table 1, two cylinders and manipulator | [Vehicle trials](study/uav/policy_runs.csv) and [manipulator trials](study/arm/policy_runs.csv) |
| Table 1, centered cylinder | [Passage trials](study/uav/passage.csv), group `box` |
| Table 2, storage bounds | [Vehicle summary](study/uav/policy_summary.csv) and [manipulator summary](study/arm/policy_summary.csv), round 100 with three storage rules |
| Figure 2, vehicle | [Figure](study/figures/uav.pdf), [two-cylinder traces](study/uav/policy_traces.npz), [centered-cylinder traces](study/uav/passage_traces.npz) |
| Figure 3, manipulator | [Figure](study/figures/arm.pdf) and [traces](study/arm/policy_traces.npz) |
| Learned coefficients | [Vehicle](study/uav/refit.npz) and [manipulator](study/arm/refit.npz) |
| Benchmark parameters | [Vehicle](uav/robustness_parameters_offline.csv) and [manipulator](arm/plants.csv) |

In the main comparisons, actor index 0 is the goal-directed policy and index 100 is the HJB-trained policy. The CSV files report individual trial outcomes. The trajectory files contain selected time histories. [Reproduction notes](REPRODUCTION.md) describe the indexing, feature maps, sampling intervals, diagnostics, and additional comparisons.

## Reproduce the simulations

Use a fresh clone for each run. These commands overwrite generated files under `study/`. The first simulation compiles numerical kernels with Numba. Set `PI_WORKERS` to adjust the number of trajectory workers (default 3).

| Task | Command |
| --- | --- |
| Regenerate plots from stored data | `python -B plot.py` |
| Replay the supplied policies, regenerate plots, and verify the results | `python -B reproduce.py --replay-only` |
| Refit the policies, run the simulations, regenerate plots, and verify the results | `python -B reproduce.py` |

[SHA256SUMS](SHA256SUMS) lists the checksums of the original code, parameters, and numerical outputs. On systems with GNU coreutils, run `sha256sum -c SHA256SUMS` before regenerating any files.
