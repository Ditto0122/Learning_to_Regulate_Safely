# Numerical study of safe output regulation

The repository contains the two simulated plants, the integral actor–critic implementation, benchmark parameter sets, all fitted coefficients and individual trial results. Paths below are relative to this directory.

## Policies in the manuscript

Both policies in Table 1 use the same safety projection. Raw record identifiers Goal and HJB mean the goal-directed and HJB-trained nominal laws, respectively. Figure 2(b) shows the additional symmetric case with zero lateral bias. The 64 centered trials in Table 1 keep the original biases. The 48 distinct zero-bias cases in Section 5.1 use group=axis in study/uav/passage.csv.

The exact feature maps for Appendix C are implemented in uav/engine.py, uav/train.py, uav/stream.py and arm/model.py. The fitted arrays include the actor at index 0 and after 100 updates.

## Reproduction

The reference environment used Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, Numba 0.61.0 and Matplotlib 3.10.0. The verification script checks the archived records using NumPy. The table script computes the reported means and counts directly from individual trial records using the Python standard library.

```
python -B verify.py
python -B tables.py
```

Use a fresh clone for simulations. The following commands replace generated files under study/. The first replays stored weights and regenerates the figures. The second also refits all policies and takes longer.

```
python -B reproduce.py --replay-only
python -B reproduce.py
```

The simulator compiles numerical kernels on first use. PI_WORKERS controls the trajectory worker count (default 3). Floating-point differences across libraries can affect fits near active constraints. Reproduction uses the archived benchmark arrays in arm/plants.csv and uav/robustness_parameters_offline.csv. Section 5 describes the benchmark draws and centered-cylinder tests. The NumPy seeds were 20261706 for the vehicle and 550321 for the arm. The two arm vertices with all parameters at their lower or upper bounds were also used in controller design.

To refit and replay only the manipulator, use the following commands. For the vehicle, replace arm with uav in the first two lines and regenerate the centered-cylinder tests listed below before running audit.py. The final commands read results for both plants.

```
python -B train_set.py arm
python -B study_replay.py arm
python -B audit.py
python -B check_direction.py
python -B plot.py
python -B verify.py
```

## Files corresponding to the manuscript

| File under study/arm or study/uav | Content |
| --- | --- |
| refit.npz | Proposed actor and integral critic. Index 0 gives the goal-directed QP for both plants. Index 100 gives HJB. Critic index j evaluates actor j. |
| policy_summary.csv and policy_runs.csv | Two cylinders and the manipulator in Table 1. Select bank=main, rule=2, mode=refit and actor indices 0 and 100 for both plants. Use the three storage rules with refit at index 100 for Table 2. |
| uav/passage.csv and uav/passage_traces.npz | Centered cylinder in Table 1 (group=box) and Fig. 2(b) (group=axis, case 16). Method Goal is the goal-directed QP. |
| uav/passage_narrow.csv and uav/passage_narrow_fine.csv | Centered radius 1.45 m at control intervals 5 and 2.5 ms. |
| arm/audit_diagonal.csv | Active rows and velocity ratios in the goal-directed arm QP test from 20 to 40 s. |
| uav/controls_summary.csv and uav/controls_runs.csv | Additional comparisons including the differential critic (model). |
| uav/baseline_summary.csv and uav/baseline_runs.csv | Additional direct velocity increment fit (direct). |
| policy_traces.npz | Figures 2(a) and 3. Keys contain mode, actor index and storage rule. |
| offsets.csv | Parameters followed by initial deviations for the 64 additional cases per plant. |

The first interior draw is case 32 for the vehicle and 64 for the manipulator, with zero-based indexing. Each trace records time, output error norm, raw minimum DSM, S, S minus true storage, output vector, reference vector and velocity vector. The output dimension is three for the vehicle and two for the arm. The arm records these traces every 20 ms. The reported manipulator constraint extrema use full RK4 step nodes at 1.25 ms, or 0.625 ms on the finer grid. The vehicle uses control samples at 5 ms, or 2.5 ms on the finer grid. Under study/figures, uav.pdf and arm.pdf correspond to the paper. Additional plots show the time histories in control.pdf and training and validation costs in learning.pdf.

Storage rule 2 intersects the accumulated and latest enclosures, 1 uses the latest alone, and 0 omits resets of S. All maintain the measurement record. J is the truncated cost, Iq the integrated squared output error and Ir the integrated squared reference velocity. Mean settling times use settled cases. Mean costs use all cases. The fine grid changes the vehicle hold period and the arm integration step. The physical constraints and raw DSM are checked on the grid. Positive raw DSM does not imply preservation of the full design reserve or guarantee intersample safety.

## Centered-cylinder test

Use `python -B passage.py` to regenerate the radius 1 m trials. Use `python -B passage.py 1.45 _narrow 0.005` and `python -B passage.py 1.45 _narrow_fine 0.0025` to regenerate the two narrower-passage records. The group box keeps all 64 two-cylinder test plants at their original initial positions. In axis, setting the lateral bias to zero and removing duplicate vertices leaves 48 plants. The lower and upper groups shift the same starts laterally by -0.05 and +0.05 m. The actor remains frozen. The safety filter uses the new geometry.

At radius 1 m, all 64 box trials settle with HJB and none with the goal-directed QP. In 59 of the 64 HJB trials the local goal potential has a positive directional derivative above 1e-5 at a sampled state admitting zero velocity. Run `python -B check_direction.py` to replay the 64 HJB trials and rebuild study/uav/direction.csv. Each nonempty time entry identifies a sample with positive slope above 1e-5 and lists the minimum slack of all QP inequalities at zero velocity. Times exclude the terminal instant. For radius 1.45 m at 5 ms, 33 of the 64 HJB trials settle, and the QP fails at two samples in one unsettled trial. At 2.5 ms, 30 of the 64 settle. Five additional runs with zero lateral bias in the axis, lower and upper groups have failed solves on this finer grid. The simulation holds the reference when no solution is returned and flags the trial. The file verify.py reports these failures separately. A crossing of the center plane does not imply settling.

Run `python -B arm/audit_diagonal.py` for the manipulator active-constraint check. All 96,096 samples in the indicated interval have only the tip DSM row active at tolerance 1e-8.

## Projection and feasibility checks

Run `python -B audit.py` to regenerate both checks from the archived policies, trial parameters and passage records. Both modes of reproduce.py include this step.

* `study/constraint_audit.csv` records each joint-update HJB trial in the two-cylinder and manipulator tests. At each original sample the same nominal velocity is reprojected with only the actuator DSM rows removed. The result is used for comparison only. Samples are spaced by 5 ms for the vehicle and 20 ms for the manipulator, excluding the terminal instant. The field changed counts Euclidean velocity differences above 1e-6 in m/s or rad/s. Pool these counts and divide by the total sample count for each task. The active column counts samples with any actuator row at absolute slack below 1e-7. These criteria can give different counts. For the arm, chart gives the smallest distance in rad to the angular branch cut across the entire recorded trajectory, including the terminal state. The vehicle uses zero in this unused field.
* `study/feasibility_audit.csv` records one row for each radius 1.45 m trial with a failed QP. The full constraints are reconstructed at every failure, written as A v >= b, and checked by minimizing the maximum row violation. Nonnegative dual weights are normalized to sum to one. For these weights, a lower bound on this violation is the weighted mean of b minus the sum of the absolute weighted column means of A times their velocity limits. A positive min_lower_bound certifies infeasibility at every reported failure of the trial. The minDSM and maxDSM columns apply to these samples only. The final column gives the largest right-hand side after setting the reserve to zero. Its nonpositive value shows that zero velocity then satisfies every row at those samples.

## Implementation

The full state and measurement record enter both feature maps. Each iteration uses the current projected policy, five training trajectories on one fixed plant and a summed Euclidean ridge penalty of one. The terminal feature vector is retained in the integral residual, including for trajectories that do not settle by the horizon.

For the manipulator, the actor is the full 84 by 2 weight matrix applied to the features. The first two rows start at −0.65 times the identity and the other rows at zero. All entries are trainable. The linear part is evaluated at every RK4 stage and the nonlinear part every 20 ms. The sign of the mean second reference angle in the initial five trajectories orients the angular coordinate once before fitting. The entries lateral and orientation in refit.npz store the five means and the resulting sign. There are 401 samples per trajectory. With j starting at zero, the update step is 0.04/sqrt(j+1).

The vehicle starts with its componentwise goal feedback and an 88 by 3 zero matrix for the correction. Its step is 0.003. The direct variant regresses the change to the feasible greedy velocity. The differential variant uses the true training drift to form the policy evaluation residual. Only the simulator, retrospective audit and this differential benchmark need the plant parameters. The other governors are implemented from measured quantities.

The file learn.py implements the fit and the projected velocity check. The two iterate.py modules construct integral or differential rows. The arm uses sim.py and qstage.py. The vehicle uses stream.py and the dynamics in src/. The parameter blocks are ordered by drag, quadratic drag and bias on the vehicle and by stiffness, damping and load on the arm. Vehicle starts are absolute positions internally and arm starts are offsets.

## Additional data

The repository also contains diagnostic comparisons outside Tables 1–2. The extra vehicle comparisons use a critic held at its initial fit (fixed), zero envelope weight (plain), a differential evaluation (model) and a direct velocity fit (direct).

Each mode has a curve file, training and validation runs, coefficient arrays and a Hamiltonian check file. Round j in a curve reports the policy after j updates. For j greater than zero the fitted residual on that row concerns the preceding batch. The Hamiltonian check compares the same sampled states after a fresh projection. For direct, the unprojected prediction is computed for the direct regression, so the affine face identity in Section 4.4 applies only to the other updates. These intermediate measurements do not certify closed-loop performance.
