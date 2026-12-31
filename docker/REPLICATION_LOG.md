---
venue: TRO
year: 2026
repo: utiasASRL__space_time_continuum
url: https://github.com/utiasASRL/space_time_continuum
commit: fdea7c3
paper: A Stochastic Framework for Continuous-Time State Estimation of Continuum Robots
languages: C++, Python
ros: none (optional ROS 2 interface, not built)
upstream_docker: none (only ci/Dockerfile.colab, for wheel tests)
replication_files: Dockerfile, docker/README.md, docker/demo.py, docker/evaluate.py, docker/dense_check.py, docker/paper_tables.json
base_image: debian:trixie-slim
gpu_required: "no"
data: bundled (20 MB, 3 simulated and 4 experimental recordings)
demo: runs the authors' run_all.sh with both factor types, recomputes Tables V and VI and Figs. 12 and 14 with own code and compares with the paper
run_command: docker build -t stcontinuum:demo . && docker run --rm --init stcontinuum:demo
result: partial
result_detail: "all 186 cells of Tables V and VI equal the paper at the printed precision; Figs. 12 and 14 match; missed: 2.2 ms per time step on our older CPU (paper < 2 ms) and runtime exponent in N of 1.87 (limits 2 to 3.5)"
fixes: C language enabled at configure time for Debian's VTK (MPI::MPI_C target); MarchNative=OFF for GTSAM, library and runner; ROS 2 off
image_size: 559 MB
build_minutes: 18
work_minutes: 68
date: "2026-12-30"
---

## Summary

The repository regenerates the paper's accuracy results exactly: with the shipped settings, **all 186 numbers of Tables V and VI equal the printed ones at the printed precision**. The Fig. 14 errors also match, and the Fig. 12 statements hold. An evaluator and a dense solver that we wrote ourselves agree with the authors' code.

The result is `partial` only because of the runtime part of the criterion written before the first run:

- The solve time per time step is 2.2 ms on our 2017 desktop CPU. The paper says < 2 ms, on a much faster laptop.
- The runtime does not grow cubically with N in the range of Fig. 13: we measure an exponent of 1.87. The points of the paper's own figure give about 1.5.

## Repository

`spacetime/` is a C++20 factor-graph library on GTSAM 4.3.0. `papers/a-stochastic-framework-.../` holds the data, configurations, a runner and scripts for this paper. `scripts/compare_to_paper.py` needs the authors' private paper repository (line 20), so we compared with the tables of arXiv 2510.01381v2.

The library offers two forms of the space factor: `wnoa` (Eq. 20, the default) and `legacy` (an extra strain-velocity term).

## Steps

1. **Criterion** (`criterion.txt`, before any build or run; no amendments). A cell is tight within 5 % (floors 0.0015 rad, 0.01 % or mm). A table matches with at least 90 % tight cells and none off by more than 25 %. The default form was the primary run and `legacy` a declared secondary run. Figs. 12, 13 and 14 had their own limits, including < 1 s and < 2 ms per time step.
2. **Build.** GTSAM took about 14 min with 2 jobs. The first configuration of spacetime then failed: `The link interface of target "VTK::mpi" contains: MPI::MPI_C but the target was not found`. Debian's VTK 9.3 needs the C language, and the project enables only C++. Fixed from outside with `CMAKE_PROJECT_INCLUDE`.
3. **Runs.** `run_all.sh` unmodified (74 s), again with `legacy`, `run_runtime.sh` (64 runs, 5 min), and `run_all.sh` with tighter stopping rules.
4. **Independent checks**, below.
5. **Unit tests.** We compiled the estimator tests only (WNOA, quasi-static, interpolation, covariance, pose, gyro, locks): 272 of 272 pass in a Release build. The visualizer, interface, ROS 2 and Python tests were not built.

## Result

| Item | Paper | Ours (default `wnoa`) | Criterion |
|---|---|---|---|
| Table V, 51 cells | - | 51 equal at printed precision | pass |
| Table VI, 135 cells | - | 135 equal at printed precision | pass |
| e.g. Fast Contact fused: tip %, body %, NEES | 1.169, 5.347, 4.615 | 1.169, 5.347, 4.615 | pass |
| Fig. 14 quasi-static, tip RMSE | 2.05 %, 0.044 rad | 2.048 %, 0.0444 rad | pass |
| Fig. 14 proposed, tip RMSE | 1.26 %, 0.035 rad | 1.261 %, 0.0353 rad | pass |
| Fig. 12, coverage at nominal 50 / 99 % | conservative near the mean, dip in the tail, worse with gyro | pose 63.7 / 94.9, gyro 68.5 / 93.8, fused 61.3 / 93.1 | pass |
| 10 s trial, N = 5, fused, mean only | 0.26-0.30 s, "well under 1 s" | 0.66 s (median of 10, load 1.0-1.5) | pass |
| Time per time step | < 2 ms | 2.21 ms (final demo run: 2.48 ms at load 2) | **miss** |
| Fig. 13, linear in K | yes | smallest R² 0.996 | pass |
| Fig. 13, exponent in N (17 to 33, K = 401) | "cubic" | 1.87 | **miss** (limits 2 to 3.5) |

Timings: i7-7700T, 2 CPUs per container, shared machine. The paper used an i7-13850HX, so the 2 ms miss says little about the method. The paper's Fig. 13 shows about 0.71 s (N = 17) and 1.99 s (N = 33) per iteration at K = 401 (read from the plot). That is an exponent of about 1.5, so the figure itself does not show cubic growth. The cubic term may dominate at larger N; we did not test that.

**Factor type.** `legacy` matches Table V but not Table VI (113 of 135 cells; all 22 misses are gyro-only runs, e.g. Impulse 2 NEES 7.92 against 5.75). The published v2 numbers therefore come from the default form. The comment in `WNOAPrior.hpp:49-50`, which calls `legacy` "the form behind the TRO paper's published results", is out of date; `README.md:86-87` is right.

**Independent checks**

- Our evaluator (own SE(3) code) gives the same 186 numbers as `make_tables.py`, within 1e-14. Every ground-truth frame in the evaluated windows has an estimate; none is dropped.
- Our dense Gauss-Newton solver, written from Eqs. 13-32 with numerical Jacobians, agrees with the runner on a small problem (N = 5, K = 7, measurements at node times). Poses agree to 1e-8 and standard deviations to 1e-9 (relative), for both factor types. Interpolated measurements are not covered.
- The weights in the configurations equal the paper's Appendix C (after `prior_factor`, and with the simulation's x and z axes swapped, as a comment in the file says).

**What the paper does not say, or says differently**

- *Optimizer settings.* The paper says GTSAM defaults. The configurations use `absoluteErrorTol` 1 and `maxIterations` 13 or 50 (`experiment_base.json:16,18`, `simulation_base.json:16,18`); the defaults are 1e-5 and 100. Most runs stop after 3 iterations. With 1e-5 and 100 they need 3 to 6, and no cell changes by more than 2.8 % (all still tight).
- *Body errors include the base.* In the simulations the base is locked to its true state (`configs/trials/simulation*.json`), yet its near-zero errors enter the body averages (`common.py:203`). Without it, body MAE is 1.446 mm instead of 1.205 mm (20 % higher) and velocity 18.8 instead of 15.7 mm/s. In the experiments the base is left out for position (`common.py:205`) but not for rotation: Out-of-Bounds pose-only 0.168 instead of 0.132 rad. The paper says the average is over frames at non-zero length.
- *NEES depends on the frames.* Table V leaves out the locked base (`common.py:185`), Table VI includes the base. Without it, Table VI's values rise by 0.45 to 1.5 (Impulse 1 fused: 7.93 instead of 6.77). Single frames vary widely: Impulse 2 fused has 18.6 at the tip and 1.8 at the base.
- *Hold-out tuning.* The paper says the tuning is as close to NEES 6 as possible on the hold-out set. The authors' own check gives 4.05 there.
- *High-noise trial (not a difference).* In the data the standard deviation grows by about 1.41. This agrees with the footnote of Appendix C, which says that Rpose, a covariance, is doubled.

**Small code defect.** A pose measurement added without a mask gets a 4 x 4 mask (`Measurement.hpp:27`), and `PoseSensor.hpp:84` reads `m_mask(i, 0)` for i up to 5. That is outside the matrix. With assertions on, the test `GyroSensor.EstimatorRecoversAConstantBiasOnAStationaryRobot` aborts. In Release it reads other ones of the same matrix, so the default mask gives correct results.

Demo output (excerpt):

```
[demo] wnoa table5: 51/51 cells within 5 %, 51/51 within 25 % -> match
[demo] wnoa table6: 135/135 cells within 5 %, 135/135 within 25 % -> match
[demo] 10 s trial, N=5, K=301: solve 0.746 s, 2.48 ms per time node -> fail
[demo] Tables V, VI, Fig. 12 and Fig. 14: PASS; speed limits: FAIL
[demo] RESULT: FAIL (tables matched with factor type: wnoa)
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/utiasASRL__space_time_continuum.git
cd utiasASRL__space_time_continuum
docker build -t osrr/utiasasrl__space_time_continuum:demo .
docker run --rm --init osrr/utiasasrl__space_time_continuum:demo
docker run --rm --init osrr/utiasasrl__space_time_continuum:demo python3 /opt/docker/dense_check.py
docker run --rm --init osrr/utiasasrl__space_time_continuum:demo python3 /opt/docker/demo.py --runtime
```

The demo takes about 4 minutes and the last command about 9. On a faster CPU the 2 ms limit may pass; `--runtime` also applies the exponent limit.

## Limitations / notes

- Exact agreement shows that code, data and paper belong together. It does not test the sensor data or the ground truth.
- Fig. 11 data were generated but not compared with the paper. The sensitivity study (Fig. 8) and Fig. 15 are not in the scripts.
- Not run: visualizer, live demo, ROS 2 interface, Python bindings, sliding-window mode.

## Reviewer note (2026-12-30)

- All 186 numbers compared again, by own script, with the text of the arXiv PDF: 183 equal digit by digit, and the 3 NEES values of Table V (printed with 2 decimals) equal after rounding.
- The plot of Fig. 13 was read again: about 0.71 s (N = 17) and 1.99 s (N = 33) at K = 401, exponent 1.55. Our own table gives 1.87. So the paper's "cubic" is not what its figure shows in this range.
- `partial` kept, since the criterion written first asks for the runtime limits too. **This is a full match in accuracy.** The outdated comment on `Legacy`, the base frames in the body averages and the mask defect were confirmed in the source; the effect sizes were not recomputed.

## Test of this branch (2026-12-31)

Built from a fresh clone (no cache, 3 build jobs) on a second computer: i7-11700KF, 3 CPUs per container, shared machine. Upstream `main` was still at fdea7c3. Compared with the first replication, the demo also prints the CPU, the load, its limits and the reason of a `FAIL`, and the Dockerfile has a `MARCH_NATIVE` argument. No criterion was changed.

- **Accuracy.** A third, separate script compared the raw estimates with the text of the arXiv PDF: 186 of 186 cells equal at the printed precision. With `legacy`, 78 of 186 are equal; the 22 cells more than 5 % away are all gyro-only. Fig. 12 and Fig. 14 pass, and `dense_check.py` passes.
- **Time.** The demo ran twice and **ended with `FAIL` both times, only because of the time limits**: 2.06 and 2.03 ms per time step (load 4.9 and 6.6; limit 2 ms). Two series of 15 single runs gave medians of 1.60 and 1.68 ms, with 14 of 15 below 2 ms in each (load 6.4 to 8.6). An earlier series of 10 runs had a median of 1.95 ms. The computer was never idle. The 20 s simulation (N = 7) had medians of 2.69 and 2.64 ms.
- **`--runtime`** (first demo run only) also failed: exponent in N of 1.32 and smallest R2 of 0.73. The load changed during the sweep, so these two values say little.
- **`-march=native`.** Alternating runs with and without it: the median time ratio is 0.87 to 0.88 (10 s experiment) and 0.73 to 0.81 (20 s simulation). The 186 values are the same within 1e-12 (relative).
- **Stopping rules.** With GTSAM's defaults (`absoluteErrorTol` 1e-5, `maxIterations` 100) 48 of the 186 cells change in the third decimal, by at most 2.8 %.
- **Base frames.** Recomputed: without the base, the body position MAE of the three simulations is 20 % higher (1.446 instead of 1.205 mm in the first), and the body rotation MAE of the 15 experiment rows is 25 to 32 % higher (Out-of-Bounds pose-only 0.168 instead of 0.132 rad).
- **Mask.** A small program compiled in Release and Debug: without a mask, the pose factor gives the right error in Release and aborts in Debug (`Assertion row >= 0 && row < rows()`). With a 4 x 4 mask that has a 0 at the z translation, nothing is ignored in Release.
- **MPI::MPI_C.** This concerns Debian's VTK 9.3. Ubuntu 24.04, the platform of `INSTALL.md`, has VTK 9.1 in its packages, which is older than the 9.3 required, so the problem cannot come from its package.
- Not repeated here: the unit tests.
