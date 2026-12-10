---
venue: IROS
year: 2023
repo: decargroup__navlie
url: https://github.com/decargroup/navlie
commit: 79c4646
paper: "navlie: A Python Package for State Estimation on Lie Groups"
languages: Python (+ Jupyter notebooks in docs)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/paper_ranging_example.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: bundled (data/MH_01_easy.txt EuRoC IMU/GT for ex_inertial_nav) + synthetic (simulated ranging/IMU problems)
demo: pytest (3 workers) + all 20 examples/ex_*.py headless + reproduction of paper Sec. V Figs. 7/8 (SE(3) ranging, EKF/IterEKF/UKF/CKF/Batch MAP, position error and NEES, plus 20-trial Monte-Carlo NEES)
run_command: docker build --progress=plain -t osrr/decargroup__navlie:demo . && mkdir -p out && docker run --rm --cpus=3 --name osrr_navlie -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD/out:/out osrr/decargroup__navlie:demo
result: success
result_detail: "pytest 214 passed, 2 skipped; 20/20 examples run; paper ranging example: all 5 estimators converge from ~0.5-2.4 m to 0.08-0.12 m position error (as Fig. 7); UKF/CKF/Batch NEES ~6 (consistent), EKF/IterEKF overconfident early (MC avg NEES 16/21, 8/11 after 5 s); [demo] RESULT: PASS in 204 s at load ~10-13"
fixes: pymlg git dependency needs a C++ compiler (build-essential) and was pinned to commit 8e6dc5e; evo pinned to 1.36.3 (evo>=1.38 removed PoseTrajectory3D._positions_xyz -> 2 test_alignment failures); /navlie made writable for tests run as non-root; paper Fig. 7/8 script written (not in repo)
image_size: 860 MB
build_minutes: 2
work_minutes: 40
date: "2026-12-06"
---

## Summary

navlie is a pure-Python library of on-manifold state estimators (EKF, iterated EKF, sigma-point
filters UKF/CKF/GHKF, IMM, Gaussian-sum filter, batch MAP via Gauss-Newton/LM) written against an
abstract `State` interface, with Lie-group math from the companion package `pymlg`. The repository
had no Docker files. A `python:3.10-slim` image was added that installs navlie with pinned `pymlg` and
`evo`; its default command runs the full test suite on 3 workers, every example script headless, and a
reproduction of the paper's only quantitative demonstration (Sec. V, Figs. 7 and 8: SE(3) pose
estimation from body-frame velocity and range measurements to three anchors, compared across EKF,
IterEKF, UKF, CKF and Batch MAP). Everything passes: 214 tests passed (2 skipped upstream), 20 of 20
examples ran, and the paper example shows the same behaviour as the figures. All estimators converge
to about 0.1 m position error. The sigma-point filters and the batch estimator are NEES-consistent.
EKF and IterEKF are overconfident during the initial transient.

## Repository

- `navlie/` package: `types.py` (abstract interfaces), `filters.py`, `batch/`, `lib/` (states, models,
  IMU, preintegration, camera, simulated datasets), `datagen.py`, `utils/` (Jacobians, results/NEES,
  Monte Carlo, plotting, evo-based alignment).
- `examples/` (20 scripts), `tests/unit` + `tests/integration` + `tests/test_examples.py`, `data/MH_01_easy.txt`
  (EuRoC excerpt), `docs/` (Sphinx + tutorial notebooks, `fun_figs.py` banner figure).
- The local clone is shallow with one commit, `79c4646` (2026-04-28, "Merge PR #134 ci_run_examples"),
  which is 2.5 years after the paper (arXiv 2310.15774, Oct 2023). There are no git tags. The only
  PyPI release is `navlie 0.0.1` (2023-07-28). The paper does not ship the script for Figs. 7/8, and the
  current commit runs that demonstration, so no older worktree was needed.
- Dependencies (`setup.py`): numpy, scipy, matplotlib, joblib, tqdm, seaborn, evo>=1.31,
  `pymlg @ git+https://github.com/decargroup/pymlg@main`.

## Steps

1. Read the README, `setup.py`, the CI workflows (`pytest tests` on Py 3.9-3.13; examples run with
   `MPLBACKEND=Agg`) and the paper (arXiv PDF). The paper's results section is one example (Sec. V,
   Figs. 6-8): SE(3) right-perturbation state, body-frame velocity process model (eq. 7), ranges to three
   anchors (eq. 8), 10 s, EKF / IterEKF / UKF / CKF / Batch MAP, with position-error norm (Fig. 7,
   y-axis 0-1.25 m) and NEES with the expected value and 95% CI (Fig. 8, y-axis 0-40). The paper has no
   tables.
2. Wrote `Dockerfile` (python:3.10-slim-bookworm; OMP/BLAS/LOKY capped at 3 threads; `MPLBACKEND=Agg`),
   `docker/run_demo.sh` (stages tests / examples / paper; examples run via `runpy` and all open figures
   saved as PNG) and `docker/paper_ranging_example.py`.
3. First build failed while building the `pymlg` wheel:
   `RuntimeError: Unsupported compiler -- at least C++11 support is needed!` (pybind11 extension, slim
   image has no compiler). Fix: `apt-get install build-essential`. pymlg was pinned to the current
   `main` commit `8e6dc5e`. `pip install -e .` resolves `@main` to the same commit.
4. First run (root, load ~11-16): `2 failed, 212 passed, 2 skipped`. Both failures were in
   `tests/unit/test_alignment.py`:
   `AttributeError: 'PoseTrajectory3D' object has no attribute '_positions_xyz'` (navlie/utils/alignment.py:58).
   The cause is evo 1.38.0 (Oct 2026), which removed the private attribute. evo 1.36.3 was current at
   the repo commit date (Apr 2026). Tested in a throwaway container (2 passed) and pinned it.
5. Ran as `-u $(id -u):$(id -g)` so output files are not owned by root. `test_composite_pickling` then
   failed (`PermissionError: 'test.pkl'`, written to the cwd /navlie). Fix: `chmod a+w /navlie` in the
   image.
6. Final run: `[demo] RESULT: PASS`, wall time 204 s with `--cpus=3`, host load average 9.4-13
   (uptime before: 10.83, 12.62, 13.16; after: 9.43, 11.67, 12.72).

## Result

```
[demo] === paper Figs. 7/8 (ranging example) ===
[paper] single trial (seed 0), 3 anchors, 10 s, dof 6 (expected NEES 6)
[paper] estimator   |e_p|(0)  |e_p|(T)  RMSE5-10  meanNEES  NEES5-10  in95CI  time[s]
[paper] EKF            2.416     0.098     0.060     54.34     20.05    0.00     0.04
[paper] IterEKF        1.369     0.123     0.079     72.07     25.56    0.00     0.25
[paper] UKF            0.524     0.089     0.083      5.06      5.19    0.99     0.62
[paper] CKF            0.575     0.084     0.081      4.88      4.92    1.00     0.59
[paper] Batch MAP      0.092     0.075     0.066      6.48      6.20    1.00    11.28
[paper] Monte Carlo: 20 trials, average NEES (expected 6)
[paper] MC EKF      avgNEES= 16.27 avgNEES(5-10s)=  8.28 in95CI=0.12 posRMSE(5-10s)=0.079 m
[paper] MC IterEKF  avgNEES= 21.44 avgNEES(5-10s)= 10.73 in95CI=0.00 posRMSE(5-10s)=0.085 m
[paper] MC UKF      avgNEES=  5.78 avgNEES(5-10s)=  6.01 in95CI=0.90 posRMSE(5-10s)=0.067 m
[paper] MC CKF      avgNEES=  6.14 avgNEES(5-10s)=  6.16 in95CI=0.91 posRMSE(5-10s)=0.068 m
[paper] CHECK PASS: final pos. error 0.075-0.123 m, mean NEES(5-10 s) 4.9-25.6 (dof 6)
[demo] ===== summary =====
[demo] pytest: 214 passed, 2 skipped, 186 warnings in 46.49s (47 s)
[demo] examples: 20 ok, 0 failed
[demo] paper: [paper] CHECK PASS: final pos. error 0.075-0.123 m, mean NEES(5-10 s) 4.9-25.6 (dof 6)
[demo] RESULT: PASS
```

Timings above were measured with `--cpus=3` at host load average ~10-13. The examples took 2-32 s
each; the slowest was `ex_simulated_bspline` at 32 s.

Comparison with the paper:
- **Fig. 7 (position-error norm):** reproduced qualitatively. Every estimator starts from an initial
  error of about 0.5-2.4 m. Within about 1-5 s all of them reach about 0.1 m, and they settle at
  0.06-0.08 m RMSE over 5-10 s. Batch MAP has the lowest error throughout, as in the paper. The EKF and
  IterEKF transients last longer than in the paper's plot.
- **Fig. 8 (NEES):** UKF, CKF and Batch MAP stay near the expected value of 6 and within the 95% CI.
  EKF and IterEKF reach NEES of 200-300 in the first second of this trial (about 50 averaged over 20
  Monte-Carlo trials) and decay to 8-11 by 5-10 s. In the paper all curves fit in a 0-40 axis, so the
  magnitudes do not match. The paper does not give the anchor positions, the tag offset, the noise
  levels, P0 or the seed. The script uses the noise levels and input profile of the repo's own SE(3)
  ranging example, and a single tag at the body origin, which is a weakly observable geometry. Under
  these choices the linearised filters are more overconfident in the transient than in the paper.
  The conclusion the paper draws still holds: the generic implementations run unchanged on an SE(3)
  problem, and navlie's NEES utilities expose the consistency differences between estimators.
- The single-trial figures are in `out/paper_fig7_pos_error.png` and `out/paper_fig8_nees.png`, and
  the Monte-Carlo average NEES is in `out/paper_mc_nees.png`. The numbers are in
  `out/paper_summary.{json,csv}`. The 20 examples saved 37 figures in `out/examples/`.

## How to reproduce

```bash
git clone https://github.com/decargroup/navlie.git
cd navlie
docker build --progress=plain -t osrr/decargroup__navlie:demo .
mkdir -p out
docker run --rm --cpus=3 --name osrr_navlie -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD/out:/out" osrr/decargroup__navlie:demo
# only the paper figures, more Monte-Carlo trials:
docker run --rm --cpus=3 -u "$(id -u):$(id -g)" -e HOME=/tmp -e DEMO_STAGES=paper -e PAPER_TRIALS=100 \
    -v "$PWD/out:/out" osrr/decargroup__navlie:demo
```

## Limitations / notes

- CPU-only and headless. No GPU is needed or used.
- The Fig. 7/8 script (`docker/paper_ranging_example.py`) is a reconstruction, because the authors'
  script and parameters are not published. Expect the same qualitative behaviour, not identical curves.
- The tested code is the current HEAD (2026). The 2023 paper's API examples (Figs. 3-6) map onto the
  current API (`nav.ExtendedKalmanFilter`, `run_filter`, `GaussianResultList`, `plot_nees`).
- Version rot: `setup.py` takes `pymlg` from git `main` and has `evo>=1.31` unbounded. evo>=1.38 breaks
  `navlie.utils.alignment`, which is fixed by the pin in the Dockerfile.
- 186 warnings in pytest, mostly deprecation warnings from numpy/scipy. The 2 skips are upstream skips.
