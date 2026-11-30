# SPARSER-Style SE(3) Variable Projection Prototype

This directory contains an isolated C++ research prototype for sparse variable projection on a
chordal SE(3) pose-graph model. It extends the earlier SE(2) prototype without replacing the SE(2)
implementation or modifying the production CORA optimization paths.

## Scope

For each edge `(i, j)`, the implementation uses the 12-dimensional residual

\[
 r_{R,ij}=\sqrt{\kappa_{ij}}\,\operatorname{vec}(R_j-R_i\widetilde R_{ij}),\qquad
 r_{t,ij}=\sqrt{\tau_{ij}}\,(t_j-t_i-R_i\widetilde t_{ij}).
\]

The chordal rotation residual is preserved. For fixed rotations, translations are linear and are
eliminated using a graph-aware anchored basis and sparse Cholesky factorization. The reduced
rotation objective is evaluated with a matrix-free Schur operator and optimized on `SO(3)^n`
using pTCG/RTR. A separate regularized sparse Cholesky factorization preconditions the pTCG solve.

The Garage benchmark maps each input rotational information block to the scalar approximation
`kappa = trace(Omega_R) / 6`. This does **not** reproduce the original anisotropic rotational
likelihood exactly. Translation information is used under the dataset's isotropic, uncoupled
translation-block assumption. Do not describe these runs as exact native-g2o objective comparisons.

## Directory layout

- `include/cora_symforce/`: SE(3) state, coefficients, graph, translation, reduced problem, manifold,
  parser, preconditioner, and RTR interfaces.
- `src/`: implementation of those components.
- `tests/`: eight component-level tests.
- `benchmarks/`: fixed-rotation translation and full nonlinear Garage benchmark programs.
- `benchmark_results/`: pose estimates, per-edge weight diagnostics, summaries, and captured run log.
- `docs/`: technical report source and compiled PDF.

## Build and test

From the repository root:

```bash
cmake -S prototypes/sparser_varpro \
      -B build/sparser_varpro_se3 \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TESTING=ON

cmake --build build/sparser_varpro_se3 -j"$(nproc)"
ctest --test-dir build/sparser_varpro_se3 --output-on-failure
```

The recorded final verification on 30 November 2026 built both Garage benchmark executables and
passed all 8 tests (0 failures; CTest-reported total test time 0.07 s).

## Garage full nonlinear benchmark

The dataset is expected at `data/se3/parking-garage.g2o` relative to the repository root. Run the
identity-preconditioned case:

```bash
./build/sparser_varpro_se3/benchmark_sparser_varpro_se3_garage_full \
  data/se3/parking-garage.g2o \
  prototypes/sparser_varpro/benchmark_results/garage_full_identity_poses.csv
```

Run the regularized-Cholesky-preconditioned case:

```bash
./build/sparser_varpro_se3/benchmark_sparser_varpro_se3_garage_full \
  data/se3/parking-garage.g2o \
  prototypes/sparser_varpro/benchmark_results/garage_full_cholesky_poses.csv \
  --preconditioned
```

The executable writes the pose CSV and associated `.summary.txt` and `.weights.csv` files. Keep
those outputs with the benchmark result when updating the report. The identity run reached the RTR
iteration limit; the preconditioned run reached the configured gradient tolerance. Compare them as
an internal preconditioner ablation, not as two independently converged solutions.

## Recorded Garage results

| Metric | Identity | Regularized Cholesky |
|---|---:|---:|
| RTR iterations | 100 (iteration limit) | 42 |
| pTCG iterations | 14,814 | 4,055 |
| Accepted / rejected RTR steps | 100 / 0 | 40 / 2 |
| RTR runtime | 18.3505 s | 11.7290 s |
| Final reduced cost | 1.28195814 | 1.28193204 |
| Final gradient norm | 6.4271e-4 | 9.2143e-8 |
| Converged | No | Yes |

The preconditioned run reduced pTCG work by approximately 72.6% and measured RTR runtime by
approximately 36.1% (about 1.56x speedup). The RTR timing includes construction of the regularized
preconditioner. Peak memory was not measured. The initial projected objective was 27.6833609;
the preconditioned final objective was 1.28193204, a reduction of approximately 95.37%.

## Fixed-rotation translation benchmark

`benchmarks/benchmark_sparser_varpro_se3_garage.cpp` compares the anchored translation solve using
sparse Cholesky on `G = C^T C` against explicit SparseQR on the rectangular basis `C`. This is a
fixed-rotation linear least-squares comparison, not a full nonlinear optimizer benchmark. The
recorded result files and benchmark source are included alongside this README. Check the executable's
usage in its source before rerunning it, since its invocation arguments are defined by that program.

Recorded on the supplied Garage dataset: 1,661 poses, 6,275 edges, 4,980 free translation
coordinates, 42,624 nonzeros in `G`, and matching displayed least-squares costs. The measured
factorization and repeated-solve timings are machine-dependent; see the technical report for the
full table and caveats.

## Recorded build environment

- Ubuntu 22.04-based Linux environment; kernel `6.8.0-138-generic`; x86_64.
- 13th Gen Intel Core i5-13420H (8 cores, 2 hardware threads per core).
- 15 GiB reported system memory.
- GCC 11.4.0, CMake 3.22.1, Eigen 3.4.0, SuiteSparse 5.10.1.
- CMake Release build with `BUILD_TESTING=ON`.

The benchmark numbers are tied to this machine and runtime environment. Peak memory, repeated-run
statistics, and an objective-matched external nonlinear solver comparison remain future work.

## Technical report

See `docs/SPARSER_SE3_Technical_Report.pdf` for the mathematical formulation, implementation
architecture, validation evidence, benchmark tables, and limitations. The editable source is
`docs/SPARSER_SE3_Technical_Report.tex`.
