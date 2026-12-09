# SPARSER-VarPro (V1.4): Spatial Kronecker Separability & Rank-$D$ Stiefel Lifting for $\mathrm{SE}(3)$ Pose-Graph Optimization

This directory contains an isolated C++17 research prototype for sparse variable projection (VarPro) on a chordal $\mathrm{SE}(3)$ pose-graph model. Built solely on **Eigen3** with zero external solver dependencies, **V1.4** extends the earlier $\mathrm{SE}(2)$ and $\mathrm{SO}(3)^N$ prototypes without replacing the $\mathrm{SE}(2)$ implementation or modifying production CORA optimization paths.

<p align="center">
  <img src="benchmark_results/figures/v14_3d_trajectory_album.png" width="95%" alt="SPARSER-VarPro V1.4 Globally Optimal 3D Trajectories (Rank D=5)"/>
</p>

<p align="center">
  <img src="benchmark_results/figures/parking_garage_D3_vs_D5_escape.png" width="90%" alt="Local Minimum Escape on parking-garage: D=3 vs D=5"/>
</p>

---

## Scope & Mathematical Model

For each edge $(i, j) \in \mathcal{E}$, the implementation uses the 12-dimensional chordal residual

$$r_{R,ij}=\sqrt{\kappa_{ij}}\,\operatorname{vec}(R_j-R_i\widetilde R_{ij}),\qquad r_{t,ij}=\sqrt{\tau_{ij}}\,(t_j-t_i-R_i\widetilde t_{ij}).$$

* **Spatial Kronecker Separability ($Q_s = \bar{Q}_s \otimes I_D$):** For fixed rotations, translations are linear and eliminated using a graph-aware anchored basis and sparse Cholesky factorization of the scalar weighted graph Laplacian $L_t \in \mathbb{S}_{++}^{N_f}$. Under isotropic weights, the three spatial axes decouple before sparse assembly, reducing sparse operator storage by $9\times$ ($\bar{Q}_c \in \mathbb{S}_+^{3N}$, $\bar{B} \in \mathbb{R}^{3N \times N_f}$) and keeping all sparse matrices and Cholesky factors **100% invariant** across lifting ranks $D \in \{3, 4, 5\}$.
* **Rank-$D$ Stiefel Lifting ($\mathrm{St}(3, D)^N$) & KKT Preconditioning:** The reduced rotation objective is lifted onto $\mathrm{St}(3, D)^N$ ($D \in \{3, 4, 5\}$) in contiguous $(3N) \times D$ `RowMajor` memory and solved with Riemannian Trust-Region (RTR) and preconditioned truncated conjugate gradients (pTCG) using a single $4N \times 4N$ AMD-ordered regularized augmented Cholesky preconditioner ($\bar{M}_\mu = \bar{P}^\top \bar{L}_\mu \bar{L}_\mu^\top \bar{P}$), followed by gauge-aligned SVD rounding to $\mathrm{SO}(3)^N$ and closed-form translation recovery.

> **Isotropic Weight Approximation Caveat:** To enable exact spatial Kronecker decoupling, `.g2o` $6 \times 6$ edge information blocks $\Omega_{ij} = \operatorname{blkdiag}(\Omega_{tt,ij}, \Omega_{RR,ij})$ are mapped to scalar harmonic precision weights $\tau_{ij} = 3 / \operatorname{tr}(\Omega_{tt,ij}^{-1})$ and $\kappa_{ij} = 3 / (2\operatorname{tr}(\Omega_{RR,ij}^{-1}))$ (with arithmetic trace fallbacks $\operatorname{tr}(\Omega_{tt,ij})/3$ and $\operatorname{tr}(\Omega_{RR,ij})/6$ if singular; earlier Garage ablations mapped rotational blocks to `kappa = trace(Omega_R) / 6`). This does **not** reproduce the original anisotropic rotational likelihood identically; do not describe these runs as exact native-`.g2o` anisotropic objective comparisons.

---

## Linux Quickstart: Clone, Setup & Workarounds

### 1. Install Linux Dependencies (Ubuntu / Debian)

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential \
  cmake \
  git \
  libeigen3-dev \
  libsuitesparse-dev

# Optional: only required if regenerating 300-DPI 3D trajectory PNG/PDF plots
sudo apt-get install -y python3-numpy python3-matplotlib
```

### 2. Clone the Repository & Verify Datasets

Replace `git@github.com:Prathmesh2931/cora-symforce-foundation.git` with the repository's Git URL, switch to the V1.4 branch, and confirm all 6 benchmark `.g2o` files are present:

```bash
git clone -b feat/sparser-se3-v1.4 git@github.com:Prathmesh2931/cora-symforce-foundation.git cora_symforce_foundation
cd cora_symforce_foundation

# Verify that all 6 SE(3) benchmark datasets exist relative to the repository root
ls -lh data/se3/{parking-garage,sphere2500,torus3D,cubicle,rim,grid3D}.g2o
```

> **Important Linux Workarounds & Path Rules:**
> * **Always run commands from the repository root (`cora_symforce_foundation/`):** The benchmark executables resolve `data/se3/*.g2o` relative to the repository root. Running binaries from inside `build/` without passing explicit `.g2o` paths will fail to locate the datasets.
> * **If CMake cannot auto-detect Eigen3:** Append `-DEigen3_DIR=/usr/share/eigen3/cmake` to the `cmake -S ...` command below.
> * **Create output folders before running:** Ensure `prototypes/sparser_varpro/benchmark_results` exists (`mkdir -p`) before passing `--csv` or `--export-dir`.
> * **CPU architecture flags:** `-O3 -march=native` enables AVX2/AVX-512 SIMD vectorization for the `RowMajor` $D$-column kernels on your local CPU.

### 3. Configure and Build (Release)

From the repository root:

```bash
cmake -S prototypes/sparser_varpro \
      -B build/sparser_varpro_se3 \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG" \
      -DBUILD_TESTING=ON

cmake --build build/sparser_varpro_se3 -j"$(nproc)"
```

---

## Verification: Running All Test Cases (`CTest`)

From the repository root, run the full automated verification suite:

```bash
ctest --test-dir build/sparser_varpro_se3 --output-on-failure -V
```

All **9/9** component and invariant test targets run in under `0.2 s` (0 failures):

| Test Executable | What It Verifies |
| :--- | :--- |
| `test_sparser_varpro_se3_g2o_dataset` | `.g2o` vertex/edge parsing, positive-definite $\Omega_{ij}$ checks, and harmonic weight projection. |
| `test_sparser_varpro_se3_graph` | Sparse $A_c \in \mathbb{R}^{12M \times 9N}$ and $A_f \in \mathbb{R}^{12M \times 3N}$ assembly. |
| `test_sparser_varpro_se3_translation` | Anchor gauge elimination, connected-component detection, and scalar Laplacian $L_t$ Cholesky solve. |
| `test_sparser_varpro_se3_reduced` | Single-axis $\bar{Q}_c, \bar{B}$ extraction and Kronecker Schur operator equivalence ($Q_s X_c$). |
| `test_sparser_varpro_se3_preconditioner` | $4N \times 4N$ AMD-ordered regularized augmented KKT Cholesky factorization and `applyRankD`. |
| `test_sparser_varpro_se3_manifold` | $\mathrm{SO}(3)^N$ and $\mathrm{St}(3,D)^N$ tangent projections, polar + Newton–Schulz retractions, and SVD rounding. |
| `test_sparser_varpro_se3_rtr` | Outer RTR trust-region step acceptance, cancellation-free reductions, and pTCG stopping. |
| `test_sparser_varpro_se3_coefficients` | End-to-end static library linkage (`libsparser_varpro_se3_coefficients.a`). |
| `test_sparser_varpro_se3_rank_d` | Finite-difference Riemannian gradients & Weingarten HVPs ($< 10^{-8}$), zero-padded rank equivalence ($D=3 \leftrightarrow D \in \{4,5\}$), and ambient $\mathrm{SE}(3)$ cost parity. |

---

## Running Benchmarks & Saved Output Files

### 1. V1.4 Multi-Seed Rank-$D$ Global Optimization Benchmark (Primary)

Runs all **6 standard $\mathrm{SE}(3)$ datasets** (`parking-garage`, `sphere2500`, `torus3D`, `cubicle`, `rim`, `grid3D`) $\times$ **5 Haar-random seeds** (`42..46`, zero warm-start) $\times$ **3 Stiefel ranks** (`D = 3, 4, 5`) from the repository root:

```bash
mkdir -p prototypes/sparser_varpro/benchmark_results
HOST_TAG="$(hostname)"

lscpu | grep -E "Model name|CPU\(s\)|Thread|Core"
./build/sparser_varpro_se3/benchmark_sparser_varpro_se3_v14 \
  --seeds 5 \
  --start-seed 42 \
  --ranks 3,4,5 \
  --csv "prototypes/sparser_varpro/benchmark_results/v14_multiseed_${HOST_TAG}.csv" \
  | tee "prototypes/sparser_varpro/benchmark_results/v14_log_${HOST_TAG}.txt"
```

**Saved output artifacts:**
* `prototypes/sparser_varpro/benchmark_results/v14_multiseed_<hostname>.csv`: Machine-readable CSV containing per-run metrics (`Dataset,N,M,Seed,Rank,Converged,LiftedCost,RoundedSO3,AmbientGap,GradNorm,OutIt,PTCG,Total_ms`).
* `prototypes/sparser_varpro/benchmark_results/v14_log_<hostname>.txt`: Complete terminal output containing all 90 per-run rows plus the aggregated summary table grouped by dataset and Stiefel rank $D$.

**Optional — Export Reconstructed 3D Trajectories & Render Figures:**

```bash
./build/sparser_varpro_se3/benchmark_sparser_varpro_se3_v14 \
  --seeds 1 \
  --start-seed 45 \
  --ranks 3,5 \
  --export-dir prototypes/sparser_varpro/benchmark_results/trajectories

PYTHONPATH=prototypes/sparser_varpro/scripts \
  python3 prototypes/sparser_varpro/scripts/plot_v14_d3_vs_d5_albums.py
```

* Saves `<dataset>_seed<S>_rank<D>_poses.csv` (`pose_id,tx,ty,tz,qw,qx,qy,qz`) and `<dataset>_edges.csv` (`i,j,is_loop`) in `prototypes/sparser_varpro/benchmark_results/trajectories/`.
* Saves 300-DPI PNG and vector PDF plots (`v14_3d_trajectory_album.{png,pdf}`, `v14_3d_trajectory_album_D3.{png,pdf}`, `parking_garage_D3_vs_D5_escape.{png,pdf}`) in `prototypes/sparser_varpro/benchmark_results/figures/`.

**CLI Options (`benchmark_sparser_varpro_se3_v14`):**

```text
./build/sparser_varpro_se3/benchmark_sparser_varpro_se3_v14 [options] [dataset1.g2o ...]
```

* `--seeds <int>`: Number of consecutive Haar-random initialization seeds (`--seeds 5` runs `42..46`; default `1`).
* `--start-seed <uint>`: Starting RNG seed for Haar-random Stiefel initialization (default `42`).
* `--ranks <list>`: Comma-separated Stiefel column dimensions $D$ (e.g., `--ranks 5` or `--ranks 3,5`; default `3,4,5`).
* `--csv <path>`: Output path for per-run CSV metrics.
* `--export-dir <dir>`: Output directory for reconstructed $\mathrm{SE}(3)$ pose CSVs and graph edge lists.
* `[dataset.g2o ...]`: Optional explicit `.g2o` file paths (defaults to all 6 datasets in `data/se3/`).

### 2. Garage Full Nonlinear Preconditioner Ablation (`SO(3)^N`, Earlier Prototype)

The dataset is expected at `data/se3/parking-garage.g2o` relative to the repository root. Run the identity-preconditioned case:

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

* **Saved output artifacts:** Writes the pose CSV (`garage_full_*_poses.csv`) alongside `.summary.txt` and `.weights.csv` diagnostic files in `prototypes/sparser_varpro/benchmark_results/`. Keep those outputs with the benchmark result when updating reports. The identity run reached the RTR iteration limit; the preconditioned run reached the configured gradient tolerance—compare them as an internal preconditioner ablation rather than two independently converged solutions.

### 3. Fixed-Rotation Translation Benchmark

`benchmarks/benchmark_sparser_varpro_se3_garage.cpp` compares the anchored translation solve using sparse Cholesky on $G = C^\top C$ against explicit `SparseQR` on the rectangular basis $C$. This is a fixed-rotation linear least-squares comparison, not a full nonlinear optimizer benchmark. Check the executable's usage in its source before rerunning it, since its invocation arguments are defined by that program.

Recorded on the supplied Garage dataset: 1,661 poses, 6,275 edges, 4,980 free translation coordinates, 42,624 nonzeros in $G$, and matching displayed least-squares costs.

---

## Recorded Benchmark Results

### A. V1.4 Multi-Seed Rank-$D$ Stiefel Lifting (5 Haar-Random Seeds, Stationarity $\le 10^{-9}$)

* **`GlobOpt`:** Fraction of Haar-random seeds reaching the global $\mathrm{SO}(3)^N$ basin.
* **`AmbientGap`:** Discrepancy $\left|\|A_c \hat{X}_c + C q^*\|_2^2 - \hat{X}_c^\top Q_s \hat{X}_c\right|$ after closed-form scalar Laplacian translation recovery (`0.00e+00` across all 90 runs).

| Dataset | $N$ | $M$ | Rank $D$ | GlobOpt | Best $\mathrm{SO}(3)$ | Mean $\mathrm{SO}(3)$ | Mean OutIt | Mean PTCG | Mean Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`parking-garage`** | 1,661 | 6,275 | 3 / 4 / **5** | 4/5 · 1/5 · **5/5** | 1.26252 | 1.62271 · 8.77697 · **1.26252** | 97.2 · 187.2 · **163.6** | 1,823.6 · 7,795.4 · **7,078.8** | 2,194.7 · 9,206.2 · **10,785.7** |
| **`sphere2500`** | 2,500 | 4,949 | 3 / 4 / **5** | 5/5 · 5/5 · **5/5** | 1,687.00581 | 1,687.00581 | 30.0 · 32.2 · **30.0** | 143.6 · 201.4 · **186.4** | 509.0 · 699.6 · **786.4** |
| **`torus3D`** | 5,000 | 9,048 | 3 / 4 / **5** | 5/5 · 4/5 · **5/5** | 24,227.04556 | 24,227.04556 · 31,890.99 · **24,227.04556** | 31.6 · 34.0 · **26.0** | 79.4 · 121.6 · **93.2** | 777.5 · 1,056.1 · **993.6** |
| **`cubicle`** | 5,750 | 16,869 | 3 / 4 / **5** | 5/5 · 5/5 · **5/5** | 717.12599 | 717.12599 | 45.0 · 49.8 · **51.4** | 149.2 · 447.6 · **404.4** | 1,320.1 · 3,258.4 · **3,617.1** |
| **`rim`** | 10,195 | 29,743 | 3 / 4 / **5** | 5/5 · 5/5 · **5/5** | 5,460.89710 | 5,460.89710 · 5,460.93231 · **5,460.93231** | 56.2 · 59.0 · **71.2** | 251.4 · 699.8 · **1,016.2** | 4,048.2 · 10,145.7 · **17,393.4** |
| **`grid3D`** | 8,000 | 22,236 | 3 / 4 / **5** | 5/5 · 5/5 · **5/5** | 84,319.01208 | 84,319.01208 | 37.2 · 31.6 · **28.6** | 119.6 · 158.4 · **146.6** | 17,490.0 · 19,342.7 · **20,058.7** |

### B. Recorded Garage Preconditioner Ablation (`SO(3)^N`, Initial Prototype)

| Metric | Identity | Regularized Cholesky |
| :--- | ---: | ---: |
| RTR iterations | 100 (iteration limit) | 42 |
| pTCG iterations | 14,814 | 4,055 |
| Accepted / rejected RTR steps | 100 / 0 | 40 / 2 |
| RTR runtime | 18.3505 s | 11.7290 s |
| Final reduced cost | 1.28195814 | 1.28193204 |
| Final gradient norm | 6.4271e-4 | 9.2143e-8 |
| Converged | No | Yes |

The preconditioned run reduced pTCG work by approximately 72.6% and measured RTR runtime by approximately 36.1% (about $1.56\times$ speedup). The RTR timing includes construction of the regularized preconditioner. Peak memory was not measured. The initial projected objective was `27.6833609`; the preconditioned final objective was `1.28193204`, a reduction of approximately 95.37%.

---

## Directory Layout

* `include/cora_symforce/`: $\mathrm{SE}(3)$ state, coefficients, graph, translation, reduced problem, manifold ($\mathrm{SO}(3)^N$ and $\mathrm{St}(3,D)^N$), parser, preconditioner, and RTR interfaces.
* `src/`: implementation of those components (`libsparser_varpro_se3_coefficients.a`).
* `tests/`: 9 component-level CTest verification executables.
* `benchmarks/`: V1.4 multi-seed Rank-$D$ benchmark (`benchmark_sparser_varpro_se3_v14.cpp`), CORA/SE-Sync comparison harness (`benchmark_phase2_baselines.cpp`), and fixed-rotation translation / full nonlinear Garage benchmark programs.
* `scripts/`: Python 3D trajectory plotting scripts (`plot_v14_trajectories.py`, `plot_v14_d3_vs_d5_albums.py`).
* `benchmark_results/`: saved CSV tables, pose estimates, per-edge weight diagnostics, summaries, captured run logs, trajectory exports (`trajectories/`), and 300-DPI PNG/PDF figures (`figures/`).
* `docs/`: technical report source (`SPARSER_SE3_Technical_Report.tex`) and compiled PDF (`SPARSER_SE3_Technical_Report.pdf`).

---

## Recorded Reference Build Environment

* Ubuntu 22.04-based Linux environment; kernel `6.8.0-138-generic`; `x86_64`.
* 13th Gen Intel Core i5-13420H (8 cores, 2 hardware threads per core).
* 15 GiB reported system memory.
* GCC 11.4.0, CMake 3.22.1, Eigen 3.4.0, SuiteSparse 5.10.1.
* CMake Release build with `-O3 -march=native -DNDEBUG` and `BUILD_TESTING=ON`.

The benchmark numbers are tied to this machine and runtime environment.

---

## Technical Report

See `docs/SPARSER_SE3_Technical_Report.pdf` for the mathematical formulation, implementation architecture, validation evidence, benchmark tables, and limitations. The editable source is `docs/SPARSER_SE3_Technical_Report.tex`.