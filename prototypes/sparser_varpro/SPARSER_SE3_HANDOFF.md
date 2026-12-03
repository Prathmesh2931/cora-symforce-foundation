# SPARSER SE(3) Variable Projection — Engineering & Benchmark Handoff

**Repository:** `~/cora_symforce_foundation`  
**Active Branch:** `feat/sparser-se3-v1.2-row-grouped` (branched from `84e676e`, tag `sparser-v1-freeze`)  
**Prototype Directory:** `prototypes/sparser_varpro/`  
**Primary Benchmark Dataset:** `data/se3/parking-garage.g2o` ($N = 1{,}661$ poses, $M = 6{,}275$ relative pose edges, $1$ connected component)  
**Target:** Runtime parity of Riemannian Trust-Region (RTR) + Preconditioned Truncated Conjugate Gradient (pTCG) variable projection against full-pose sparse LDLT (`~1.5 s` on Garage).

---

## 1. Problem Formulation & Mathematical Invariants

We solve chordal SE(3) pose-graph optimization under scalarized isotropic rotational weights ($\kappa_e = \operatorname{tr}(\Omega_{R,e}) / 6$) and scalar translational weights ($\tau_e$):
$$\min_{R_i \in SO(3),\, t_i \in \mathbb{R}^3} \sum_{(i,j) \in \mathcal{E}} \kappa_{ij}\|R_j - R_i \tilde{R}_{ij}\|_F^2 + \tau_{ij}\|t_j - t_i - R_i \tilde{t}_{ij}\|_2^2.$$

### Decision Variable Packing
* **Rotations ($9N = 14{,}949$):** $X_c = [\operatorname{vec}(R_0), \dots, \operatorname{vec}(R_{N-1})] \in \mathbb{R}^{9N}$, where each $\operatorname{vec}(R_i)$ is column-major (indices $0,1,2$ = col 0; $3,4,5$ = col 1; $6,7,8$ = col 2).
* **Full Translations ($3N = 4{,}983$):** $X_f = [t_0, \dots, t_{N-1}] \in \mathbb{R}^{3N}$.
* **Anchor-Reduced Translations ($3N_f = 4{,}980$):** $q = R X_f \in \mathbb{R}^{3N_f}$ where $N_f = N - C$ ($C = 1$ connected component on Garage $\implies N_f = 1{,}660$), and $A_f = C_{\text{trans}} R$.

### Variable Projection (Schur Complement)
Eliminating $q$ analytically yields the reduced rotational objective $F(X_c) = X_c^T Q_s X_c$, with Euclidean gradient $\nabla_E F(X_c) = 2 Q_s X_c$ and Euclidean Hessian-vector product $H_E[v] = 2 Q_s v$, where:
$$Q_s = Q_c - B G^{-1} B^T \in \mathbb{R}^{9N \times 9N}, \qquad Q_c = A_c^T A_c, \quad B = A_c^T C_{\text{trans}}, \quad G = C_{\text{trans}}^T C_{\text{trans}}.$$

### Exact Spatial-Row Kronecker Invariants (Core of V1.1 & V1.2)
Under scalar edge weights ($\kappa_e, \tau_e$), the $x, y, z$ spatial rows decouple identically:
1. **Translation Gramian ($3N_f \times 3N_f \to N_f \times N_f$):**  
   $G = G_{\text{scalar}} \otimes I_3$, where $G_{\text{scalar}} = D^T D \in \mathbb{R}^{1660 \times 1660}$ is the scalar weighted graph Laplacian. One sparse Cholesky factor $P G_{\text{scalar}} P^T = L_{\text{scalar}} L_{\text{scalar}}^T$ solves all 3 spatial coordinates simultaneously.
2. **Reduced Rotational Operator ($9N \times 9N \to 3N \times 3N$):**  
   Under spatial-row permutation $\Pi_{9N}$,
   $$\Pi_{9N} Q_s \Pi_{9N}^T = I_3 \otimes \bar{Q}_s, \qquad \bar{Q}_s = \bar{Q}_c - \bar{B} G_{\text{scalar}}^{-1} \bar{B}^T \in \mathbb{R}^{4983 \times 4983},$$
   acting on a $4{,}983 \times 3$ matrix $V_{\text{bar}}$ (one column per spatial row $r \in \{0,1,2\}$).
3. **Augmented Preconditioner ($12N \times 12N \to 4N \times 4N$):**  
   The ambient augmented normal matrix $M_\mu = [A_c\ A_f]^T [A_c\ A_f] + \mu I_{12N} \in \mathbb{R}^{19932 \times 19932}$ satisfies:
   $$\Pi_{12N} M_\mu \Pi_{12N}^T = I_3 \otimes \bar{M}_\mu, \qquad \bar{M}_\mu \in \mathbb{R}^{6644 \times 6644}.$$
   *Critical design decision:* We intentionally kept $4N = 6{,}644$ (retaining all $N$ translation variables) rather than switching to anchor-reduced $3N + N_f = 6{,}643$. Because $R R^T = I_{N-1} + \mathbf{1}\mathbf{1}^T$, $(R R^T)^{-1} = I_{N-1} - \frac{1}{N}\mathbf{1}\mathbf{1}^T$ is dense; using $G + \mu I$ in $6{,}643$ dimensions silently alters the regularization $\mu\|t\|^2$, whereas $6{,}644$ is an **exact permutation similarity** with zero mathematical approximation.

---

## 2. Chronological Progress Log (V1.0 $\to$ V1.2)

### V1.0 Baseline (`84e676e`, `sparser-v1-freeze`)
* Full SE(3) variable projection prototype with embedded $SO(3)^N$ Riemannian Trust-Region (`optimizeSparserSE3RotationsRTR`) and Steihaug–Toint pTCG (`solveSparserSE2PTCG`).
* Initial Garage runtime was bottlenecked by $3N_f \times 3N_f$ translation solves, per-call workspace heap allocations in preconditioner `apply()`, redundant Euclidean gradient recomputation inside every pTCG HVP, and $12N \times 12N$ Cholesky solves.

### V1.1 Stabilization & First Speedups
* **Scalar-Laplacian Translation Reduction (`sparser_varpro_se3_translation.{hpp,cpp}`):** Replaced $3N_f \times 3N_f$ `SimplicialLDLT` with $N_f \times N_f$ `SimplicialLLT` ($L_{\text{scalar}}$) applied across 3 RHS columns.
* **Preconditioner Workspace Reuse (`sparser_varpro_se3_preconditioner.{hpp,cpp}`):** Added `SparserSE3PreconditionerWorkspace` to eliminate repeated `19,932`-element allocations across ~4,079 pTCG calls.
* **Cached Euclidean Gradient (`sparser_varpro_se3_manifold.{hpp,cpp}`, `sparser_varpro_se3_rtr.cpp`):** Cached $\nabla_E F(X_c)$ once per outer RTR iteration instead of recomputing $2 Q_s X_c$ inside every inner pTCG HVP.
* **Granular Instrumentation (`SparserSE3ProfileStats`):** Added zero-overhead-when-null `thread_local` timers and pTCG exit counters in `sparser_varpro_se3_reduced.{hpp,cpp}` and `sparser_varpro_se3_rtr.cpp`.

### V1.2 Row-Grouped Kronecker Operator & Preconditioner (Current State)
* **Row-Grouped Reduced Operator (`applySparserSE3ReducedNormalOperatorRowGrouped`):** Extracts $\bar{Q}_c \in \mathbb{R}^{3N \times 3N}$ and $\bar{B} \in \mathbb{R}^{3N \times N_f}$ at problem construction (asserting Kronecker symmetry error `< 1e-11`, actual `1.60e-16`), reshapes $v \in \mathbb{R}^{9N} \to V_{\text{bar}} \in \mathbb{R}^{3N \times 3}$, and executes $\bar{Q}_c V_{\text{bar}} - \bar{B}(L_{\text{scalar}}^{-T} L_{\text{scalar}}^{-1}(\bar{B}^T V_{\text{bar}}))$.
* **Row-Grouped $4N \times 4N$ Preconditioner (`SparserSE3RowGroupedCholeskyPreconditioner`):** Builds $\bar{A} \in \mathbb{R}^{4M \times 4N}$, forms $\bar{M}_\mu = \bar{A}^T \bar{A} + \mu I_{4N}$ with the exact same Gershgorin bound $\mu$ as V1.1, factors once with `SimplicialLLT` + `AMDOrdering`, and solves 3 RHS simultaneously via `SparserSE3RowGroupedPreconditionerWorkspace`.
* **Runtime Toggles in `SparserSE3RTROptions`:** `use_row_grouped_operator` and `use_row_grouped_preconditioner` (default `false` so V1.1 remains intact for direct comparison).

---

## 3. Verified Parity & Benchmark Numbers (`parking-garage.g2o`)

**Build config:** `CMAKE_BUILD_TYPE=Release` (`-O3 -DNDEBUG`)  
**Unit tests (`ctest --test-dir prototypes/sparser_varpro/build`):** **8/8 passing (`0.08 s`)**, including strict `< 1e-14` relative error checks between V1.1 and V1.2 for both the operator and the $4N$ preconditioner.

### 4-Way Ablation on `parking-garage.g2o`
Command:
```bash
./prototypes/sparser_varpro/build/benchmark_sparser_varpro_se3_garage_full \
  data/se3/parking-garage.g2o <out.csv> [--preconditioned | --v12-op | --v12-precond | --v12]
