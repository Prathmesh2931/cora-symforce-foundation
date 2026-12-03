# SPARSER SE(2) Prototype — Implementation Details

**Repository branch:** `feat/sparser-varpro-se2`
**Development base observed during implementation:** `59091b1`
**Prototype location:** `prototypes/sparser_varpro/`
**Status:** Research prototype implemented; internal validation and City10000 experiment completed. Not yet a complete reproduction of every SPARSER experiment and not yet integrated into the production CORA optimizer.

---

## 1. Purpose and scope

This document records the implementation work carried out in the SPARSER SE(2) prototype. It is separate from the prototype `README.md`: the README should explain how to build and run the code, while this document records the mathematical components, implementation decisions, tests, experimental evidence, and remaining limitations.

The implementation follows the central variable-projection structure used by SPARSER:

1. Express the weighted pose-graph residual as a linear function of ambient rotation and translation variables.
2. Exploit the structure of the translation block to eliminate translations analytically.
3. Reuse sparse factorizations and apply the reduced operator without explicitly forming its generally dense Schur complement.
4. Optimize the remaining rotation variables on the product manifold \(SO(2)^n\), using pTCG inside an RTR outer loop.
5. Use a regularized sparse Cholesky preconditioner to reduce the work performed by pTCG.

The current scope is **SE(2)** and a restricted scalar-weight information model. The prototype is deliberately isolated under `prototypes/`; existing CORA production optimizer paths have not been replaced.

## 2. Original pose-graph residual and ambient linearization

For each pose \(i\), the state is

\[
T_i=(R_i,t_i),\qquad R_i\in SO(2),\quad t_i\in\mathbb R^2.
\]

For a relative measurement \((i,j)\), the prototype uses the weighted residual

\[
e_{ij}=\begin{bmatrix}
\sqrt{\kappa_{ij}}\,\operatorname{vec}(R_j-R_i\widetilde R_{ij})\\[2mm]
\sqrt{\tau_{ij}}\,(t_j-t_i-R_i\widetilde t_{ij})
\end{bmatrix}.
\]

Rotations are stored as four column-major ambient coefficients per pose. Translations are stored as two coefficients per pose. Stacking all edge residuals gives

\[
r=A_cX_c+A_fX_f,
\]

where \(A_c\) contains the rotation coefficients and \(A_f\) contains the translation coefficients.

For an edge, the local coefficient blocks are assembled from the Kronecker-product identities

\[
\operatorname{vec}(R_i\widetilde R_{ij})
=(\widetilde R_{ij}^{T}\otimes I_2)\operatorname{vec}(R_i),
\]

\[
R_i\widetilde t_{ij}
=(\widetilde t_{ij}^{T}\otimes I_2)\operatorname{vec}(R_i).
\]

The edge-level blocks have dimensions \(6\times8\) for \(A_c\) and \(6\times4\) for \(A_f\). Global assembly stacks the six residual rows per measurement and maps local pose coefficients into global pose-variable columns.

### Implemented files

- `include/cora_symforce/sparser_varpro_se2_edge.hpp`
- `src/sparser_varpro_se2_edge.cpp`
- `tests/test_sparser_varpro_se2_edge.cpp`
- `include/cora_symforce/sparser_varpro_se2_graph.hpp`
- `src/sparser_varpro_se2_graph.cpp`
- `tests/test_sparser_varpro_se2_graph.cpp`

### Validation

- Individual edge residuals were checked against the existing SymForce-generated residual implementation.
- Global sparse assembly was checked against the stacked edge reference residual.
- Tests cover global dimensions, sparse storage, shared pose indices, empty measurement graphs, and invalid measurement indices.
- A previously recorded global test had dimensions \(A_c:48\times20\), \(A_f:48\times10\), and relative residual discrepancy approximately \(3.96\times10^{-16}\).

## 3. Translation structure, gauge handling, and CR decomposition

The translation block is represented as

\[
A_f=CR.
\]

Here, \(C\) is a basis for the translation residual subspace and \(R\) maps the absolute translation variables into relative translation coordinates. Translation gauge freedom is handled component by component: one translation anchor is selected for each connected component of the graph's positive-translation-weight subgraph. The remaining translation coordinates are free variables.

The factorization module constructs \(C\) and \(R\), and verifies the identity \(A_f=CR\). With the anchor variables removed, the columns of \(C\) are linearly independent for the supported graph structure. Consequently,

\[
G=C^TC
\]

is symmetric positive definite and admits a sparse Cholesky factorization.

The implementation stores the factorization and the associated permutation using Eigen's sparse Cholesky convention

\[
PGP^T=LL^T.
\]

A solve with \(G\) is then performed by permuting the right-hand side, solving a lower-triangular system, solving an upper-triangular system, and applying the inverse permutation. The factorization itself is not repeated for each new rotation vector.

### Implemented files

- `include/cora_symforce/sparser_varpro_se2_translation.hpp`
- `src/sparser_varpro_se2_translation.cpp`
- `tests/test_sparser_varpro_se2_translation.cpp`

### Validation

The translation tests cover connected graphs, disconnected graphs, isolated poses, and cases with no positive translation constraints. Recorded checks include:

- `Af = C * R` reconstruction error equal to zero in the reported test cases.
- `G = L * L^T` relative error around \(1.56\times10^{-16}\) in a connected-graph test.
- Correct anchor selection for disconnected components.
- Rejection of invalid translation weights.

## 4. Reduced variable-projection objective

Starting from

\[
\min_{X_f}\|A_cX_c+A_fX_f\|^2
=\min_q\|A_cX_c+Cq\|^2,
\qquad q=RX_f,
\]

the normal equations in the free translation coordinates are

\[
C^T(A_cX_c+Cq)=0.
\]

Define the reusable quantities

\[
Q_c=A_c^TA_c,\qquad B=A_c^TC,\qquad G=C^TC.
\]

Then

\[
Gq=-B^TX_c,
\qquad
q^*=-G^{-1}B^TX_c.
\]

Substituting the optimal translation coordinates gives the reduced objective

\[
F(X_c)=X_c^TQ_sX_c,
\qquad
Q_s=Q_c-BG^{-1}B^T.
\]

The prototype **does not explicitly materialize** \(Q_s\). Instead, it implements the matrix-free product

\[
Q_sv=Q_cv-B\,\operatorname{solve}(G,B^Tv).
\]

The right-hand side changes with \(v\), but the sparse factors of \(G\) are reused. The Euclidean gradient and Hessian-vector product are

\[
\nabla F(X_c)=2Q_sX_c,
\qquad
H_E[v]=2Q_sv.
\]

The reduced module constructs and stores \(Q_c\), \(B\), the graph dimensions, and the translation factorization. The reduced operator, cost, gradient, Hessian-vector product, and anchor-fixed translation recovery are implemented as separate operations.

### Implemented files

- `include/cora_symforce/sparser_varpro_se2_reduced.hpp`
- `src/sparser_varpro_se2_reduced.cpp`
- `tests/test_sparser_varpro_se2_reduced.cpp`

### Validation

The reduced tests compare matrix-free products and objective/derivative evaluations against dense references on small graphs. They also check translation recovery and graphs without translation constraints. The recorded test suite passed.

## 5. Rotation manifold operations on \(SO(2)^n\)

The ambient rotation variable contains four entries per pose, but valid rotation blocks must satisfy

\[
R_i^TR_i=I_2,\qquad \det(R_i)=1.
\]

The rotation optimization is therefore performed on the product manifold

\[
\mathcal M=SO(2)^n.
\]

The prototype implements:

- Orthogonal projection of an ambient vector into the tangent space.
- Riemannian gradient from the projected Euclidean gradient.
- Embedded-manifold Riemannian Hessian-vector products.
- Exact SO(2) exponential-map retraction for each rotation block.
- Projection-based tangent vector transport.
- Frobenius product-metric inner products and norms.

The tangent projection for an individual rotation block is

\[
\Pi_R(G)=R\,\operatorname{skew}(R^TG).
\]

The implemented Hessian action uses the embedded-manifold correction

\[
\operatorname{Hess}f(X)[\eta]
=\Pi_X\left(H_E[\eta]
-\eta\,\operatorname{sym}(X^T\nabla_E f(X))\right),
\]

applied separately to the rotation blocks.

### Implemented files

- `include/cora_symforce/sparser_varpro_se2_manifold.hpp`
- `src/sparser_varpro_se2_manifold.cpp`
- `tests/test_sparser_varpro_se2_manifold.cpp`

### Validation

The tests check orthogonality and determinant preservation under retraction, tangent projection and idempotence, gradient directional derivatives, Hessian-vector products against finite differences, and tangent validity after projection transport. Recorded relative errors were approximately \(2.73\times10^{-11}\) for the gradient directional derivative and \(2.19\times10^{-11}\) for the Hessian-vector product.

## 6. Preconditioned truncated conjugate gradients (pTCG)

At a fixed RTR iterate, pTCG approximately solves the tangent-space trust-region problem

\[
\min_{\eta}\quad
\langle g,\eta\rangle+
\frac12\langle\eta,H[\eta]\rangle,
\qquad \|\eta\|\leq\Delta.
\]

The pTCG implementation accepts a Hessian-vector-product callback and an optional preconditioner callback. It does not require an explicitly assembled Hessian matrix.

The solver handles:

- Preconditioned CG residual and direction updates.
- Convergence based on residual norm.
- Trust-region boundary intersection.
- Negative or numerically non-positive curvature.
- Maximum-iteration termination.
- Predicted model reduction and step diagnostics.

The first version was tested independently with identity and diagonal preconditioners. The tests cover positive-definite convergence, boundary truncation, negative curvature, and immediate termination for a zero gradient.

### Implemented files

- `include/cora_symforce/sparser_varpro_ptcg.hpp`
- `src/sparser_varpro_ptcg.cpp`
- `tests/test_sparser_varpro_ptcg.cpp`

## 7. Regularized sparse Cholesky preconditioner

A second, distinct Cholesky factorization is used to precondition pTCG. The full coefficient matrix is formed conceptually as

\[
A=[A_c\;A_f],\qquad Q=A^TA.
\]

The prototype reconstructs \(A_f\) from the stored translation factors, builds the full sparse quadratic matrix, and regularizes it:

\[
Q_\mu=Q+\mu I=L_pL_p^T.
\]

The regularization is selected using a conservative Gershgorin upper bound on the largest eigenvalue and a requested condition-number target. The current default target is \(10^6\), and the implementation uses a safety margin when selecting \(\mu\).

For a reduced rotation-space right-hand side \(b\), the full-space solve uses zero padding:

\[
\bar b=\begin{bmatrix}b\\0\end{bmatrix},
\qquad z=Q_\mu^{-1}\bar b.
\]

The rotation block of \(z\) is then projected into the tangent space at the current rotation iterate before being returned to pTCG. The sparse Cholesky factors and permutation are stored and reused for repeated applications.

This is separate from the translation metric factorization \(G=C^TC\): the translation factorization enables variable projection, whereas the regularized full-space factorization is a preconditioner intended to reduce pTCG work.

### Implemented files

- `include/cora_symforce/sparser_varpro_preconditioner.hpp`
- `src/sparser_varpro_preconditioner.cpp`
- `tests/test_sparser_varpro_preconditioner.cpp`

### Validation

The sparse preconditioner application was compared against a dense reference solve. A recorded relative solve error was approximately \(2.84\times10^{-14}\). The small test reported a Gershgorin-based condition-number upper bound of 900,000 for a requested target of \(10^6\). Dimension validation and positive quadratic form checks also passed.

## 8. Riemannian trust-region (RTR) outer optimizer

The RTR implementation coordinates the reduced objective, manifold derivatives, pTCG solver, retraction, and acceptance logic.

At each outer iteration it:

1. Evaluates the Riemannian gradient at the current rotation estimate.
2. Defines a matrix-free Riemannian Hessian-vector-product callback at that fixed iterate.
3. Calls pTCG to compute a tangent-space step subject to the trust-region radius.
4. Retracts the step back onto \(SO(2)^n\).
5. Evaluates the candidate reduced objective and predicted model reduction.
6. Computes the actual-to-predicted reduction ratio.
7. Accepts or rejects the candidate and updates the trust-region radius.
8. Checks the gradient tolerance and termination conditions.

The optimizer supports identity preconditioning, a supplied callback, or the integrated regularized Cholesky preconditioner. The integrated Cholesky path constructs its factorization once per RTR solve and tangent-projects each preconditioner output before pTCG uses it.

A later numerical-stability adjustment computes actual reduction from the change in the eliminated residual rather than subtracting two nearly equal squared objective values. If

\[
r_{new}=r_{old}+\Delta r,
\]

then

\[
\|r_{old}\|^2-\|r_{new}\|^2
=-2r_{old}^T\Delta r-\|\Delta r\|^2.
\]

This uses the linearity of the reduced residual in the ambient rotation variable and avoids cancellation in the objective subtraction.

### Implemented files

- `include/cora_symforce/sparser_varpro_rtr.hpp`
- `src/sparser_varpro_rtr.cpp`
- `tests/test_sparser_varpro_rtr.cpp`

### Validation

Small synthetic pose-graph tests verified objective reduction, preservation of SO(2) rotations, convergence at an exact stationary solution, and successful optimization with regularized Cholesky preconditioning. The identity and preconditioned variants reached essentially the same final objective on the test graph.

## 9. Dataset adapter and benchmark runner

A strict g2o SE(2) reader and benchmark executable were added.

### Dataset adapter

Files:

- `include/cora_symforce/sparser_varpro_g2o_dataset.hpp`
- `src/sparser_varpro_g2o_dataset.cpp`

The reader supports `VERTEX_SE2`, `EDGE_SE2`, and `FIX` records. It creates deterministic internal pose indices from vertex IDs and checks edge references. It rejects unsupported information-matrix structures rather than silently discarding correlation or anisotropy.

**Current information-model restriction:** the underlying `RelativePoseMeasurement` stores scalar `tau` and `kappa`. The adapter currently accepts isotropic translational information with zero off-diagonal entries and maps

\[
\tau=(I_{11}+I_{22})/2,\qquad
\kappa=I_{33}/2.
\]

The rotational mapping is a local quadratic correspondence to the chordal rotation residual, not an exact finite-angle equivalence to the standard g2o angular residual. Therefore, results from this adapter must not be described as an exact match to arbitrary native g2o objectives.

### Benchmark executable

File:

- `src/benchmark_sparser_se2.cpp`

The runner loads a g2o dataset, constructs the global coefficient matrices, performs translation factorization and reduced setup, and runs identity and/or regularized-Cholesky RTR. It recovers the translations after optimization and checks that the recovered full residual cost agrees with the reduced objective.

The CSV records dataset, solver mode, graph dimensions, initial/final costs, gradient norm, RTR and pTCG iteration counts, convergence status, aggregate load/preprocessing/optimization/recovery times, total time, and reduced/full residual consistency error.

**Timing-instrumentation status:** a later attempt was made to split preprocessing into graph-assembly, translation-factorization, and reduced-setup times, and optimization into preconditioner-build and RTR-loop times. That patch did not apply to the active source: the source and CSV were inspected and still contained only aggregate `preprocess_ms` and `optimize_ms` fields. Thus, the current recorded CSVs do not contain the finer timing breakdown. The aggregate optimizer time includes preconditioner construction for the Cholesky configuration because the preconditioner is built inside the RTR call.

## 10. City10000 experiment

The current dataset file used was `data/city10000.g2o`, containing 10,000 poses and 20,687 measurements. The benchmark ran the same dataset and five deterministic perturbed initial estimates for both identity and regularized-Cholesky preconditioning.

The stable five-initialization experiment reported:

| Metric | Identity preconditioning | Regularized Cholesky |
|---|---:|---:|
| Converged trials | 5/5 | 5/5 |
| Median total runtime | 2.537 s | 1.992 s |
| Median pTCG iterations | 469 | 145 |
| Median RTR iterations | 12 | 12 |
| Median final objective | 511.9828 | 511.9828 |
| Median gradient norm | \(1.648\times10^{-10}\) | \(1.497\times10^{-10}\) |

For these five trials, the median total runtime with regularized Cholesky was approximately 21.5% lower than with identity preconditioning. The median pTCG iteration count was approximately 69.1% lower. Both variants converged on all five trials under the configured Riemannian-gradient tolerance.

These numbers support an internal comparison of two preconditioning configurations in this prototype. They do **not** establish a speedup over CORA's existing GN/LM/LDLT/Schur-PCG paths or over external solvers. The experiment also uses the current supported chordal/scalar-weight formulation and should be interpreted within that scope.

Relevant files observed during the experiment:

- `data/city10000.g2o`
- `results/sparser_city10000_stable.csv`
- `results/sparser_se2_phase_timing.csv` (despite its filename, this file has the older aggregate timing schema, not the finer stage-level timing schema)
- `results/city10000_inits/` (the five deterministic perturbed initialization files, if retained locally)
- `results/city10000_logs_stable/` (per-trial logs, if retained locally)

## 11. Dataset compatibility findings

The current loader successfully loaded and optimized City10000. Attempts to load `data/CSAIL.g2o` and `data/MIT.g2o` were rejected because the files contain correlated information-matrix entries that the scalar-weight SE(2) model cannot represent.

This rejection is intentional. Silently setting off-diagonal entries to zero or averaging anisotropic weights would change the optimization objective. Extending the formulation to support general information matrices requires a mathematical and implementation change, not merely relaxing the parser.

Additionally, the current chordal rotation residual is not identical to the native g2o angular residual for arbitrary finite angular errors. A fair comparison with native g2o or existing CORA solvers requires matching the objective, measurement weights, initialization, and stopping conditions.

## 12. What is deliberately not claimed

The current milestone should be described as a **working SPARSER-inspired SE(2) variable-projection prototype implementing the central reduction and RTR/pTCG optimization structure**. The following are not yet complete:

- General correlated and anisotropic information-matrix support for MIT/CSAIL.
- Exact objective equivalence to native g2o angular residuals for arbitrary finite errors.
- A fair benchmark against existing CORA GN, LM, SparseQR, LDLT, and Schur-PCG solvers using matched objectives and stopping criteria.
- Comprehensive peak-memory and scalability analysis across multiple datasets.
- Production integration into CORA's existing optimizer paths.
- Full reproduction of every experiment or implementation detail from the SPARSER paper.

## 13. Suggested pre-commit checklist

Before committing this prototype, verify the following locally:

1. Re-run the edge, graph, translation, reduced, manifold, pTCG, preconditioner, and RTR tests.
2. Re-run or inspect the stable five-initialization City10000 experiment and retain its CSV and logs.
3. Record the current compiler version, compiler flags, CPU, RAM, and Git revision for the benchmark report.
4. Confirm the CSV schema and do not label aggregate timing as stage-level timing.
5. Inspect `git diff --cached` and stage only the intended `prototypes/sparser_varpro/` content.
6. Keep unrelated modifications and `.bak` files outside this prototype commit.

## 14. Summary

The prototype now contains the following connected implementation path:

\[
\boxed{
\text{g2o SE(2) measurements}
\longrightarrow (A_c,A_f)
\longrightarrow A_f=CR
\longrightarrow (G,B,Q_c)
\longrightarrow Q_s\text{ matrix-free}
\longrightarrow SO(2)^n
\longrightarrow \text{pTCG/RTR}
}
\]

The translation metric factorization \(G=LL^T\) enables reusable translation elimination. A separate regularized factorization of the full quadratic matrix provides the pTCG preconditioner. The five-trial City10000 experiment provides initial evidence that the preconditioner reduces inner CG work and median runtime in the current prototype.

The next research phase should focus on mathematical preparation, extending the information-matrix formulation for MIT/CSAIL, and fair comparisons against existing solver baselines. Those items remain future work rather than completed results.
