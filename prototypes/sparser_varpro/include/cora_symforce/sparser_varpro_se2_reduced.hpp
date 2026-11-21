#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "cora_symforce/sparser_varpro_se2_translation.hpp"

namespace cora_symforce {

/**
 * Reduced variable-projection problem.
 *
 * Original residual:
 *
 *     r = Ac * Xc + Af * Xf
 *
 * Translation factorization:
 *
 *     Af = C * R
 *
 * Reduced quantities:
 *
 *     Qc = Ac^T * Ac
 *     B  = Ac^T * C
 *     G  = C^T * C
 *
 * Reduced normal operator:
 *
 *     Qs * v = Qc * v - B * solve(G, B^T * v)
 *
 * Qs is NEVER explicitly materialized.
 *
 * The stored Qc and B are sparse.
 * The solve with G uses the previously computed sparse Cholesky.
 *
 * Objective convention:
 *
 *     F(Xc) = min_Xf ||Ac*Xc + Af*Xf||^2
 *
 * Euclidean ambient gradient:
 *
 *     grad F = 2 * Qs * Xc
 *
 * Euclidean ambient Hessian-vector product:
 *
 *     H*v = 2 * Qs * v
 *
 * Rotation manifold constraints are not enforced by this module.
 * They belong to the later optimizer integration.
 */
struct SparserSE2ReducedProblem {
    using SparseMatrix = SparserSE2SparseMatrix;

    SparseMatrix Ac;
    SparseMatrix Qc;
    SparseMatrix B;

    SparserSE2TranslationFactorization translation;

    int num_rotation_variables = 0;
    int num_residual_rows = 0;
};

/**
 * Build Qc and B from the validated global assembly and
 * translation factorization.
 *
 *     Qc = Ac^T Ac
 *     B  = Ac^T C
 */
SparserSE2ReducedProblem buildSparserSE2ReducedProblem(
    const SparserSE2GraphAssembly& assembly,
    const SparserSE2TranslationFactorization& translation);

/**
 * Solve:
 *
 *     G * x = rhs
 *
 * using the stored permutation and sparse triangular factors.
 *
 * Eigen's factorization convention:
 *
 *     P * G * P^T = L * L^T
 */
Eigen::VectorXd solveSparserSE2TranslationMetric(
    const SparserSE2TranslationFactorization& translation,
    const Eigen::VectorXd& rhs);

/**
 * Apply the exact reduced normal operator:
 *
 *     Qs * v = Qc*v - B*G^{-1}*B^T*v
 *
 * The reduced matrix Qs is never formed.
 */
Eigen::VectorXd applySparserSE2ReducedNormalOperator(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& v);

/**
 * Evaluate:
 *
 *     F(Xc) = min_Xf ||Ac*Xc + Af*Xf||^2
 *
 * using the projected residual.
 */
double evaluateSparserSE2ReducedSquaredCost(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

/**
 * Euclidean ambient gradient of the squared residual objective:
 *
 *     grad F(Xc) = 2 * Qs * Xc
 *
 * This is not yet the SO(2)-manifold-projected gradient.
 */
Eigen::VectorXd evaluateSparserSE2ReducedGradient(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

/**
 * Euclidean ambient Hessian-vector product:
 *
 *     H*v = 2 * Qs * v
 */
Eigen::VectorXd applySparserSE2ReducedHessian(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& v);

/**
 * Recover an optimal translation representative for a given Xc.
 *
 * The returned full translation vector uses the global ordering:
 *
 *     [tx0, ty0, tx1, ty1, ...]
 *
 * One anchor translation per connected component is set to zero.
 * This selects one representative from the translation-gauge
 * equivalence class.
 */
Eigen::VectorXd recoverSparserSE2AnchorFixedTranslations(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

}  // namespace cora_symforce
