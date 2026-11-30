#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "cora_symforce/sparser_varpro_se3_translation.hpp"

namespace cora_symforce {

/**
 * SE(3) matrix-free variable-projection problem.
 *
 * Original objective:
 *
 *   F(Xc, Xf) = ||Ac Xc + Af Xf||^2
 *
 * Translation factorization:
 *
 *   Af = C R
 *
 * Reduced quantities:
 *
 *   Qc = Ac^T Ac
 *   B  = Ac^T C
 *   G  = C^T C
 *
 * Reduced normal operator:
 *
 *   Qs v = Qc v - B solve(G, B^T v)
 *
 * Qs is never explicitly constructed.
 */
struct SparserSE3ReducedProblem {
    using SparseMatrix = SparserSE3SparseMatrix;

    SparseMatrix Ac;
    SparseMatrix Qc;
    SparseMatrix B;

    SparserSE3TranslationFactorization translation;

    int num_rotation_variables = 0;
    int num_residual_rows = 0;
};

/**
 * Construct Qc and B from global graph assembly and
 * a previously validated translation factorization.
 *
 * Qc = Ac^T Ac
 * B  = Ac^T C
 */
SparserSE3ReducedProblem buildSparserSE3ReducedProblem(
    const SparserSE3GraphAssembly& assembly,
    const SparserSE3TranslationFactorization& translation);

/**
 * Solve G x = rhs using the stored permutation and
 * sparse Cholesky triangular factors.
 *
 * P G P^T = L L^T
 */
Eigen::VectorXd solveSparserSE3TranslationMetric(
    const SparserSE3TranslationFactorization& translation,
    const Eigen::VectorXd& rhs);

/**
 * Apply:
 *
 * Qs v = Qc v - B G^-1 B^T v
 *
 * No explicit reduced matrix is created.
 */
Eigen::VectorXd applySparserSE3ReducedNormalOperator(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v);

/**
 * Evaluate the reduced squared objective:
 *
 * F(Xc) = min_Xf ||Ac Xc + Af Xf||^2
 *
 * Uses the optimal anchor-relative translation solution.
 */
double evaluateSparserSE3ReducedSquaredCost(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

/**
 * Euclidean ambient gradient:
 *
 * grad F(Xc) = 2 Qs Xc
 */
Eigen::VectorXd evaluateSparserSE3ReducedGradient(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

/**
 * Euclidean ambient Hessian-vector product:
 *
 * H v = 2 Qs v
 */
Eigen::VectorXd applySparserSE3ReducedHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v);

/**
 * Recover the anchor-fixed optimal translations.
 *
 * Translation of every component anchor is set to zero.
 * Non-anchor translations equal their optimal relative coordinates.
 */
Eigen::VectorXd recoverSparserSE3AnchorFixedTranslations(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

}  // namespace cora_symforce
