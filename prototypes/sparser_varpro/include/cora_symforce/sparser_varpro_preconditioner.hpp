#pragma once

#include "cora_symforce/sparser_varpro_se2_reduced.hpp"

#include <Eigen/Core>
#include <Eigen/SparseCore>

namespace cora_symforce {

/**
 * Regularized Cholesky preconditioner for the full quadratic matrix:
 *
 *     A = [Ac Af]
 *     Q = A^T A
 *     Q_mu = Q + mu I = L L^T
 *
 * The reduced variable occupies the first constrained_dimension
 * entries. To apply the reduced preconditioner:
 *
 *     rhs_full = [rhs_reduced; 0]
 *     solution_full = Q_mu^{-1} rhs_full
 *     solution_reduced = solution_full.head(constrained_dimension)
 *
 * The resulting reduced operator is SPD. For manifold optimization,
 * its output must subsequently be projected onto the current tangent
 * space before being passed to pTCG.
 */
struct SparserSE2RegularizedCholeskyPreconditioner {
    using SparseMatrix = SparserSE2ReducedProblem::SparseMatrix;
    using StorageIndex = SparseMatrix::StorageIndex;
    using Permutation = Eigen::PermutationMatrix<
        Eigen::Dynamic, Eigen::Dynamic, StorageIndex>;

    SparseMatrix L;
    SparseMatrix Lt;
    Permutation permutation;

    int constrained_dimension = 0;
    int full_dimension = 0;

    double regularization = 0.0;
    double spectral_upper_bound = 0.0;
    double condition_number_upper_bound = 0.0;

    Eigen::VectorXd apply(const Eigen::VectorXd& rhs) const;
};

/**
 * Build the paper-aligned regularized Cholesky preconditioner.
 *
 * The regularization is selected conservatively from a Gershgorin
 * upper bound on lambda_max(Q), with a target condition number
 * strictly below max_condition_number.
 *
 * The full sparse matrix Q is factored only once during construction.
 */
SparserSE2RegularizedCholeskyPreconditioner
buildSparserSE2RegularizedCholeskyPreconditioner(
    const SparserSE2ReducedProblem& problem,
    double max_condition_number = 1e6);

}  // namespace cora_symforce
