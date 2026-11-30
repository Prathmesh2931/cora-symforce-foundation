#pragma once

#include "cora_symforce/sparser_varpro_se3_reduced.hpp"

#include <Eigen/Core>
#include <Eigen/SparseCore>

namespace cora_symforce {

struct SparserSE3RegularizedCholeskyPreconditioner {
    using SparseMatrix = SparserSE3ReducedProblem::SparseMatrix;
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
 * Build a regularized Cholesky preconditioner from:
 *
 *   A = [Ac Af]
 *   Q = A^T A
 *   Q_mu = Q + mu I
 *
 * Application uses bottom-padding:
 *
 *   rhs_full = [rhs_reduced; 0]
 *
 * The returned vector contains the first 9*n rotational entries.
 *
 * The returned ambient vector must be projected onto the current
 * SO(3) tangent space before being used by PTCG.
 */
SparserSE3RegularizedCholeskyPreconditioner
buildSparserSE3RegularizedCholeskyPreconditioner(
    const SparserSE3ReducedProblem& problem,
    double max_condition_number = 1e6);

}  // namespace cora_symforce
