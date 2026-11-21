#include "cora_symforce/sparser_varpro_preconditioner.hpp"

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cora_symforce {

Eigen::VectorXd
SparserSE2RegularizedCholeskyPreconditioner::apply(
    const Eigen::VectorXd& rhs) const {

    if (rhs.size() != constrained_dimension) {
        throw std::invalid_argument(
            "Preconditioner RHS has an incorrect reduced dimension");
    }

    if (!rhs.allFinite()) {
        throw std::invalid_argument(
            "Preconditioner RHS contains non-finite values");
    }

    if (L.rows() != full_dimension ||
        L.cols() != full_dimension ||
        Lt.rows() != full_dimension ||
        Lt.cols() != full_dimension ||
        permutation.size() != full_dimension) {
        throw std::logic_error(
            "Preconditioner factorization is not initialized correctly");
    }

    // Paper's bottom-padding construction: [rhs_reduced; 0].
    Eigen::VectorXd padded_rhs =
        Eigen::VectorXd::Zero(full_dimension);

    padded_rhs.head(constrained_dimension) = rhs;

    // Eigen's sparse Cholesky convention:
    // P Q_mu P^T = L L^T.
    const Eigen::VectorXd permuted_rhs =
        permutation * padded_rhs;

    const Eigen::VectorXd forward =
        L.triangularView<Eigen::Lower>().solve(permuted_rhs);

    const Eigen::VectorXd permuted_solution =
        Lt.triangularView<Eigen::Upper>().solve(forward);

    const Eigen::VectorXd full_solution =
        permutation.transpose() * permuted_solution;

    if (!full_solution.allFinite()) {
        throw std::runtime_error(
            "Preconditioner solve produced non-finite values");
    }

    return full_solution.head(constrained_dimension);
}

SparserSE2RegularizedCholeskyPreconditioner
buildSparserSE2RegularizedCholeskyPreconditioner(
    const SparserSE2ReducedProblem& problem,
    double max_condition_number) {

    using SparseMatrix = SparserSE2ReducedProblem::SparseMatrix;
    using StorageIndex = SparseMatrix::StorageIndex;
    using Triplet = Eigen::Triplet<double, StorageIndex>;

    if (!(max_condition_number > 1.0) ||
        !std::isfinite(max_condition_number)) {
        throw std::invalid_argument(
            "Preconditioner condition-number target must exceed one");
    }

    const SparseMatrix& Ac = problem.Ac;

    // Reconstruct Af from the validated CR factorization.
    // Af = C R. This preserves the original full-variable formulation.
    SparseMatrix Af =
        problem.translation.C * problem.translation.R;

    if (Ac.rows() != Af.rows() ||
        Ac.cols() <= 0 ||
        Af.cols() <= 0) {
        throw std::invalid_argument(
            "Preconditioner received inconsistent Ac/Af dimensions");
    }

    const int nc = static_cast<int>(Ac.cols());
    const int nf = static_cast<int>(Af.cols());
    const int nfull = nc + nf;

    // Construct the sparse horizontal concatenation A = [Ac Af].
    std::vector<Triplet> triplets;
    triplets.reserve(
        static_cast<std::size_t>(Ac.nonZeros() + Af.nonZeros()));

    for (StorageIndex outer = 0; outer < Ac.outerSize(); ++outer) {
        for (SparseMatrix::InnerIterator it(Ac, outer); it; ++it) {
            triplets.emplace_back(it.row(), it.col(), it.value());
        }
    }

    for (StorageIndex outer = 0; outer < Af.outerSize(); ++outer) {
        for (SparseMatrix::InnerIterator it(Af, outer); it; ++it) {
            triplets.emplace_back(
                it.row(), nc + it.col(), it.value());
        }
    }

    SparseMatrix A(Ac.rows(), nfull);
    A.setFromTriplets(triplets.begin(), triplets.end());
    A.makeCompressed();

    // Full original quadratic matrix, not the reduced Schur operator.
    SparseMatrix Q = A.transpose() * A;

    // Remove insignificant asymmetry from floating-point sparse products.
    SparseMatrix Qt = Q.transpose();
    Q = Q + Qt;
    Q *= 0.5;
    Q.makeCompressed();

    // Gershgorin bound:
    // lambda_max(Q) <= max_i sum_j |Q_ij|.
    Eigen::VectorXd row_sums =
        Eigen::VectorXd::Zero(Q.rows());

    for (StorageIndex outer = 0; outer < Q.outerSize(); ++outer) {
        for (SparseMatrix::InnerIterator it(Q, outer); it; ++it) {
            row_sums(it.row()) += std::abs(it.value());
        }
    }

    const double spectral_bound =
        row_sums.size() == 0 ? 0.0 : row_sums.maxCoeff();

    if (!std::isfinite(spectral_bound) || spectral_bound < 0.0) {
        throw std::runtime_error(
            "Could not estimate the quadratic matrix spectral bound");
    }

    // Leave a 10% margin below the requested condition-number limit.
    const double target = 0.9 * max_condition_number;

    const double scale_floor =
        std::numeric_limits<double>::epsilon() *
        std::max(1.0, spectral_bound);

    const double mu = std::max(
        spectral_bound / (target - 1.0),
        scale_floor);

    if (!(mu > 0.0) || !std::isfinite(mu)) {
        throw std::runtime_error(
            "Invalid regularization selected for preconditioner");
    }

    // Q_mu = Q + mu I.
    for (int i = 0; i < nfull; ++i) {
        Q.coeffRef(i, i) += mu;
    }
    Q.makeCompressed();

    Eigen::SimplicialLLT<
        SparseMatrix, Eigen::Lower, Eigen::AMDOrdering<StorageIndex>>
        solver;

    solver.compute(Q);

    if (solver.info() != Eigen::Success) {
        throw std::runtime_error(
            "Sparse Cholesky factorization of Q + mu I failed");
    }

    SparserSE2RegularizedCholeskyPreconditioner result;

    result.L = solver.matrixL();
    result.Lt = result.L.transpose();
    result.permutation = solver.permutationP();

    result.constrained_dimension = nc;
    result.full_dimension = nfull;

    result.regularization = mu;
    result.spectral_upper_bound = spectral_bound;
    result.condition_number_upper_bound =
        (spectral_bound + mu) / mu;

    return result;
}

}  // namespace cora_symforce
