#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cora_symforce {

Eigen::VectorXd
SparserSE3RegularizedCholeskyPreconditioner::apply(
    const Eigen::VectorXd& rhs) const {

    if (rhs.size() != constrained_dimension) {
        throw std::invalid_argument(
            "SE3 preconditioner: incorrect reduced RHS dimension.");
    }

    if (!rhs.allFinite()) {
        throw std::invalid_argument(
            "SE3 preconditioner: non-finite RHS.");
    }

    if (constrained_dimension <= 0 ||
        full_dimension < constrained_dimension ||
        L.rows() != full_dimension ||
        L.cols() != full_dimension ||
        Lt.rows() != full_dimension ||
        Lt.cols() != full_dimension ||
        permutation.size() != full_dimension) {

        throw std::logic_error(
            "SE3 preconditioner: factorization is not initialized.");
    }

    // Bottom-padding:
    //
    // [rhs_reduced; 0]
    Eigen::VectorXd padded_rhs =
        Eigen::VectorXd::Zero(full_dimension);

    padded_rhs.head(constrained_dimension) = rhs;

    // Eigen sparse Cholesky convention:
    //
    // P Q_mu P^T = L L^T
    const Eigen::VectorXd permuted_rhs =
        permutation * padded_rhs;

    const Eigen::VectorXd forward =
        L.triangularView<Eigen::Lower>().solve(
            permuted_rhs);

    const Eigen::VectorXd backward =
        Lt.triangularView<Eigen::Upper>().solve(
            forward);

    const Eigen::VectorXd full_solution =
        permutation.transpose() * backward;

    if (!full_solution.allFinite()) {
        throw std::runtime_error(
            "SE3 preconditioner: non-finite solution.");
    }

    return full_solution.head(constrained_dimension);
}


SparserSE3RegularizedCholeskyPreconditioner
buildSparserSE3RegularizedCholeskyPreconditioner(
    const SparserSE3ReducedProblem& problem,
    double max_condition_number) {

    using SparseMatrix =
        SparserSE3RegularizedCholeskyPreconditioner::SparseMatrix;

    using StorageIndex =
        SparserSE3RegularizedCholeskyPreconditioner::StorageIndex;

    using Triplet = Eigen::Triplet<double, StorageIndex>;

    if (!(max_condition_number > 1.0) ||
        !std::isfinite(max_condition_number)) {

        throw std::invalid_argument(
            "SE3 preconditioner: condition-number target must exceed one.");
    }

    const SparseMatrix& Ac = problem.Ac;

    // Reconstruct Af from the translation factorization.
    // Af = C R.
    SparseMatrix Af =
        problem.translation.C * problem.translation.R;

    if (Ac.rows() <= 0 ||
        Ac.rows() != Af.rows() ||
        Ac.cols() <= 0 ||
        Af.cols() <= 0) {

        throw std::invalid_argument(
            "SE3 preconditioner: inconsistent Ac/Af dimensions.");
    }

    const int nc = static_cast<int>(Ac.cols());
    const int nf = static_cast<int>(Af.cols());
    const int nfull = nc + nf;

    // Construct A = [Ac Af].
    std::vector<Triplet> triplets;

    triplets.reserve(
        static_cast<std::size_t>(
            Ac.nonZeros() + Af.nonZeros()));

    for (StorageIndex outer = 0;
         outer < Ac.outerSize();
         ++outer) {

        for (SparseMatrix::InnerIterator it(Ac, outer);
             it; ++it) {

            triplets.emplace_back(
                it.row(), it.col(), it.value());
        }
    }

    for (StorageIndex outer = 0;
         outer < Af.outerSize();
         ++outer) {

        for (SparseMatrix::InnerIterator it(Af, outer);
             it; ++it) {

            triplets.emplace_back(
                it.row(), nc + it.col(), it.value());
        }
    }

    SparseMatrix A(Ac.rows(), nfull);

    A.setFromTriplets(
        triplets.begin(), triplets.end());

    A.makeCompressed();

    // Q = A^T A.
    SparseMatrix Q = A.transpose() * A;

    // Ensure numerical symmetry.
    SparseMatrix Qt = Q.transpose();

    Q = Q + Qt;
    Q *= 0.5;

    Q.makeCompressed();

    // Gershgorin bound on the largest eigenvalue.
    Eigen::VectorXd row_sums =
        Eigen::VectorXd::Zero(Q.rows());

    for (StorageIndex outer = 0;
         outer < Q.outerSize();
         ++outer) {

        for (SparseMatrix::InnerIterator it(Q, outer);
             it; ++it) {

            row_sums(it.row()) += std::abs(it.value());
        }
    }

    const double spectral_bound =
        row_sums.size() == 0
            ? 0.0
            : row_sums.maxCoeff();

    if (!std::isfinite(spectral_bound) ||
        spectral_bound < 0.0) {

        throw std::runtime_error(
            "SE3 preconditioner: invalid spectral bound.");
    }

    // Select a target strictly between 1 and the requested
    // condition-number limit.
    const double target =
        1.0 + 0.9 * (max_condition_number - 1.0);

    const double scale_floor =
        std::numeric_limits<double>::epsilon() *
        std::max(1.0, spectral_bound);

    const double mu = std::max(
        spectral_bound / (target - 1.0),
        scale_floor);

    if (!(mu > 0.0) || !std::isfinite(mu)) {
        throw std::runtime_error(
            "SE3 preconditioner: invalid regularization.");
    }

    // Q_mu = Q + mu I.
    for (int i = 0; i < nfull; ++i) {
        Q.coeffRef(i, i) += mu;
    }

    Q.makeCompressed();

    Eigen::SimplicialLLT<
        SparseMatrix,
        Eigen::Lower,
        Eigen::AMDOrdering<StorageIndex>> solver;

    solver.compute(Q);

    if (solver.info() != Eigen::Success) {
        throw std::runtime_error(
            "SE3 preconditioner: sparse Cholesky factorization failed.");
    }

    SparserSE3RegularizedCholeskyPreconditioner result;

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
