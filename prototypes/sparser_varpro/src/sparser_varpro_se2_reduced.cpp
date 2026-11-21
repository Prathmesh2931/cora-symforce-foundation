#include "cora_symforce/sparser_varpro_se2_reduced.hpp"

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cora_symforce {
namespace {

using SparseMatrix = SparserSE2SparseMatrix;

void validateRotationVector(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& x) {

    if (x.size() != problem.num_rotation_variables) {
        throw std::invalid_argument(
            "Reduced problem: Xc has an incorrect dimension.");
    }

    if (!x.allFinite()) {
        throw std::invalid_argument(
            "Reduced problem: Xc contains non-finite values.");
    }
}

}  // namespace

SparserSE2ReducedProblem buildSparserSE2ReducedProblem(
    const SparserSE2GraphAssembly& assembly,
    const SparserSE2TranslationFactorization& translation) {

    if (assembly.Ac.rows() != translation.C.rows()) {
        throw std::invalid_argument(
            "Reduced problem: Ac and C row dimensions do not match.");
    }

    if (assembly.Ac.cols() != 4 * translation.num_poses) {
        throw std::invalid_argument(
            "Reduced problem: Ac rotation dimension is inconsistent.");
    }

    if (translation.G.rows() != translation.C.cols() ||
        translation.G.cols() != translation.C.cols()) {
        throw std::invalid_argument(
            "Reduced problem: translation metric dimensions are inconsistent.");
    }

    if (translation.C.cols() > 0 &&
        !translation.cholesky_computed) {
        throw std::invalid_argument(
            "Reduced problem: translation Cholesky factor is unavailable.");
    }

    SparserSE2ReducedProblem result;

    result.Ac = assembly.Ac;
    result.translation = translation;

    result.num_rotation_variables =
        static_cast<int>(assembly.Ac.cols());

    result.num_residual_rows =
        static_cast<int>(assembly.Ac.rows());

    // Qc = Ac^T * Ac.
    result.Qc = result.Ac.transpose() * result.Ac;
    result.Qc.makeCompressed();

    // B = Ac^T * C.
    result.B = result.Ac.transpose() * result.translation.C;
    result.B.makeCompressed();

    return result;
}

Eigen::VectorXd solveSparserSE2TranslationMetric(
    const SparserSE2TranslationFactorization& translation,
    const Eigen::VectorXd& rhs) {

    const int dimension =
        static_cast<int>(translation.G.rows());

    if (rhs.size() != dimension) {
        throw std::invalid_argument(
            "Translation metric solve: RHS dimension mismatch.");
    }

    if (!rhs.allFinite()) {
        throw std::invalid_argument(
            "Translation metric solve: RHS contains non-finite values.");
    }

    if (dimension == 0) {
        return Eigen::VectorXd(0);
    }

    if (!translation.cholesky_computed) {
        throw std::runtime_error(
            "Translation metric solve: Cholesky is not available.");
    }

    if (translation.L.rows() != dimension ||
        translation.L.cols() != dimension ||
        translation.permutationP.size() != dimension) {
        throw std::invalid_argument(
            "Translation metric solve: stored factorization dimensions mismatch.");
    }

    /*
     * Stored convention:
     *
     *     P * G * P^T = L * L^T
     *
     * Solve G*x = rhs.
     *
     * Let y = P*x.
     *
     * Then:
     *
     *     L*L^T*y = P*rhs
     *
     * Finally:
     *
     *     x = P^T*y
     */

    const Eigen::VectorXd permuted_rhs =
        translation.permutationP * rhs;

    Eigen::VectorXd intermediate =
        translation.L
            .triangularView<Eigen::Lower>()
            .solve(permuted_rhs);

    const SparseMatrix LT =
        SparseMatrix(translation.L.transpose());

    Eigen::VectorXd permuted_solution =
        LT.triangularView<Eigen::Upper>().solve(intermediate);

    Eigen::VectorXd solution =
        translation.permutationP.transpose() *
        permuted_solution;

    if (!solution.allFinite()) {
        throw std::runtime_error(
            "Translation metric solve produced non-finite values.");
    }

    return solution;
}

Eigen::VectorXd applySparserSE2ReducedNormalOperator(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& v) {

    validateRotationVector(problem, v);

    // First term: Qc * v.
    const Eigen::VectorXd base =
        problem.Qc * v;

    // Second term:
    // B * solve(G, B^T * v).
    const Eigen::VectorXd reduced_rhs =
        problem.B.transpose() * v;

    const Eigen::VectorXd metric_solution =
        solveSparserSE2TranslationMetric(
            problem.translation, reduced_rhs);

    const Eigen::VectorXd correction =
        problem.B * metric_solution;

    return base - correction;
}

double evaluateSparserSE2ReducedSquaredCost(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    validateRotationVector(problem, Xc);

    // a = Ac * Xc.
    const Eigen::VectorXd ambient_residual =
        problem.Ac * Xc;

    // z* = G^{-1} * C^T * a.
    const Eigen::VectorXd projection_rhs =
        problem.translation.C.transpose() * ambient_residual;

    const Eigen::VectorXd z =
        solveSparserSE2TranslationMetric(
            problem.translation, projection_rhs);

    // Project out the free-translation subspace.
    const Eigen::VectorXd minimized_residual =
        ambient_residual - problem.translation.C * z;

    return minimized_residual.squaredNorm();
}

Eigen::VectorXd evaluateSparserSE2ReducedGradient(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    validateRotationVector(problem, Xc);

    return 2.0 *
        applySparserSE2ReducedNormalOperator(problem, Xc);
}

Eigen::VectorXd applySparserSE2ReducedHessian(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& v) {

    validateRotationVector(problem, v);

    return 2.0 *
        applySparserSE2ReducedNormalOperator(problem, v);
}

Eigen::VectorXd recoverSparserSE2AnchorFixedTranslations(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    validateRotationVector(problem, Xc);

    const auto& factorization = problem.translation;

    // z* = -G^{-1} * B^T * Xc.
    const Eigen::VectorXd reduced_translation =
        -solveSparserSE2TranslationMetric(
            factorization,
            problem.B.transpose() * Xc);

    const int n = factorization.num_poses;

    // Choose the gauge where every component anchor is at zero.
    Eigen::VectorXd Xf =
        Eigen::VectorXd::Zero(2 * n);

    for (int pose = 0; pose < n; ++pose) {
        const int reduced_base =
            factorization.reduced_col_by_pose[
                static_cast<std::size_t>(pose)];

        if (reduced_base < 0) {
            continue;
        }

        Xf.segment<2>(2 * pose) =
            reduced_translation.segment<2>(reduced_base);
    }

    return Xf;
}

}  // namespace cora_symforce
