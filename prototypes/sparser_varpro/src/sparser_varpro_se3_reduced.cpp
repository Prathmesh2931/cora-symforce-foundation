#include "cora_symforce/sparser_varpro_se3_reduced.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <Eigen/SparseCholesky>

namespace cora_symforce {
namespace {

void validateReducedProblem(
    const SparserSE3ReducedProblem& problem) {

    const auto& translation = problem.translation;

    if (problem.Ac.rows() != problem.num_residual_rows ||
        problem.Ac.cols() != problem.num_rotation_variables) {
        throw std::invalid_argument(
            "SE3 reduced problem: inconsistent Ac dimensions.");
    }

    if (problem.Qc.rows() != problem.num_rotation_variables ||
        problem.Qc.cols() != problem.num_rotation_variables) {
        throw std::invalid_argument(
            "SE3 reduced problem: inconsistent Qc dimensions.");
    }

    if (problem.B.rows() != problem.num_rotation_variables ||
        problem.B.cols() != translation.C.cols()) {
        throw std::invalid_argument(
            "SE3 reduced problem: inconsistent B dimensions.");
    }

    if (translation.C.rows() != problem.num_residual_rows ||
        translation.G.rows() != translation.C.cols() ||
        translation.G.cols() != translation.C.cols()) {
        throw std::invalid_argument(
            "SE3 reduced problem: inconsistent translation dimensions.");
    }
}

void validateRotationVector(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& vector,
    const char* operation) {

    if (vector.size() != problem.num_rotation_variables) {
        throw std::invalid_argument(
            std::string("SE3 reduced problem: invalid vector size in ") +
            operation + ".");
    }

    if (!vector.allFinite()) {
        throw std::invalid_argument(
            std::string("SE3 reduced problem: non-finite vector in ") +
            operation + ".");
    }
}

}  // namespace

SparserSE3ReducedProblem buildSparserSE3ReducedProblem(
    const SparserSE3GraphAssembly& assembly,
    const SparserSE3TranslationFactorization& translation) {

    if (assembly.num_poses < 0 || assembly.num_edges < 0 ||
        translation.num_poses != assembly.num_poses ||
        translation.num_edges != assembly.num_edges) {
        throw std::invalid_argument(
            "SE3 reduced problem: graph and translation metadata mismatch.");
    }

    const int expected_rows = 12 * assembly.num_edges;
    const int expected_rotation_columns = 9 * assembly.num_poses;

    if (assembly.Ac.rows() != expected_rows ||
        assembly.Ac.cols() != expected_rotation_columns ||
        translation.C.rows() != expected_rows ||
        translation.G.rows() != translation.C.cols() ||
        translation.G.cols() != translation.C.cols()) {
        throw std::invalid_argument(
            "SE3 reduced problem: invalid input matrix dimensions.");
    }

    if (!std::isfinite(translation.factorization_relative_error)) {
        throw std::invalid_argument(
            "SE3 reduced problem: invalid translation factorization error.");
    }

    if (translation.G.rows() > 0 &&
        (!translation.cholesky_computed ||
         translation.L.rows() != translation.G.rows() ||
         translation.L.cols() != translation.G.cols() ||
         translation.permutationP.size() != translation.G.rows())) {
        throw std::invalid_argument(
            "SE3 reduced problem: missing or inconsistent Cholesky factors.");
    }

    SparserSE3ReducedProblem problem;

    problem.Ac = assembly.Ac;
    problem.Ac.makeCompressed();

    problem.translation = translation;

    problem.num_rotation_variables = expected_rotation_columns;
    problem.num_residual_rows = expected_rows;

    // Qc = Ac^T Ac.
    problem.Qc = problem.Ac.transpose() * problem.Ac;
    problem.Qc.makeCompressed();

    // B = Ac^T C.
    problem.B = problem.Ac.transpose() * problem.translation.C;
    problem.B.makeCompressed();

    validateReducedProblem(problem);

    return problem;
}

Eigen::VectorXd solveSparserSE3TranslationMetric(
    const SparserSE3TranslationFactorization& translation,
    const Eigen::VectorXd& rhs) {

    const Eigen::Index dimension = translation.G.rows();

    if (translation.G.cols() != dimension ||
        translation.L.rows() != dimension ||
        translation.L.cols() != dimension) {
        throw std::invalid_argument(
            "SE3 translation solve: inconsistent factor dimensions.");
    }

    if (rhs.size() != dimension) {
        throw std::invalid_argument(
            "SE3 translation solve: right-hand-side dimension mismatch.");
    }

    if (!rhs.allFinite()) {
        throw std::invalid_argument(
            "SE3 translation solve: non-finite right-hand side.");
    }

    if (dimension == 0) {
        return Eigen::VectorXd(0);
    }

    if (!translation.cholesky_computed ||
        translation.permutationP.size() != dimension) {
        throw std::logic_error(
            "SE3 translation solve: Cholesky factors are unavailable.");
    }

    // P G P^T = L L^T
    //
    // Solve:
    // L u = P rhs
    // L^T y = u
    // x = P^T y

    const Eigen::VectorXd permuted_rhs =
        translation.permutationP * rhs;

    const Eigen::VectorXd forward =
        translation.L.triangularView<Eigen::Lower>().solve(
            permuted_rhs);

    const Eigen::VectorXd backward =
        translation.L.transpose()
            .triangularView<Eigen::Upper>().solve(forward);

    const Eigen::VectorXd solution =
        translation.permutationP.transpose() * backward;

    if (!solution.allFinite()) {
        throw std::runtime_error(
            "SE3 translation solve: non-finite solution.");
    }

    return solution;
}

Eigen::VectorXd applySparserSE3ReducedNormalOperator(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v) {

    validateReducedProblem(problem);
    validateRotationVector(problem, v, "reduced operator");

    // First term: Qc v.
    const Eigen::VectorXd qcv = problem.Qc * v;

    // Translation coupling: B^T v.
    const Eigen::VectorXd rhs = problem.B.transpose() * v;

    // Eliminate translation variables through sparse solves.
    const Eigen::VectorXd z =
        solveSparserSE3TranslationMetric(
            problem.translation, rhs);

    // Final product: Qc v - B z.
    return qcv - problem.B * z;
}

double evaluateSparserSE3ReducedSquaredCost(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    validateReducedProblem(problem);
    validateRotationVector(problem, Xc, "reduced cost");

    const Eigen::VectorXd rhs =
        problem.B.transpose() * Xc;

    const Eigen::VectorXd q =
        -solveSparserSE3TranslationMetric(
            problem.translation, rhs);

    const Eigen::VectorXd residual =
        problem.Ac * Xc +
        problem.translation.C * q;

    const double cost = residual.squaredNorm();

    if (!std::isfinite(cost)) {
        throw std::runtime_error(
            "SE3 reduced cost: non-finite objective.");
    }

    return cost;
}

Eigen::VectorXd evaluateSparserSE3ReducedGradient(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    validateRotationVector(problem, Xc, "reduced gradient");

    return 2.0 *
        applySparserSE3ReducedNormalOperator(problem, Xc);
}

Eigen::VectorXd applySparserSE3ReducedHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v) {

    validateRotationVector(problem, v, "reduced Hessian");

    return 2.0 *
        applySparserSE3ReducedNormalOperator(problem, v);
}

Eigen::VectorXd recoverSparserSE3AnchorFixedTranslations(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    validateReducedProblem(problem);
    validateRotationVector(problem, Xc, "translation recovery");

    const auto& translation = problem.translation;

    const Eigen::VectorXd rhs =
        problem.B.transpose() * Xc;

    const Eigen::VectorXd q =
        -solveSparserSE3TranslationMetric(translation, rhs);

    Eigen::VectorXd Xf =
        Eigen::VectorXd::Zero(3 * translation.num_poses);

    for (int pose = 0; pose < translation.num_poses; ++pose) {
        const int reduced_base =
            translation.reduced_col_by_pose[
                static_cast<std::size_t>(pose)];

        if (reduced_base < 0) {
            continue;
        }

        Xf.segment<3>(3 * pose) =
            q.segment<3>(reduced_base);
    }

    return Xf;
}

}  // namespace cora_symforce
