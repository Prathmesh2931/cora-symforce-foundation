#include "cora_symforce/pose2.hpp"
#include "cora_symforce/measurement.hpp"
#include "cora_symforce/sparser_varpro_se2_graph.hpp"
#include "cora_symforce/sparser_varpro_se2_translation.hpp"
#include "cora_symforce/sparser_varpro_se2_reduced.hpp"
#include "cora_symforce/sparser_varpro_preconditioner.hpp"

#include <Eigen/Core>
#include <Eigen/Cholesky>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace cora_symforce;

namespace {

Eigen::Matrix2d rotation(double theta) {
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    Eigen::Matrix2d R;
    R << c, -s,
         s,  c;
    return R;
}

Pose2State pose(double theta, double x, double y) {
    Pose2State p;
    p.R = rotation(theta);
    p.t << x, y;
    return p;
}

RelativePoseMeasurement edge(
    std::size_t i,
    std::size_t j,
    double theta,
    double x,
    double y,
    double kappa,
    double tau) {

    RelativePoseMeasurement m;
    m.i = i;
    m.j = j;
    m.R = rotation(theta);
    m.t << x, y;
    m.kappa = kappa;
    m.tau = tau;
    return m;
}

SparserSE2ReducedProblem makeProblem() {
    const std::vector<Pose2State> poses = {
        pose( 0.10, 0.0, 0.0),
        pose( 0.32, 1.1, -0.2),
        pose(-0.15, 2.0, 0.4),
        pose( 0.48, 2.7, 1.0)
    };

    const std::vector<RelativePoseMeasurement> measurements = {
        edge(0, 1,  0.12,  0.9,  0.1, 2.5, 4.0),
        edge(1, 2, -0.17,  0.8, -0.3, 0.7, 3.2),
        edge(2, 3,  0.21,  1.0,  0.4, 1.2, 0.8),
        edge(0, 3, -0.25,  2.7,  1.0, 3.0, 2.0),
        edge(0, 2,  0.05,  1.8,  0.2, 0.5, 1.5),
        edge(1, 3,  0.14,  1.6,  0.9, 1.7, 0.9)
    };

    const auto graph =
        assembleSparserSE2Graph(poses, measurements);

    const auto translation =
        factorizeSparserSE2Translations(graph, measurements);

    return buildSparserSE2ReducedProblem(graph, translation);
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void testPreconditionerAgainstDenseReference() {
    const auto problem = makeProblem();

    const auto preconditioner =
        buildSparserSE2RegularizedCholeskyPreconditioner(
            problem, 1e6);

    const int nc = static_cast<int>(problem.Ac.cols());

    const Eigen::MatrixXd Ac = Eigen::MatrixXd(problem.Ac);
    const Eigen::MatrixXd Af =
        Eigen::MatrixXd(
            problem.translation.C * problem.translation.R);

    Eigen::MatrixXd A(Ac.rows(), Ac.cols() + Af.cols());
    A.leftCols(Ac.cols()) = Ac;
    A.rightCols(Af.cols()) = Af;

    const Eigen::MatrixXd Q = A.transpose() * A;

    Eigen::MatrixXd Qmu = Q;
    Qmu.diagonal().array() += preconditioner.regularization;

    Eigen::LDLT<Eigen::MatrixXd> dense_solver(Qmu);

    require(dense_solver.info() == Eigen::Success,
            "Dense reference factorization failed");

    Eigen::VectorXd rhs(nc);

    for (int i = 0; i < nc; ++i) {
        rhs(i) = std::sin(0.31 * (i + 1)) +
                 0.2 * std::cos(0.17 * (i + 1));
    }

    Eigen::VectorXd padded_rhs =
        Eigen::VectorXd::Zero(Qmu.rows());

    padded_rhs.head(nc) = rhs;

    const Eigen::VectorXd dense_solution =
        dense_solver.solve(padded_rhs);

    const Eigen::VectorXd expected =
        dense_solution.head(nc);

    const Eigen::VectorXd actual =
        preconditioner.apply(rhs);

    const double relative_error =
        (actual - expected).norm() /
        std::max(1.0, expected.norm());

    require(relative_error < 1e-9,
            "Sparse preconditioner disagrees with dense reference");

    require(actual.allFinite(),
            "Preconditioner returned non-finite values");

    require(rhs.dot(actual) > 0.0,
            "Reduced preconditioner is not positive definite");

    std::cout << "[PASS] Sparse Cholesky versus dense reference\n";
    std::cout << "       Relative solve error: "
              << relative_error << "\n";
    std::cout << "       Full Q dimension: "
              << preconditioner.full_dimension << "\n";
    std::cout << "       Reduced dimension: "
              << preconditioner.constrained_dimension << "\n";
}

void testRegularizationConditionBound() {
    const auto problem = makeProblem();

    const auto preconditioner =
        buildSparserSE2RegularizedCholeskyPreconditioner(
            problem, 1e6);

    require(preconditioner.regularization > 0.0,
            "Regularization must be positive");

    require(preconditioner.condition_number_upper_bound < 1e6,
            "Preconditioner condition-number bound exceeds target");

    require(
        preconditioner.condition_number_upper_bound > 0.0,
        "Invalid condition-number estimate");

    std::cout << "[PASS] Regularization condition-number bound\n";
    std::cout << "       mu: "
              << preconditioner.regularization << "\n";
    std::cout << "       Gershgorin condition bound: "
              << preconditioner.condition_number_upper_bound << "\n";
}

void testDimensionValidation() {
    const auto problem = makeProblem();

    const auto preconditioner =
        buildSparserSE2RegularizedCholeskyPreconditioner(problem);

    bool threw = false;

    try {
        (void)preconditioner.apply(
            Eigen::VectorXd::Zero(
                preconditioner.constrained_dimension + 1));
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    require(threw,
            "Incorrect RHS dimension was not rejected");

    std::cout << "[PASS] Preconditioner dimension validation\n";
}

}  // namespace

int main() {
    try {
        testPreconditionerAgainstDenseReference();
        testRegularizationConditionBound();
        testDimensionValidation();

        std::cout << "============================================\n";
        std::cout << "ALL SPARSER PRECONDITIONER TESTS PASSED\n";
        std::cout << "============================================\n";
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
