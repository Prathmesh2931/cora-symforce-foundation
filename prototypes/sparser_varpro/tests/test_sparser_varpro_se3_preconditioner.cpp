#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cora_symforce;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Pose3State makePose(
    double angle,
    const Eigen::Vector3d& axis,
    double x, double y, double z) {

    Pose3State pose;

    pose.R = Eigen::AngleAxisd(
        angle, axis.normalized()).toRotationMatrix();

    pose.t << x, y, z;

    return pose;
}

RelativePoseMeasurement3 makeMeasurement(
    std::size_t i,
    std::size_t j,
    double angle,
    const Eigen::Vector3d& axis,
    const Eigen::Vector3d& t,
    double kappa,
    double tau) {

    RelativePoseMeasurement3 m;

    m.i = i;
    m.j = j;

    m.R = Eigen::AngleAxisd(
        angle, axis.normalized()).toRotationMatrix();

    m.t = t;
    m.kappa = kappa;
    m.tau = tau;

    return m;
}

struct Fixture {
    SparserSE3ReducedProblem problem;
};

Fixture makeFixture() {
    const std::vector<Pose3State> poses = {
        makePose( 0.10, Eigen::Vector3d::UnitZ(), 0, 0, 0),
        makePose( 0.32, Eigen::Vector3d::UnitX(), 1.1, -0.2, 0.3),
        makePose(-0.15, Eigen::Vector3d::UnitY(), 2.0, 0.4, -0.5),
        makePose( 0.48, Eigen::Vector3d(1, 2, 1), 2.7, 1.0, 0.7)
    };

    const std::vector<RelativePoseMeasurement3> measurements = {
        makeMeasurement(0, 1, 0.12, Eigen::Vector3d::UnitZ(),
                        {0.9, 0.1, 0.2}, 2.5, 4.0),

        makeMeasurement(1, 2, -0.17, Eigen::Vector3d::UnitX(),
                        {0.8, -0.3, 0.1}, 0.7, 3.2),

        makeMeasurement(2, 3, 0.21, Eigen::Vector3d::UnitY(),
                        {1.0, 0.4, -0.2}, 1.2, 0.8),

        makeMeasurement(0, 3, -0.25, Eigen::Vector3d(1, 2, 1),
                        {2.7, 1.0, 0.7}, 3.0, 2.0),

        makeMeasurement(0, 2, 0.05, Eigen::Vector3d(1, 1, 1),
                        {2.0, 0.2, 0.8}, 0.5, 1.5)
    };

    const auto graph =
        assembleSparserSE3Graph(poses, measurements);

    const auto translation =
        factorizeSparserSE3Translations(graph, measurements);

    Fixture fixture;

    fixture.problem =
        buildSparserSE3ReducedProblem(graph, translation);

    return fixture;
}

Eigen::MatrixXd buildDenseRegularizedReference(
    const SparserSE3ReducedProblem& problem,
    double mu) {

    const Eigen::MatrixXd Ac =
        Eigen::MatrixXd(problem.Ac);

    const Eigen::MatrixXd Af =
        Eigen::MatrixXd(
            problem.translation.C *
            problem.translation.R);

    Eigen::MatrixXd A(Ac.rows(), Ac.cols() + Af.cols());

    A.leftCols(Ac.cols()) = Ac;
    A.rightCols(Af.cols()) = Af;

    Eigen::MatrixXd Q = A.transpose() * A;

    Q.diagonal().array() += mu;

    return Q;
}

void testDenseReferenceAgreement(
    const SparserSE3ReducedProblem& problem,
    const SparserSE3RegularizedCholeskyPreconditioner& preconditioner) {

    const Eigen::Index n =
        preconditioner.constrained_dimension;

    Eigen::VectorXd rhs(n);

    for (Eigen::Index i = 0; i < n; ++i) {
        rhs(i) =
            std::sin(0.27 * static_cast<double>(i + 1)) +
            0.2 * std::cos(0.17 * static_cast<double>(i + 2));
    }

    const Eigen::VectorXd actual =
        preconditioner.apply(rhs);

    const Eigen::MatrixXd Q_mu =
        buildDenseRegularizedReference(
            problem, preconditioner.regularization);

    const Eigen::VectorXd padded =
        Eigen::VectorXd::Zero(preconditioner.full_dimension)
            .eval();

    Eigen::VectorXd rhs_full = padded;
    rhs_full.head(n) = rhs;

    const Eigen::VectorXd expected_full =
        Q_mu.ldlt().solve(rhs_full);

    const Eigen::VectorXd expected =
        expected_full.head(n);

    const double relative_error =
        (actual - expected).norm() /
        std::max(1.0, expected.norm());

    expect(
        relative_error < 1e-10,
        "Preconditioner disagrees with dense regularized solve.");

    std::cout
        << "[PASS] Sparse preconditioner vs dense reference\n"
        << "       Relative error: " << relative_error << '\n';
}

void testSymmetryAndPositiveDefiniteness(
    const SparserSE3RegularizedCholeskyPreconditioner& preconditioner) {

    const Eigen::Index n =
        preconditioner.constrained_dimension;

    Eigen::VectorXd x(n);
    Eigen::VectorXd y(n);

    for (Eigen::Index i = 0; i < n; ++i) {
        x(i) = std::sin(0.19 * static_cast<double>(i + 1));
        y(i) = std::cos(0.23 * static_cast<double>(i + 2));
    }

    const Eigen::VectorXd Mx =
        preconditioner.apply(x);

    const Eigen::VectorXd My =
        preconditioner.apply(y);

    const double symmetry_error =
        std::abs(x.dot(My) - y.dot(Mx)) /
        std::max(1.0, std::abs(x.dot(My)));

    expect(
        symmetry_error < 1e-10,
        "Preconditioner is not numerically symmetric.");

    expect(
        x.dot(Mx) > 0.0,
        "Preconditioner is not positive definite.");

    std::cout
        << "[PASS] Symmetry and positive definiteness\n"
        << "       Symmetry error: " << symmetry_error << '\n';
}

void testDimensionsAndConditionBound(
    const SparserSE3ReducedProblem& problem,
    const SparserSE3RegularizedCholeskyPreconditioner& preconditioner) {

    expect(
        preconditioner.constrained_dimension ==
            problem.num_rotation_variables,
        "Incorrect constrained dimension.");

    expect(
        preconditioner.full_dimension ==
            problem.num_rotation_variables +
            3 * problem.translation.num_poses,
        "Incorrect full dimension.");

    expect(
        preconditioner.regularization > 0.0 &&
        std::isfinite(preconditioner.regularization),
        "Invalid regularization.");

    expect(
        preconditioner.condition_number_upper_bound <= 1e6,
        "Condition-number upper bound exceeds target.");

    expect(
        preconditioner.condition_number_upper_bound > 1.0,
        "Invalid condition-number upper bound.");

    std::cout
        << "[PASS] Dimensions and regularization bounds\n"
        << "       mu: " << preconditioner.regularization << '\n'
        << "       condition bound: "
        << preconditioner.condition_number_upper_bound << '\n';
}

void testInvalidInputs(
    const SparserSE3ReducedProblem& problem,
    const SparserSE3RegularizedCholeskyPreconditioner& preconditioner) {

    bool invalid_condition_rejected = false;

    try {
        (void)buildSparserSE3RegularizedCholeskyPreconditioner(
            problem, 1.0);

    } catch (const std::invalid_argument&) {
        invalid_condition_rejected = true;
    }

    expect(
        invalid_condition_rejected,
        "Invalid condition-number target was accepted.");

    bool invalid_dimension_rejected = false;

    try {
        (void)preconditioner.apply(
            Eigen::VectorXd::Zero(
                preconditioner.constrained_dimension - 1));

    } catch (const std::invalid_argument&) {
        invalid_dimension_rejected = true;
    }

    expect(
        invalid_dimension_rejected,
        "Invalid preconditioner RHS dimension was accepted.");

    std::cout << "[PASS] Invalid-input validation\n";
}

void testRowGroupedPreconditionerParity(
    const cora_symforce::SparserSE3ReducedProblem& problem,
    const cora_symforce::SparserSE3RegularizedCholeskyPreconditioner& precond_v11) {

    const auto precond_v12 =
        cora_symforce::buildSparserSE3RowGroupedCholeskyPreconditioner(problem, 1e6);

    expect(
        precond_v12.num_poses == problem.translation.num_poses &&
        precond_v12.constrained_row_dimension == 3 * problem.translation.num_poses &&
        precond_v12.full_row_dimension == 4 * problem.translation.num_poses,
        "Row-grouped preconditioner dimensions are incorrect.");

    expect(
        std::abs(precond_v12.regularization - precond_v11.regularization) <=
            1e-14 * std::max(1.0, precond_v11.regularization),
        "Row-grouped preconditioner regularization disagrees with V1.1.");

    cora_symforce::SparserSE3RowGroupedPreconditionerWorkspace ws_v12;
    ws_v12.resize(precond_v12.full_row_dimension);

    for (int trial = 0; trial < 5; ++trial) {
        Eigen::VectorXd rhs(precond_v11.constrained_dimension);
        for (Eigen::Index i = 0; i < rhs.size(); ++i) {
            rhs(i) = std::sin(0.31 * static_cast<double>(i + 1) + 0.5 * trial);
        }

        const Eigen::VectorXd out_v11 = precond_v11.apply(rhs);
        const Eigen::VectorXd out_v12 = precond_v12.apply(rhs, ws_v12);

        const double rel_err =
            (out_v12 - out_v11).norm() / std::max(1.0, out_v11.norm());

        expect(
            rel_err < 1e-14,
            "Row-grouped preconditioner parity error exceeds 1e-14.");
    }

    std::cout << "[PASS] Row-grouped 4N preconditioner V1.1 vs V1.2 parity (< 1e-14)\n";
}

}  // namespace

int main() {
    try {
        const Fixture fixture = makeFixture();

        const auto preconditioner =
            buildSparserSE3RegularizedCholeskyPreconditioner(
                fixture.problem, 1e6);

        testDimensionsAndConditionBound(
            fixture.problem, preconditioner);

        testDenseReferenceAgreement(
            fixture.problem, preconditioner);

        testSymmetryAndPositiveDefiniteness(
            preconditioner);

        testInvalidInputs(
            fixture.problem, preconditioner);

        testRowGroupedPreconditionerParity(
            fixture.problem, preconditioner);

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(3) PRECONDITIONER TESTS PASSED\n"
            << "============================================\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "\nTEST FAILURE: "
                  << error.what() << '\n';
        return 1;
    }
}
