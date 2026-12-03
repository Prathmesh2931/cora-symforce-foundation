#include "cora_symforce/sparser_varpro_se3_reduced.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cora_symforce::Pose3State;
using cora_symforce::RelativePoseMeasurement3;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Eigen::Matrix3d rotation(
    const Eigen::Vector3d& axis,
    double angle) {
    return Eigen::AngleAxisd(
        angle, axis.normalized()).toRotationMatrix();
}

Pose3State makePose(
    double angle,
    const Eigen::Vector3d& axis,
    double x, double y, double z) {

    Pose3State pose;
    pose.R = rotation(axis, angle);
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

    RelativePoseMeasurement3 measurement;
    measurement.i = i;
    measurement.j = j;
    measurement.R = rotation(axis, angle);
    measurement.t = t;
    measurement.kappa = kappa;
    measurement.tau = tau;
    return measurement;
}

struct Fixture {
    std::vector<Pose3State> poses;
    std::vector<RelativePoseMeasurement3> measurements;

    cora_symforce::SparserSE3GraphAssembly graph;
    cora_symforce::SparserSE3TranslationFactorization translation;
    cora_symforce::SparserSE3ReducedProblem reduced;
};

Fixture makeConnectedFixture() {
    Fixture f;

    f.poses = {
        makePose(0.10, Eigen::Vector3d::UnitZ(), 0.0, 0.0, 0.0),
        makePose(0.32, Eigen::Vector3d::UnitX(), 1.1, -0.2, 0.3),
        makePose(-0.15, Eigen::Vector3d::UnitY(), 2.0, 0.4, -0.5),
        makePose(0.48, Eigen::Vector3d(1, 2, 1), 2.7, 1.0, 0.7)
    };

    f.measurements = {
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

    f.graph =
        cora_symforce::assembleSparserSE3Graph(
            f.poses, f.measurements);

    f.translation =
        cora_symforce::factorizeSparserSE3Translations(
            f.graph, f.measurements);

    f.reduced =
        cora_symforce::buildSparserSE3ReducedProblem(
            f.graph, f.translation);

    return f;
}

Eigen::MatrixXd denseSchurReference(
    const cora_symforce::SparserSE3ReducedProblem& problem) {

    const Eigen::MatrixXd Qc = Eigen::MatrixXd(problem.Qc);
    const Eigen::MatrixXd B = Eigen::MatrixXd(problem.B);
    const Eigen::MatrixXd G = Eigen::MatrixXd(problem.translation.C.transpose() * problem.translation.C);

    if (G.rows() == 0) {
        return Qc;
    }

    const Eigen::MatrixXd solved =
        G.ldlt().solve(B.transpose());

    return Qc - B * solved;
}

Eigen::VectorXd makeTestVector(Eigen::Index size, double phase) {
    Eigen::VectorXd v(size);

    for (Eigen::Index i = 0; i < size; ++i) {
        v(i) = std::sin(0.37 * static_cast<double>(i + 1) + phase) +
               0.2 * std::cos(0.19 * static_cast<double>(i + 2));
    }

    return v;
}

void testReducedMatrixConstruction() {
    const auto f = makeConnectedFixture();
    const auto& p = f.reduced;

    expect(p.Ac.rows() == 60 && p.Ac.cols() == 36,
           "Reduced problem Ac dimensions are incorrect.");

    expect(p.Qc.rows() == 36 && p.Qc.cols() == 36,
           "Qc dimensions are incorrect.");

    expect(p.B.rows() == 36 && p.B.cols() == 9,
           "B dimensions are incorrect.");

    expect(p.Qc.isCompressed() && p.B.isCompressed(),
           "Reduced sparse matrices should be compressed.");

    expect(p.Qc.nonZeros() > 0 && p.B.nonZeros() > 0,
           "Reduced matrices unexpectedly have no nonzeros.");

    std::cout << "[PASS] Reduced problem construction\n";
}

void testMatrixFreeOperatorAgainstDenseReference() {
    const auto f = makeConnectedFixture();

    const Eigen::MatrixXd Qs =
        denseSchurReference(f.reduced);

    for (int trial = 0; trial < 5; ++trial) {
        const Eigen::VectorXd v =
            makeTestVector(f.reduced.num_rotation_variables,
                           0.23 * trial);

        const Eigen::VectorXd actual =
            cora_symforce::applySparserSE3ReducedNormalOperator(
                f.reduced, v);

        const Eigen::VectorXd expected = Qs * v;

        const double error = (actual - expected).norm();

        expect(
            error < 1e-10 * std::max(1.0, expected.norm()),
            "Matrix-free reduced operator disagrees with dense Schur reference.");
    }

    std::cout << "[PASS] Matrix-free operator vs dense Schur reference\n";
}

void testRowGroupedOperatorParity() {
    const auto f = makeConnectedFixture();

    expect(
        f.reduced.row_grouped_operator_relative_error < 1e-14,
        "Row-grouped operator Kronecker symmetry error exceeds 1e-14.");

    for (int trial = 0; trial < 5; ++trial) {
        const Eigen::VectorXd v =
            makeTestVector(f.reduced.num_rotation_variables, 0.41 * trial + 0.1);

        const Eigen::VectorXd v11 =
            cora_symforce::applySparserSE3ReducedNormalOperator(f.reduced, v);

        const Eigen::VectorXd v12 =
            cora_symforce::applySparserSE3ReducedNormalOperatorRowGrouped(f.reduced, v);

        const double rel_err =
            (v12 - v11).norm() / std::max(1.0, v11.norm());

        expect(
            rel_err < 1e-14,
            "Row-grouped reduced operator parity error exceeds 1e-14.");
    }

    std::cout << "[PASS] Row-grouped reduced operator V1.1 vs V1.2 parity (< 1e-14)\n";
}

void testReducedCostAgainstDenseReference() {
    const auto f = makeConnectedFixture();

    const Eigen::VectorXd Xc =
        cora_symforce::packSparserSE3GraphRotations(f.poses);

    const Eigen::VectorXd rhs =
        f.reduced.B.transpose() * Xc;

    const Eigen::MatrixXd G =
        Eigen::MatrixXd(f.translation.C.transpose() * f.translation.C);

    const Eigen::VectorXd q_reference =
        -G.ldlt().solve(rhs);

    const Eigen::VectorXd residual_reference =
        f.reduced.Ac * Xc + f.translation.C * q_reference;

    const double expected_cost =
        residual_reference.squaredNorm();

    const double actual_cost =
        cora_symforce::evaluateSparserSE3ReducedSquaredCost(
            f.reduced, Xc);

    expect(
        std::abs(actual_cost - expected_cost) <
            1e-11 * std::max(1.0, expected_cost),
        "Reduced cost disagrees with dense translation solution.");

    const Eigen::MatrixXd Qs =
        denseSchurReference(f.reduced);

    const double quadratic_cost = Xc.dot(Qs * Xc);

    expect(
        std::abs(actual_cost - quadratic_cost) <
            1e-10 * std::max(1.0, actual_cost),
        "Reduced residual cost disagrees with Schur quadratic form.");

    std::cout << "[PASS] Reduced objective vs dense reference\n"
              << "       Cost: " << actual_cost << "\n";
}

void testTranslationRecovery() {
    const auto f = makeConnectedFixture();

    const Eigen::VectorXd Xc =
        cora_symforce::packSparserSE3GraphRotations(f.poses);

    const Eigen::VectorXd recovered =
        cora_symforce::recoverSparserSE3AnchorFixedTranslations(
            f.reduced, Xc);

    expect(recovered.size() == 12,
           "Recovered translation vector has incorrect size.");

    const Eigen::VectorXd recovered_q =
        f.translation.R * recovered;

    const Eigen::VectorXd q_reference =
        -Eigen::MatrixXd(f.translation.C.transpose() * f.translation.C).ldlt().solve(
            f.reduced.B.transpose() * Xc);

    expect(
        (recovered_q - q_reference).norm() <
            1e-11 * std::max(1.0, q_reference.norm()),
        "Recovered translations disagree with optimal reduced coordinates.");

    for (int pose = 0; pose < f.translation.num_poses; ++pose) {
        if (f.translation.anchor_by_pose[
                static_cast<std::size_t>(pose)] == pose) {
            expect(
                recovered.segment<3>(3 * pose).norm() < 1e-14,
                "Recovered component anchor should be zero.");
        }
    }

    const Eigen::VectorXd recovered_residual =
        f.reduced.Ac * Xc +
        f.translation.C * recovered_q;

    const double recovered_cost =
        recovered_residual.squaredNorm();

    const double optimal_cost =
        cora_symforce::evaluateSparserSE3ReducedSquaredCost(
            f.reduced, Xc);

    expect(
        std::abs(recovered_cost - optimal_cost) <
            1e-11 * std::max(1.0, optimal_cost),
        "Recovered translation cost is not optimal.");

    std::cout << "[PASS] Anchor-fixed translation recovery\n";
}

void testGradientByFiniteDifference() {
    const auto f = makeConnectedFixture();

    Eigen::VectorXd Xc =
        cora_symforce::packSparserSE3GraphRotations(f.poses);

    Xc += 0.015 * makeTestVector(Xc.size(), 0.8);

    const Eigen::VectorXd analytic =
        cora_symforce::evaluateSparserSE3ReducedGradient(
            f.reduced, Xc);

    Eigen::VectorXd numerical(Xc.size());

    const double h = 1e-6;

    for (Eigen::Index i = 0; i < Xc.size(); ++i) {
        Eigen::VectorXd plus = Xc;
        Eigen::VectorXd minus = Xc;

        plus(i) += h;
        minus(i) -= h;

        const double fp =
            cora_symforce::evaluateSparserSE3ReducedSquaredCost(
                f.reduced, plus);

        const double fm =
            cora_symforce::evaluateSparserSE3ReducedSquaredCost(
                f.reduced, minus);

        numerical(i) = (fp - fm) / (2.0 * h);
    }

    const double relative_error =
        (analytic - numerical).norm() /
        std::max(1.0, numerical.norm());

    expect(
        relative_error < 2e-7,
        "Reduced gradient failed finite-difference validation.");

    std::cout << "[PASS] Reduced gradient finite difference\n"
              << "       Relative error: " << relative_error << "\n";
}

void testHessianVectorProduct() {
    const auto f = makeConnectedFixture();

    Eigen::VectorXd Xc =
        cora_symforce::packSparserSE3GraphRotations(f.poses);

    Xc += 0.01 * makeTestVector(Xc.size(), 0.6);

    const Eigen::VectorXd v =
        makeTestVector(Xc.size(), 0.9).normalized();

    const Eigen::VectorXd analytic =
        cora_symforce::applySparserSE3ReducedHessian(
            f.reduced, v);

    const double h = 1e-6;

    const Eigen::VectorXd plus_gradient =
        cora_symforce::evaluateSparserSE3ReducedGradient(
            f.reduced, Xc + h * v);

    const Eigen::VectorXd minus_gradient =
        cora_symforce::evaluateSparserSE3ReducedGradient(
            f.reduced, Xc - h * v);

    const Eigen::VectorXd numerical =
        (plus_gradient - minus_gradient) / (2.0 * h);

    const double relative_error =
        (analytic - numerical).norm() /
        std::max(1.0, numerical.norm());

    expect(
        relative_error < 2e-7,
        "Reduced Hessian-vector product failed finite differences.");

    std::cout << "[PASS] Reduced Hessian-vector product\n"
              << "       Relative error: " << relative_error << "\n";
}

void testNoTranslationConstraints() {
    const std::vector<Pose3State> poses = {
        makePose(0.1, Eigen::Vector3d::UnitZ(), 0.0, 0.0, 0.0),
        makePose(0.2, Eigen::Vector3d::UnitY(), 1.0, 0.0, 0.0)
    };

    const std::vector<RelativePoseMeasurement3> measurements = {
        makeMeasurement(
            0, 1, 0.1, Eigen::Vector3d::UnitZ(),
            {1.0, 0.0, 0.0}, 1.0, 0.0)
    };

    const auto graph =
        cora_symforce::assembleSparserSE3Graph(poses, measurements);

    const auto translation =
        cora_symforce::factorizeSparserSE3Translations(
            graph, measurements);

    const auto problem =
        cora_symforce::buildSparserSE3ReducedProblem(
            graph, translation);

    const Eigen::VectorXd v =
        makeTestVector(problem.num_rotation_variables, 0.2);

    const Eigen::VectorXd actual =
        cora_symforce::applySparserSE3ReducedNormalOperator(
            problem, v);

    const Eigen::VectorXd expected = problem.Qc * v;

    expect(
        (actual - expected).norm() < 1e-12,
        "Empty translation system should reduce to Qc.");

    const Eigen::VectorXd Xc =
        cora_symforce::packSparserSE3GraphRotations(poses);

    expect(
        cora_symforce::evaluateSparserSE3ReducedSquaredCost(
            problem, Xc) >= 0.0,
        "Empty translation system produced invalid cost.");

    expect(
        cora_symforce::recoverSparserSE3AnchorFixedTranslations(
            problem, Xc).norm() == 0.0,
        "All isolated anchor translations should be zero.");

    std::cout << "[PASS] Empty translation reduced system\n";
}

}  // namespace

int main() {
    try {
        testReducedMatrixConstruction();
        testMatrixFreeOperatorAgainstDenseReference();
        testRowGroupedOperatorParity();
        testReducedCostAgainstDenseReference();
        testTranslationRecovery();
        testGradientByFiniteDifference();
        testHessianVectorProduct();
        testNoTranslationConstraints();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(3) REDUCED TESTS PASSED\n"
            << "============================================\n";

        return 0;

    } catch (const std::exception& exception) {
        std::cerr << "\nTEST FAILURE: "
                  << exception.what() << "\n";
        return 1;
    }
}
