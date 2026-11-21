#include "cora_symforce/sparser_varpro_se2_reduced.hpp"

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cora_symforce::Pose2State;
using cora_symforce::RelativePoseMeasurement;
using cora_symforce::SparserSE2GraphAssembly;
using cora_symforce::SparserSE2ReducedProblem;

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
    std::size_t i, std::size_t j,
    double angle, double x, double y,
    double kappa, double tau) {

    RelativePoseMeasurement e;
    e.i = i;
    e.j = j;
    e.R = rotation(angle);
    e.t << x, y;
    e.kappa = kappa;
    e.tau = tau;
    return e;
}

void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

SparserSE2GraphAssembly assembleGraph(
    const std::vector<Pose2State>& poses,
    const std::vector<RelativePoseMeasurement>& measurements) {

    return cora_symforce::assembleSparserSE2Graph(
        poses, measurements);
}

SparserSE2ReducedProblem makeProblem(
    const std::vector<Pose2State>& poses,
    const std::vector<RelativePoseMeasurement>& measurements) {

    const auto graph = assembleGraph(poses, measurements);

    const auto translation =
        cora_symforce::factorizeSparserSE2Translations(
            graph, measurements);

    return cora_symforce::buildSparserSE2ReducedProblem(
        graph, translation);
}

Eigen::MatrixXd explicitReducedNormal(
    const SparserSE2ReducedProblem& problem) {

    const Eigen::MatrixXd Ac = Eigen::MatrixXd(problem.Ac);
    const Eigen::MatrixXd C =
        Eigen::MatrixXd(problem.translation.C);

    Eigen::MatrixXd Qs = Ac.transpose() * Ac;

    if (C.cols() == 0) {
        return Qs;
    }

    const Eigen::MatrixXd G = C.transpose() * C;
    const Eigen::MatrixXd B = Ac.transpose() * C;

    Eigen::LDLT<Eigen::MatrixXd> ldlt(G);

    expect(ldlt.info() == Eigen::Success,
           "Dense reference metric factorization failed.");

    Qs -= B * ldlt.solve(B.transpose());

    return 0.5 * (Qs + Qs.transpose());
}

Eigen::VectorXd deterministicVector(int n, double phase) {
    Eigen::VectorXd x(n);

    for (int i = 0; i < n; ++i) {
        x(i) = std::sin(0.37 * (i + 1) + phase)
             + 0.3 * std::cos(0.19 * (i + 1) - phase);
    }

    return x;
}

void testReducedOperatorAndCost() {
    const std::vector<Pose2State> poses = {
        pose( 0.10, 0.0, 0.0),
        pose( 0.32, 1.1, -0.2),
        pose(-0.15, 2.0, 0.4),
        pose( 0.48, 2.7, 1.0),
        pose(-0.30, 3.5, -0.7)
    };

    const std::vector<RelativePoseMeasurement> measurements = {
        edge(0, 1,  0.12,  0.9,  0.1, 2.5, 4.0),
        edge(1, 2, -0.17,  0.8, -0.3, 0.7, 3.2),
        edge(2, 3,  0.21,  1.0,  0.4, 1.2, 0.8),
        edge(3, 4, -0.25,  0.7, -0.5, 3.0, 2.0),
        edge(0, 4,  0.05,  3.0,  0.2, 0.5, 1.5),
        edge(1, 3,  0.14,  1.6,  0.9, 1.7, 0.9)
    };

    const auto problem = makeProblem(poses, measurements);

    const Eigen::MatrixXd Qs =
        explicitReducedNormal(problem);

    for (int trial = 0; trial < 5; ++trial) {
        const Eigen::VectorXd v =
            deterministicVector(problem.num_rotation_variables,
                                0.23 * trial);

        const Eigen::VectorXd matrix_free =
            cora_symforce::applySparserSE2ReducedNormalOperator(
                problem, v);

        const Eigen::VectorXd explicit_result = Qs * v;

        const double error =
            (matrix_free - explicit_result).norm() /
            std::max(1.0, explicit_result.norm());

        expect(error < 1e-10,
               "Matrix-free reduced operator disagrees with dense reference.");
    }

    const Eigen::VectorXd Xc =
        deterministicVector(problem.num_rotation_variables, 0.71);

    const double cost =
        cora_symforce::evaluateSparserSE2ReducedSquaredCost(
            problem, Xc);

    const double explicit_cost = Xc.dot(Qs * Xc);

    expect(std::abs(cost - explicit_cost) <
               1e-10 * std::max(1.0, std::abs(explicit_cost)),
           "Reduced squared cost disagrees with dense reference.");

    const Eigen::VectorXd gradient =
        cora_symforce::evaluateSparserSE2ReducedGradient(
            problem, Xc);

    const Eigen::VectorXd explicit_gradient =
        2.0 * Qs * Xc;

    const double gradient_error =
        (gradient - explicit_gradient).norm() /
        std::max(1.0, explicit_gradient.norm());

    expect(gradient_error < 1e-10,
           "Reduced gradient disagrees with dense reference.");

    const Eigen::VectorXd direction =
        deterministicVector(problem.num_rotation_variables, 1.13);

    const Eigen::VectorXd hessian_vector =
        cora_symforce::applySparserSE2ReducedHessian(
            problem, direction);

    const double hessian_error =
        (hessian_vector - 2.0 * Qs * direction).norm() /
        std::max(1.0, (2.0 * Qs * direction).norm());

    expect(hessian_error < 1e-10,
           "Reduced Hessian-vector product disagrees with dense reference.");

    std::cout << "[PASS] Matrix-free reduced operator\n"
              << "       Five deterministic directions checked\n"
              << "[PASS] Reduced squared objective\n"
              << "[PASS] Reduced Euclidean gradient\n"
              << "[PASS] Reduced Hessian-vector product\n\n";
}

void testTranslationRecovery() {
    const std::vector<Pose2State> poses = {
        pose(0.10, 0.0, 0.0),
        pose(0.32, 1.1, -0.2),
        pose(-0.15, 2.0, 0.4),
        pose(0.48, 2.7, 1.0),
        pose(-0.30, 3.5, -0.7)
    };

    const std::vector<RelativePoseMeasurement> measurements = {
        edge(0, 1,  0.12,  0.9,  0.1, 2.5, 4.0),
        edge(1, 2, -0.17,  0.8, -0.3, 0.7, 3.2),
        edge(2, 3,  0.21,  1.0,  0.4, 1.2, 0.8),
        edge(3, 4, -0.25,  0.7, -0.5, 3.0, 2.0),
        edge(0, 4,  0.05,  3.0,  0.2, 0.5, 1.5),
        edge(1, 3,  0.14,  1.6,  0.9, 1.7, 0.9)
    };

    const auto problem = makeProblem(poses, measurements);

    const Eigen::VectorXd Xc =
        deterministicVector(problem.num_rotation_variables, 0.43);

    const Eigen::VectorXd Xf =
        cora_symforce::recoverSparserSE2AnchorFixedTranslations(
            problem, Xc);

    const Eigen::VectorXd q =
        problem.translation.R * Xf;

    const Eigen::VectorXd expected_q =
        -cora_symforce::solveSparserSE2TranslationMetric(
            problem.translation, problem.B.transpose() * Xc);

    expect((q - expected_q).norm() < 1e-10,
           "Recovered translations do not match optimal reduced coordinates.");

    // Every component anchor must be zero in the recovered gauge.
    for (int p = 0; p < problem.translation.num_poses; ++p) {
        if (problem.translation.anchor_by_pose[
                static_cast<std::size_t>(p)] == p) {
            expect(Xf.segment<2>(2 * p).norm() < 1e-14,
                   "Recovered component anchor translation is not zero.");
        }
    }

    // The recovered full translation vector must attain the
    // variable-projection minimum.
    const Eigen::VectorXd recovered_residual =
        problem.Ac * Xc +
        problem.translation.C * q;

    const Eigen::VectorXd direct_residual =
        problem.Ac * Xc -
        problem.translation.C *
            cora_symforce::solveSparserSE2TranslationMetric(
                problem.translation,
                problem.translation.C.transpose() * problem.Ac * Xc);

    expect((recovered_residual - direct_residual).norm() < 1e-10,
           "Recovered translations do not attain the projected residual.");

    std::cout << "[PASS] Anchor-fixed translation recovery\n"
              << "       Recovered Xf dimension: "
              << Xf.size() << "\n\n";
}

void testNoTranslationConstraints() {
    const std::vector<Pose2State> poses = {
        pose(0.1, 0, 0),
        pose(0.2, 1, 0),
        pose(0.3, 2, 0)
    };

    const std::vector<RelativePoseMeasurement> measurements = {
        edge(0, 1, 0.1, 1, 0, 1, 0)
    };

    const auto problem = makeProblem(poses, measurements);

    const Eigen::VectorXd Xc =
        deterministicVector(problem.num_rotation_variables, 0.2);

    const double cost =
        cora_symforce::evaluateSparserSE2ReducedSquaredCost(
            problem, Xc);

    const double direct_cost =
        (problem.Ac * Xc).squaredNorm();

    expect(std::abs(cost - direct_cost) < 1e-12,
           "No-translation-constraint reduced cost is incorrect.");

    const Eigen::VectorXd recovered =
        cora_symforce::recoverSparserSE2AnchorFixedTranslations(
            problem, Xc);

    expect(recovered.size() == 6,
           "Recovered translation vector has incorrect size.");

    expect(recovered.norm() == 0.0,
           "With no translation constraints, recovered anchor translations should be zero.");

    std::cout << "[PASS] Reduced problem with no translation constraints\n\n";
}

}  // namespace

int main() {
    try {
        testReducedOperatorAndCost();
        testTranslationRecovery();
        testNoTranslationConstraints();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(2) REDUCED TESTS PASSED\n"
            << "============================================\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTEST FAILURE: " << e.what() << "\n";
        return 1;
    }
}
