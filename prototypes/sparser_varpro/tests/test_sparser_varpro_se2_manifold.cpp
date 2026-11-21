#include <Eigen/LU>
#include "cora_symforce/sparser_varpro_se2_manifold.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cora_symforce::Pose2State;
using cora_symforce::RelativePoseMeasurement;
using cora_symforce::SparserSE2ReducedProblem;

Eigen::Matrix2d rotation(double theta) {
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    Eigen::Matrix2d R;
    R << c, -s,
         s, c;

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
    double angle,
    double tx,
    double ty,
    double kappa,
    double tau) {

    RelativePoseMeasurement e;
    e.i = i;
    e.j = j;
    e.R = rotation(angle);
    e.t << tx, ty;
    e.kappa = kappa;
    e.tau = tau;

    return e;
}

void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Eigen::Matrix2d unpack(
    const Eigen::VectorXd& x,
    int pose_index) {

    Eigen::Map<const Eigen::Matrix2d> mapped(
        x.data() + 4 * pose_index);

    return mapped;
}

void setBlock(
    Eigen::VectorXd& x,
    int pose_index,
    const Eigen::Matrix2d& block) {

    Eigen::Map<Eigen::Matrix2d> mapped(
        x.data() + 4 * pose_index);

    mapped = block;
}

Eigen::Matrix2d generator() {
    Eigen::Matrix2d J;
    J << 0, -1,
         1,  0;
    return J;
}

SparserSE2ReducedProblem makeProblem() {
    const std::vector<Pose2State> poses = {
        pose( 0.10, 0.0, 0.0),
        pose( 0.32, 1.1, -0.2),
        pose(-0.15, 2.0, 0.4),
        pose( 0.48, 2.7, 1.0)
    };

    const std::vector<RelativePoseMeasurement> measurements = {
        edge(0, 1,  0.12, 0.9, 0.1, 2.5, 4.0),
        edge(1, 2, -0.17, 0.8, -0.3, 0.7, 3.2),
        edge(2, 3,  0.21, 1.0, 0.4, 1.2, 0.8),
        edge(0, 3, -0.25, 2.7, 0.3, 3.0, 2.0),
        edge(1, 3,  0.14, 1.6, 0.9, 1.7, 0.9)
    };

    const auto graph =
        cora_symforce::assembleSparserSE2Graph(
            poses, measurements);

    const auto translation =
        cora_symforce::factorizeSparserSE2Translations(
            graph, measurements);

    return cora_symforce::buildSparserSE2ReducedProblem(
        graph, translation);
}

Eigen::VectorXd makeTangent(
    const Eigen::VectorXd& Xc) {

    const int n = static_cast<int>(Xc.size() / 4);

    Eigen::VectorXd eta = Eigen::VectorXd::Zero(Xc.size());

    const Eigen::Matrix2d J = generator();

    for (int p = 0; p < n; ++p) {
        const Eigen::Matrix2d R = unpack(Xc, p);

        const double omega =
            std::sin(0.41 * (p + 1));

        setBlock(eta, p, omega * R * J);
    }

    return eta;
}

Eigen::VectorXd parallelTransportBackToBase(
    const Eigen::VectorXd& X_base,
    const Eigen::VectorXd& X_at,
    const Eigen::VectorXd& tangent_at) {

    const int n = static_cast<int>(X_base.size() / 4);

    Eigen::VectorXd result =
        Eigen::VectorXd::Zero(X_base.size());

    const Eigen::Matrix2d J = generator();

    for (int p = 0; p < n; ++p) {
        const Eigen::Matrix2d R_base = unpack(X_base, p);
        const Eigen::Matrix2d R_at = unpack(X_at, p);
        const Eigen::Matrix2d G_at = unpack(tangent_at, p);

        // A tangent vector on SO(2) is alpha * R * J.
        // Its coefficient alpha is preserved by parallel transport
        // along the SO(2) geodesic.
        const double alpha =
            0.5 * (R_at * J).cwiseProduct(G_at).sum();

        setBlock(result, p, alpha * R_base * J);
    }

    return result;
}

void verifyRotations(const Eigen::VectorXd& Xc) {
    const int n = static_cast<int>(Xc.size() / 4);

    for (int p = 0; p < n; ++p) {
        const Eigen::Matrix2d R = unpack(Xc, p);

        expect(
            (R.transpose() * R -
             Eigen::Matrix2d::Identity()).norm() < 1e-12,
            "Retraction did not preserve orthogonality.");

        expect(
            std::abs(R.determinant() - 1.0) < 1e-12,
            "Retraction did not preserve determinant +1.");
    }
}

void verifyTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta) {

    const int n = static_cast<int>(Xc.size() / 4);

    for (int p = 0; p < n; ++p) {
        const Eigen::Matrix2d R = unpack(Xc, p);
        const Eigen::Matrix2d E = unpack(eta, p);

        expect(
            (R.transpose() * E + E.transpose() * R).norm() < 1e-10,
            "Computed vector is not tangent to SO(2).");
    }
}

void testRetractionAndTangentProjection(
    const SparserSE2ReducedProblem& problem) {

    const std::vector<Pose2State> poses = {
        pose(0.10, 0, 0),
        pose(0.32, 1, 0),
        pose(-0.15, 2, 0),
        pose(0.48, 3, 0)
    };

    const Eigen::VectorXd Xc =
        cora_symforce::packSparserSE2GraphRotations(poses);

    const Eigen::VectorXd eta = makeTangent(Xc);

    const Eigen::VectorXd retracted =
        cora_symforce::retractSparserSE2Rotations(
            Xc, eta, 0.35);

    verifyRotations(retracted);

    // Project an arbitrary ambient vector.
    Eigen::VectorXd ambient(Xc.size());

    for (Eigen::Index k = 0; k < ambient.size(); ++k) {
        ambient(k) = std::sin(0.31 * (k + 1));
    }

    const Eigen::VectorXd projected =
        cora_symforce::projectSparserSE2AmbientToTangent(
            Xc, ambient);

    verifyTangent(Xc, projected);

    // Orthogonal projection is idempotent.
    const Eigen::VectorXd projected_twice =
        cora_symforce::projectSparserSE2AmbientToTangent(
            Xc, projected);

    expect(
        (projected_twice - projected).norm() < 1e-12,
        "Tangent projection is not idempotent.");

    (void)problem;

    std::cout << "[PASS] SO(2) exponential retraction\n"
              << "[PASS] Tangent projection and idempotence\n";
}

void testRiemannianGradientDirectionalDerivative(
    const SparserSE2ReducedProblem& problem) {

    const std::vector<Pose2State> poses = {
        pose( 0.10, 0, 0),
        pose( 0.32, 1, 0),
        pose(-0.15, 2, 0),
        pose( 0.48, 3, 0)
    };

    const Eigen::VectorXd Xc =
        cora_symforce::packSparserSE2GraphRotations(poses);

    const Eigen::VectorXd eta = makeTangent(Xc);

    const Eigen::VectorXd gradient =
        cora_symforce::evaluateSparserSE2RiemannianGradient(
            problem, Xc);

    verifyTangent(Xc, gradient);

    const double eps = 1e-6;

    const Eigen::VectorXd X_plus =
        cora_symforce::retractSparserSE2Rotations(
            Xc, eta, eps);

    const Eigen::VectorXd X_minus =
        cora_symforce::retractSparserSE2Rotations(
            Xc, eta, -eps);

    const double f_plus =
        cora_symforce::evaluateSparserSE2ReducedSquaredCost(
            problem, X_plus);

    const double f_minus =
        cora_symforce::evaluateSparserSE2ReducedSquaredCost(
            problem, X_minus);

    const double finite_difference =
        (f_plus - f_minus) / (2.0 * eps);

    const double analytic =
        cora_symforce::sparserSE2TangentInnerProduct(
            gradient, eta);

    const double relative_error =
        std::abs(finite_difference - analytic) /
        std::max(1.0, std::abs(analytic));

    expect(
        relative_error < 1e-7,
        "Riemannian gradient directional derivative mismatch.");

    std::cout << "[PASS] Riemannian gradient directional derivative\n"
              << "       Finite difference: " << finite_difference << "\n"
              << "       Analytic derivative: " << analytic << "\n"
              << "       Relative error: " << relative_error << "\n";
}

void testRiemannianHessianFiniteDifference(
    const SparserSE2ReducedProblem& problem) {

    const std::vector<Pose2State> poses = {
        pose( 0.10, 0, 0),
        pose( 0.32, 1, 0),
        pose(-0.15, 2, 0),
        pose( 0.48, 3, 0)
    };

    const Eigen::VectorXd Xc =
        cora_symforce::packSparserSE2GraphRotations(poses);

    const Eigen::VectorXd eta = makeTangent(Xc);

    const Eigen::VectorXd hessian_eta =
        cora_symforce::applySparserSE2RiemannianHessian(
            problem, Xc, eta);

    verifyTangent(Xc, hessian_eta);

    const double eps = 2e-5;

    const Eigen::VectorXd X_plus =
        cora_symforce::retractSparserSE2Rotations(
            Xc, eta, eps);

    const Eigen::VectorXd X_minus =
        cora_symforce::retractSparserSE2Rotations(
            Xc, eta, -eps);

    const Eigen::VectorXd g_plus =
        cora_symforce::evaluateSparserSE2RiemannianGradient(
            problem, X_plus);

    const Eigen::VectorXd g_minus =
        cora_symforce::evaluateSparserSE2RiemannianGradient(
            problem, X_minus);

    // For SO(2), transport the scalar tangent coefficient back
    // to the base point along the same geodesic.
    const Eigen::VectorXd g_plus_back =
        parallelTransportBackToBase(Xc, X_plus, g_plus);

    const Eigen::VectorXd g_minus_back =
        parallelTransportBackToBase(Xc, X_minus, g_minus);

    const Eigen::VectorXd finite_difference =
        (g_plus_back - g_minus_back) / (2.0 * eps);

    const double relative_error =
        (finite_difference - hessian_eta).norm() /
        std::max(1.0, hessian_eta.norm());

    expect(
        relative_error < 2e-6,
        "Riemannian Hessian-vector product finite difference mismatch.");

    std::cout << "[PASS] Riemannian Hessian-vector product\n"
              << "       Relative finite-difference error: "
              << relative_error << "\n";
}

void testProjectionVectorTransport(
    const SparserSE2ReducedProblem& problem) {

    const std::vector<Pose2State> poses = {
        pose(0.1, 0, 0),
        pose(0.2, 1, 0),
        pose(0.3, 2, 0),
        pose(0.4, 3, 0)
    };

    const Eigen::VectorXd X_from =
        cora_symforce::packSparserSE2GraphRotations(poses);

    const Eigen::VectorXd eta =
        makeTangent(X_from);

    const Eigen::VectorXd X_to =
        cora_symforce::retractSparserSE2Rotations(
            X_from, eta, 0.2);

    const Eigen::VectorXd transported =
        cora_symforce::transportSparserSE2Tangent(
            X_from, X_to, eta);

    verifyTangent(X_to, transported);

    (void)problem;

    std::cout << "[PASS] Projection vector transport\n";
}

}  // namespace

int main() {
    try {
        const auto problem = makeProblem();

        testRetractionAndTangentProjection(problem);
        testRiemannianGradientDirectionalDerivative(problem);
        testRiemannianHessianFiniteDifference(problem);
        testProjectionVectorTransport(problem);

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(2) MANIFOLD TESTS PASSED\n"
            << "============================================\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTEST FAILURE: " << e.what() << "\n";
        return 1;
    }
}
