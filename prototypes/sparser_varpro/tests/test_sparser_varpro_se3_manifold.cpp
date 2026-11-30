#include "cora_symforce/sparser_varpro_se3_manifold.hpp"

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

Eigen::Matrix3d rotation(
    const Eigen::Vector3d& axis,
    double angle) {

    return Eigen::AngleAxisd(
        angle, axis.normalized()).toRotationMatrix();
}

Eigen::Matrix3d hat(const Eigen::Vector3d& w) {
    Eigen::Matrix3d W;

    W << 0.0, -w.z(),  w.y(),
         w.z(),  0.0, -w.x(),
        -w.y(),  w.x(),  0.0;

    return W;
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

Eigen::Matrix3d unpack(
    const Eigen::VectorXd& X,
    int pose) {

    Eigen::Map<const Eigen::Matrix3d> block(
        X.data() + 9 * pose);

    return block;
}

void setBlock(
    Eigen::VectorXd& X,
    int pose,
    const Eigen::Matrix3d& block) {

    Eigen::Map<Eigen::Matrix3d> mapped(
        X.data() + 9 * pose);

    mapped = block;
}

struct Fixture {
    std::vector<Pose3State> poses;
    std::vector<RelativePoseMeasurement3> measurements;

    SparserSE3GraphAssembly graph;
    SparserSE3TranslationFactorization translation;
    SparserSE3ReducedProblem reduced;
};

Fixture makeFixture() {
    Fixture f;

    f.poses = {
        makePose( 0.10, Eigen::Vector3d::UnitZ(), 0.0, 0.0, 0.0),
        makePose( 0.32, Eigen::Vector3d::UnitX(), 1.1, -0.2, 0.3),
        makePose(-0.15, Eigen::Vector3d::UnitY(), 2.0, 0.4, -0.5),
        makePose( 0.48, Eigen::Vector3d(1, 2, 1), 2.7, 1.0, 0.7)
    };

    f.measurements = {
        makeMeasurement(0, 1,  0.12, Eigen::Vector3d::UnitZ(),
                        {0.9, 0.1, 0.2}, 2.5, 4.0),

        makeMeasurement(1, 2, -0.17, Eigen::Vector3d::UnitX(),
                        {0.8, -0.3, 0.1}, 0.7, 3.2),

        makeMeasurement(2, 3,  0.21, Eigen::Vector3d::UnitY(),
                        {1.0, 0.4, -0.2}, 1.2, 0.8),

        makeMeasurement(0, 3, -0.25, Eigen::Vector3d(1, 2, 1),
                        {2.7, 1.0, 0.7}, 3.0, 2.0),

        makeMeasurement(0, 2,  0.05, Eigen::Vector3d(1, 1, 1),
                        {2.0, 0.2, 0.8}, 0.5, 1.5)
    };

    f.graph = assembleSparserSE3Graph(
        f.poses, f.measurements);

    f.translation = factorizeSparserSE3Translations(
        f.graph, f.measurements);

    f.reduced = buildSparserSE3ReducedProblem(
        f.graph, f.translation);

    return f;
}

Eigen::VectorXd makeTangent(
    const Eigen::VectorXd& Xc) {

    const int n = static_cast<int>(Xc.size() / 9);

    Eigen::VectorXd eta =
        Eigen::VectorXd::Zero(Xc.size());

    for (int p = 0; p < n; ++p) {

        Eigen::Vector3d omega(
            std::sin(0.41 * (p + 1)),
            std::cos(0.27 * (p + 2)),
            std::sin(0.33 * (p + 3)));

        omega *= 0.2;

        setBlock(
            eta, p,
            unpack(Xc, p) * hat(omega));
    }

    return eta;
}

void verifyRotations(const Eigen::VectorXd& Xc) {
    expect(
        Xc.size() > 0 && Xc.size() % 9 == 0,
        "Rotation vector dimensions are invalid.");

    for (int p = 0; p < Xc.size() / 9; ++p) {

        const Eigen::Matrix3d R = unpack(Xc, p);

        expect(
            (R.transpose() * R -
             Eigen::Matrix3d::Identity()).norm() < 2e-12,
            "Rotation lost orthogonality.");

        expect(
            std::abs(R.determinant() - 1.0) < 2e-12,
            "Rotation determinant is not +1.");
    }
}

void verifyTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta) {

    expect(
        Xc.size() == eta.size(),
        "Tangent vector dimension mismatch.");

    for (int p = 0; p < Xc.size() / 9; ++p) {

        const Eigen::Matrix3d R = unpack(Xc, p);
        const Eigen::Matrix3d E = unpack(eta, p);

        expect(
            (R.transpose() * E +
             E.transpose() * R).norm() < 2e-10,
            "Vector does not satisfy the SO(3) tangent condition.");
    }
}

void testRetractionAndProjection() {
    const auto f = makeFixture();

    const Eigen::VectorXd Xc =
        packSparserSE3GraphRotations(f.poses);

    const Eigen::VectorXd eta =
        makeTangent(Xc);

    const Eigen::VectorXd retracted =
        retractSparserSE3Rotations(Xc, eta, 0.35);

    verifyRotations(retracted);

    Eigen::VectorXd ambient(Xc.size());

    for (Eigen::Index k = 0; k < ambient.size(); ++k) {
        ambient(k) =
            std::sin(0.31 * static_cast<double>(k + 1));
    }

    const Eigen::VectorXd projected =
        projectSparserSE3AmbientToTangent(Xc, ambient);

    verifyTangent(Xc, projected);

    const Eigen::VectorXd projected_twice =
        projectSparserSE3AmbientToTangent(Xc, projected);

    expect(
        (projected_twice - projected).norm() < 1e-12,
        "Tangent projection is not idempotent.");

    // Orthogonal projection residual must be normal to tangent space.
    const Eigen::VectorXd normal =
        ambient - projected;

    expect(
        std::abs(normal.dot(projected)) <
            1e-10 * std::max(1.0, normal.norm() * projected.norm()),
        "Tangent projection failed orthogonality check.");

    std::cout
        << "[PASS] SO(3) Rodrigues retraction\n"
        << "[PASS] Tangent projection and idempotence\n";
}

void testRiemannianGradientDirectionalDerivative() {
    const auto f = makeFixture();

    const Eigen::VectorXd Xc =
        packSparserSE3GraphRotations(f.poses);

    const Eigen::VectorXd eta =
        makeTangent(Xc);

    const Eigen::VectorXd gradient =
        evaluateSparserSE3RiemannianGradient(
            f.reduced, Xc);

    verifyTangent(Xc, gradient);

    const double eps = 1e-6;

    const Eigen::VectorXd X_plus =
        retractSparserSE3Rotations(Xc, eta, eps);

    const Eigen::VectorXd X_minus =
        retractSparserSE3Rotations(Xc, eta, -eps);

    const double f_plus =
        evaluateSparserSE3ReducedSquaredCost(
            f.reduced, X_plus);

    const double f_minus =
        evaluateSparserSE3ReducedSquaredCost(
            f.reduced, X_minus);

    const double finite_difference =
        (f_plus - f_minus) / (2.0 * eps);

    const double analytic =
        sparserSE3TangentInnerProduct(gradient, eta);

    const double relative_error =
        std::abs(finite_difference - analytic) /
        std::max(1.0, std::abs(analytic));

    expect(
        relative_error < 2e-7,
        "Riemannian gradient directional derivative mismatch.");

    std::cout
        << "[PASS] Riemannian gradient directional derivative\n"
        << "       Finite difference: " << finite_difference << '\n'
        << "       Analytic:          " << analytic << '\n'
        << "       Relative error:    " << relative_error << '\n';
}

void testRiemannianHessianFiniteDifference() {
    const auto f = makeFixture();

    const Eigen::VectorXd Xc =
        packSparserSE3GraphRotations(f.poses);

    const Eigen::VectorXd eta =
        makeTangent(Xc);

    const Eigen::VectorXd hessian_eta =
        applySparserSE3RiemannianHessian(
            f.reduced, Xc, eta);

    verifyTangent(Xc, hessian_eta);

    const double eps = 2e-5;

    const Eigen::VectorXd X_plus =
        retractSparserSE3Rotations(Xc, eta, eps);

    const Eigen::VectorXd X_minus =
        retractSparserSE3Rotations(Xc, eta, -eps);

    const Eigen::VectorXd g_plus =
        evaluateSparserSE3RiemannianGradient(
            f.reduced, X_plus);

    const Eigen::VectorXd g_minus =
        evaluateSparserSE3RiemannianGradient(
            f.reduced, X_minus);

    const Eigen::VectorXd g_plus_back =
        transportSparserSE3Tangent(
            X_plus, Xc, g_plus);

    const Eigen::VectorXd g_minus_back =
        transportSparserSE3Tangent(
            X_minus, Xc, g_minus);

    const Eigen::VectorXd finite_difference =
        (g_plus_back - g_minus_back) / (2.0 * eps);

    const double relative_error =
        (finite_difference - hessian_eta).norm() /
        std::max(1.0, hessian_eta.norm());

    expect(
        relative_error < 3e-6,
        "Riemannian Hessian finite-difference mismatch.");

    std::cout
        << "[PASS] Riemannian Hessian-vector product\n"
        << "       Relative error: " << relative_error << '\n';
}

void testProjectionVectorTransport() {
    const auto f = makeFixture();

    const Eigen::VectorXd X_from =
        packSparserSE3GraphRotations(f.poses);

    const Eigen::VectorXd eta =
        makeTangent(X_from);

    const Eigen::VectorXd X_to =
        retractSparserSE3Rotations(X_from, eta, 0.2);

    const Eigen::VectorXd transported =
        transportSparserSE3Tangent(
            X_from, X_to, eta);

    verifyTangent(X_to, transported);

    expect(
        transported.allFinite(),
        "Transport produced non-finite entries.");

    std::cout << "[PASS] Projection vector transport\n";
}

void testValidationAndMetric() {
    const auto f = makeFixture();

    const Eigen::VectorXd Xc =
        packSparserSE3GraphRotations(f.poses);

    const Eigen::VectorXd eta =
        makeTangent(Xc);

    const double norm =
        sparserSE3TangentNorm(eta);

    expect(norm > 0.0, "Tangent norm should be positive.");

    expect(
        std::abs(
            sparserSE3TangentInnerProduct(eta, eta) -
            norm * norm) < 1e-12,
        "Tangent inner product and norm are inconsistent.");

    bool invalid_rotation_rejected = false;

    try {
        Eigen::VectorXd invalid = Xc;
        invalid(0) += 0.1;

        (void)projectSparserSE3AmbientToTangent(
            invalid, eta);

    } catch (const std::invalid_argument&) {
        invalid_rotation_rejected = true;
    }

    expect(
        invalid_rotation_rejected,
        "Invalid SO(3) rotation was not rejected.");

    bool invalid_tangent_rejected = false;

    try {
        Eigen::VectorXd invalid_eta =
            Eigen::VectorXd::Ones(Xc.size());

        (void)retractSparserSE3Rotations(
            Xc, invalid_eta);

    } catch (const std::invalid_argument&) {
        invalid_tangent_rejected = true;
    }

    expect(
        invalid_tangent_rejected,
        "Invalid tangent vector was not rejected.");

    std::cout
        << "[PASS] Tangent metric consistency\n"
        << "[PASS] Invalid rotation and tangent validation\n";
}

}  // namespace

int main() {
    try {
        testRetractionAndProjection();
        testRiemannianGradientDirectionalDerivative();
        testRiemannianHessianFiniteDifference();
        testProjectionVectorTransport();
        testValidationAndMetric();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(3) MANIFOLD TESTS PASSED\n"
            << "============================================\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "\nTEST FAILURE: "
                  << error.what() << '\n';
        return 1;
    }
}
