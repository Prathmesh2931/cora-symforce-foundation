#include "cora_symforce/sparser_varpro_ptcg.hpp"

#include <Eigen/Core>

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace cora_symforce;

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void testPositiveDefiniteConvergence() {
    Eigen::VectorXd g(2);
    g << 2.0, -4.0;

    const Eigen::VectorXd diagonal =
        (Eigen::Vector2d() << 2.0, 4.0).finished();

    auto H = [&](const Eigen::VectorXd& v) {
        return diagonal.cwiseProduct(v);
    };

    auto M = [&](const Eigen::VectorXd& v) {
        return v.cwiseQuotient(diagonal);
    };

    SparserSE2PTCGOptions options;
    options.relative_tolerance = 1e-12;

    const auto result =
        solveSparserSE2PTCG(g, H, M, 100.0, options);

    const Eigen::VectorXd expected =
        (Eigen::Vector2d() << -1.0, 1.0).finished();

    require(result.converged, "SPD problem did not converge");
    require((result.step - expected).norm() < 1e-10,
            "SPD solution differs from exact solution");
    require(result.predicted_reduction > 0.0,
            "SPD solve did not predict positive reduction");

    std::cout << "[PASS] Positive-definite preconditioned convergence\n";
    std::cout << "       Iterations: " << result.iterations << "\n";
    std::cout << "       Step error: " << (result.step - expected).norm() << "\n";
}

void testTrustRegionBoundary() {
    Eigen::VectorXd g(2);
    g << 3.0, 4.0;

    auto H = [](const Eigen::VectorXd& v) {
        return 2.0 * v;
    };

    SparserSE2PTCGOptions options;
    options.relative_tolerance = 1e-12;

    const double radius = 0.25;
    const auto result =
        solveSparserSE2PTCG(g, H, {}, radius, options);

    require(result.reached_boundary,
            "Trust-region boundary was not detected");
    require(std::abs(result.step.norm() - radius) < 1e-10,
            "Boundary step has incorrect norm");

    std::cout << "[PASS] Trust-region boundary truncation\n";
    std::cout << "       Step norm: " << result.step.norm() << "\n";
}

void testNegativeCurvature() {
    Eigen::VectorXd g(2);
    g << 1.0, 0.5;

    auto H = [](const Eigen::VectorXd& v) {
        return -1.0 * v;
    };

    const double radius = 0.4;
    const auto result =
        solveSparserSE2PTCG(g, H, {}, radius);

    require(result.reached_boundary,
            "Negative-curvature step did not reach boundary");
    require(result.negative_curvature,
            "Negative curvature was not detected");
    require(std::abs(result.step.norm() - radius) < 1e-10,
            "Negative-curvature boundary step has incorrect norm");

    std::cout << "[PASS] Negative-curvature truncation\n";
}

void testZeroGradient() {
    const Eigen::VectorXd g = Eigen::VectorXd::Zero(3);

    auto H = [](const Eigen::VectorXd& v) {
        return v;
    };

    const auto result =
        solveSparserSE2PTCG(g, H, {}, 1.0);

    require(result.converged, "Zero gradient should converge immediately");
    require(result.step.norm() == 0.0, "Zero gradient produced nonzero step");

    std::cout << "[PASS] Zero-gradient termination\n";
}

}  // namespace

int main() {
    try {
        testPositiveDefiniteConvergence();
        testTrustRegionBoundary();
        testNegativeCurvature();
        testZeroGradient();

        std::cout << "============================================\n";
        std::cout << "ALL SPARSER pTCG TESTS PASSED\n";
        std::cout << "============================================\n";
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
