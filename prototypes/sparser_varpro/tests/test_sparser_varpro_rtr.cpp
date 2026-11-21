#include "cora_symforce/pose2.hpp"
#include "cora_symforce/measurement.hpp"
#include "cora_symforce/sparser_varpro_se2_graph.hpp"
#include "cora_symforce/sparser_varpro_se2_translation.hpp"
#include "cora_symforce/sparser_varpro_se2_reduced.hpp"
#include "cora_symforce/sparser_varpro_rtr.hpp"

#include <Eigen/Core>
#include <Eigen/LU>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace cora_symforce;

namespace {

Eigen::Matrix2d makeRotation(double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);

    Eigen::Matrix2d R;
    R << c, -s,
         s,  c;
    return R;
}

Pose2State makePose(double angle, double x, double y) {
    Pose2State p;
    p.R = makeRotation(angle);
    p.t << x, y;
    return p;
}

RelativePoseMeasurement makeRelativeMeasurement(
    std::size_t i,
    std::size_t j,
    const std::vector<Pose2State>& poses) {

    RelativePoseMeasurement m;
    m.i = i;
    m.j = j;

    m.R = poses[i].R.transpose() * poses[j].R;
    m.t = poses[i].R.transpose() * (poses[j].t - poses[i].t);

    m.kappa = 2.0;
    m.tau = 2.0;
    return m;
}

SparserSE2ReducedProblem makeProblem(
    const std::vector<Pose2State>& poses) {

    std::vector<std::pair<std::size_t, std::size_t>> connections;

    for (std::size_t i = 0; i + 1 < poses.size(); ++i) {
        connections.emplace_back(i, i + 1);
    }

    if (poses.size() >= 3) {
        connections.emplace_back(0, 2);
    }

    if (poses.size() >= 4) {
        connections.emplace_back(1, 3);
    }

    std::vector<RelativePoseMeasurement> measurements;
    measurements.reserve(connections.size());

    for (const auto& [i, j] : connections) {
        measurements.push_back(
            makeRelativeMeasurement(i, j, poses));
    }

    const auto graph =
        assembleSparserSE2Graph(poses, measurements);

    const auto translation =
        factorizeSparserSE2Translations(graph, measurements);

    return buildSparserSE2ReducedProblem(graph, translation);
}

Eigen::VectorXd packRotations(const std::vector<double>& angles) {
    Eigen::VectorXd Xc(4 * static_cast<Eigen::Index>(angles.size()));

    for (std::size_t i = 0; i < angles.size(); ++i) {
        const Eigen::Matrix2d R = makeRotation(angles[i]);
        const Eigen::Index offset = 4 * static_cast<Eigen::Index>(i);

        // Column-major vec(R).
        Xc(offset + 0) = R(0, 0);
        Xc(offset + 1) = R(1, 0);
        Xc(offset + 2) = R(0, 1);
        Xc(offset + 3) = R(1, 1);
    }

    return Xc;
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void checkRotationsRemainOnSO2(const Eigen::VectorXd& Xc) {
    for (Eigen::Index i = 0; i < Xc.size() / 4; ++i) {
        Eigen::Map<const Eigen::Matrix2d> R(Xc.data() + 4 * i);

        require(
            (R.transpose() * R - Eigen::Matrix2d::Identity()).norm()
                < 1e-10,
            "RTR returned a non-orthogonal rotation");

        require(
            std::abs(R.determinant() - 1.0) < 1e-10,
            "RTR returned a rotation with determinant different from +1");
    }
}

void testRTRReducesObjective() {
    const std::vector<Pose2State> true_poses = {
        makePose( 0.00, 0.0, 0.0),
        makePose( 0.35, 1.0, 0.2),
        makePose(-0.20, 1.8, 0.9),
        makePose( 0.55, 2.5, 1.4)
    };

    const auto problem = makeProblem(true_poses);

    const Eigen::VectorXd initial_rotations =
        packRotations({
            0.25,
            0.35 - 0.20,
            -0.20 + 0.18,
            0.55 - 0.28
        });

    SparserSE2RTROptions options;
    options.max_iterations = 100;
    options.gradient_tolerance = 1e-7;
    options.initial_radius = 0.25;
    options.maximum_radius = 2.0;
    options.ptcg_options.max_iterations = 80;
    options.ptcg_options.relative_tolerance = 1e-5;

    const auto result =
        optimizeSparserSE2RotationsRTR(
            problem, initial_rotations, options);

    checkRotationsRemainOnSO2(result.rotations);

    std::cout << "Initial objective: " << result.initial_cost << "\n";
    std::cout << "Final objective:   " << result.final_cost << "\n";
    std::cout << "Final gradient:    " << result.gradient_norm << "\n";
    std::cout << "RTR iterations:    " << result.iterations << "\n";
    std::cout << "Accepted steps:    " << result.accepted_steps << "\n";
    std::cout << "Rejected steps:    " << result.rejected_steps << "\n";
    std::cout << "Final radius:      " << result.final_radius << "\n";
    std::cout << "Status:            " << result.status << "\n";

    require(
        result.final_cost < result.initial_cost,
        "RTR did not reduce the reduced objective");

    require(
        result.final_cost >= 0.0,
        "RTR returned a negative squared objective");

    require(
        result.accepted_steps > 0,
        "RTR did not accept any optimization steps");

    std::cout << "[PASS] RTR objective reduction\n";
    std::cout << "[PASS] RTR rotations remain on SO(2)\n";
}

void testRTRAtExactSolution() {
    const std::vector<Pose2State> poses = {
        makePose(0.0, 0.0, 0.0),
        makePose(0.2, 1.0, 0.3),
        makePose(0.5, 1.8, 0.8)
    };

    const auto problem = makeProblem(poses);

    const Eigen::VectorXd exact_rotations =
        packRotations({0.0, 0.2, 0.5});

    SparserSE2RTROptions options;
    options.gradient_tolerance = 1e-8;

    const auto result =
        optimizeSparserSE2RotationsRTR(
            problem, exact_rotations, options);

    require(result.converged,
            "RTR should terminate at the exact solution");

    require(result.gradient_norm <= options.gradient_tolerance,
            "Exact solution has gradient above tolerance");

    std::cout << "[PASS] RTR stationary-point termination\n";
}


void testRTRWithRegularizedPreconditioner() {
    const std::vector<Pose2State> true_poses = {
        makePose( 0.00, 0.0, 0.0),
        makePose( 0.35, 1.0, 0.2),
        makePose(-0.20, 1.8, 0.9),
        makePose( 0.55, 2.5, 1.4)
    };

    const auto problem = makeProblem(true_poses);

    const Eigen::VectorXd initial_rotations =
        packRotations({
            0.25,
            0.35 - 0.20,
            -0.20 + 0.18,
            0.55 - 0.28
        });

    SparserSE2RTROptions identity_options;
    identity_options.max_iterations = 100;
    identity_options.gradient_tolerance = 1e-7;
    identity_options.initial_radius = 0.25;
    identity_options.maximum_radius = 2.0;
    identity_options.ptcg_options.max_iterations = 80;
    identity_options.ptcg_options.relative_tolerance = 1e-5;

    const auto identity_result =
        optimizeSparserSE2RotationsRTR(
            problem, initial_rotations, identity_options);

    SparserSE2RTROptions cholesky_options = identity_options;
    cholesky_options.use_regularized_cholesky_preconditioner = true;
    cholesky_options.preconditioner_max_condition_number = 1e6;

    const auto cholesky_result =
        optimizeSparserSE2RotationsRTR(
            problem, initial_rotations, cholesky_options);

    checkRotationsRemainOnSO2(cholesky_result.rotations);

    std::cout << "\nIdentity preconditioning:\n"
              << "  Final cost: " << identity_result.final_cost << "\n"
              << "  RTR iterations: " << identity_result.iterations << "\n"
              << "  Total pTCG iterations: "
              << identity_result.total_ptcg_iterations << "\n";

    std::cout << "Regularized Cholesky preconditioning:\n"
              << "  Final cost: " << cholesky_result.final_cost << "\n"
              << "  RTR iterations: " << cholesky_result.iterations << "\n"
              << "  Total pTCG iterations: "
              << cholesky_result.total_ptcg_iterations << "\n"
              << "  Regularization mu: "
              << cholesky_result.preconditioner_regularization << "\n"
              << "  Condition bound: "
              << cholesky_result.preconditioner_condition_number_upper_bound
              << "\n";

    require(cholesky_result.preconditioner_regularization > 0.0,
            "RTR did not construct the regularized preconditioner");

    require(cholesky_result.preconditioner_condition_number_upper_bound
                < 1e6,
            "RTR preconditioner condition bound exceeds target");

    require(cholesky_result.final_cost < cholesky_result.initial_cost,
            "Preconditioned RTR did not reduce the objective");

    require(cholesky_result.accepted_steps > 0,
            "Preconditioned RTR accepted no steps");

    require(cholesky_result.converged,
            "Preconditioned RTR did not converge");

    const double cost_difference =
        std::abs(cholesky_result.final_cost - identity_result.final_cost);

    require(cost_difference < 1e-8,
            "Preconditioned RTR and identity RTR reached different costs");

    std::cout << "[PASS] RTR with regularized Cholesky preconditioning\n";
    std::cout << "[PASS] Identity/preconditioned objective agreement\n";
}

}  // namespace

int main() {
    try {
        testRTRReducesObjective();
        testRTRWithRegularizedPreconditioner();
        testRTRAtExactSolution();

        std::cout << "============================================\n";
        std::cout << "ALL SPARSER RTR TESTS PASSED\n";
        std::cout << "============================================\n";
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
