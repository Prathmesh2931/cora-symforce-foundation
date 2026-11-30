#include "cora_symforce/sparser_varpro_se3_rtr.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace cora_symforce;

void expect(bool condition, const char* message) {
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

std::vector<Pose3State> makeGroundTruth() {
    std::vector<Pose3State> poses(4);

    poses[0].R = rotation(
        Eigen::Vector3d::UnitZ(), 0.1);
    poses[0].t.setZero();

    poses[1].R = rotation(
        Eigen::Vector3d::UnitX(), 0.32);
    poses[1].t << 1.1, -0.2, 0.3;

    poses[2].R = rotation(
        Eigen::Vector3d::UnitY(), -0.15);
    poses[2].t << 2.0, 0.4, -0.5;

    poses[3].R = rotation(
        Eigen::Vector3d(1, 2, 1), 0.48);
    poses[3].t << 2.7, 1.0, 0.7;

    return poses;
}

RelativePoseMeasurement3 makeRelativeMeasurement(
    const std::vector<Pose3State>& poses,
    std::size_t i,
    std::size_t j,
    double kappa,
    double tau) {

    RelativePoseMeasurement3 m;

    m.i = i;
    m.j = j;

    m.R = poses[i].R.transpose() * poses[j].R;

    m.t =
        poses[i].R.transpose() *
        (poses[j].t - poses[i].t);

    m.kappa = kappa;
    m.tau = tau;

    return m;
}

void testGaugeFixedRTRConvergence() {
    const std::vector<Pose3State> truth =
        makeGroundTruth();

    const std::vector<RelativePoseMeasurement3> measurements = {
        makeRelativeMeasurement(truth, 0, 1, 2.5, 4.0),
        makeRelativeMeasurement(truth, 1, 2, 0.7, 3.2),
        makeRelativeMeasurement(truth, 2, 3, 1.2, 0.8),
        makeRelativeMeasurement(truth, 0, 3, 3.0, 2.0),
        makeRelativeMeasurement(truth, 0, 2, 0.5, 1.5)
    };

    const SparserSE3GraphAssembly graph =
        assembleSparserSE3Graph(truth, measurements);

    const SparserSE3TranslationFactorization translation =
        factorizeSparserSE3Translations(
            graph, measurements);

    const SparserSE3ReducedProblem problem =
        buildSparserSE3ReducedProblem(
            graph, translation);

    // Perturb all non-anchor rotations.
    std::vector<Pose3State> initial = truth;

    initial[1].R =
        initial[1].R *
        rotation(Eigen::Vector3d(1, 2, 3), 0.045);

    initial[2].R =
        initial[2].R *
        rotation(Eigen::Vector3d(2, 1, 1), -0.035);

    initial[3].R =
        initial[3].R *
        rotation(Eigen::Vector3d(1, 3, 2), 0.055);

    const Eigen::VectorXd X_initial =
        packSparserSE3GraphRotations(initial);

    const double initial_cost =
        evaluateSparserSE3ReducedSquaredCost(
            problem, X_initial);

    SparserSE3RTROptions options;

    options.max_iterations = 120;
    options.gradient_tolerance = 1e-9;
    options.initial_radius = 0.1;
    options.maximum_radius = 2.0;
    options.minimum_radius = 1e-12;

    options.fixed_rotation_poses = {0};

    options.ptcg_options.max_iterations = 150;
    options.ptcg_options.relative_tolerance = 1e-8;
    options.ptcg_options.absolute_tolerance = 1e-12;

    const SparserSE3RTRResult result =
        optimizeSparserSE3RotationsRTR(
            problem, X_initial, options);

    expect(
        result.final_cost < initial_cost * 1e-7,
        "RTR did not sufficiently reduce the objective.");

    // Run the same problem with regularized Cholesky
    // preconditioning. All other options remain identical.
    SparserSE3RTROptions preconditioned_options = options;

    preconditioned_options.use_regularized_cholesky_preconditioner = true;
    preconditioned_options.preconditioner_max_condition_number = 1e6;

    const SparserSE3RTRResult preconditioned_result =
        optimizeSparserSE3RotationsRTR(
            problem, X_initial, preconditioned_options);

    expect(
        preconditioned_result.final_cost < initial_cost * 1e-7,
        "Preconditioned RTR did not sufficiently reduce the objective.");

    expect(
        preconditioned_result.final_cost <=
            initial_cost + 1e-12,
        "Preconditioned RTR increased the objective.");

    expect(
        preconditioned_result.preconditioner_regularization > 0.0,
        "Preconditioner regularization was not reported.");

    expect(
        preconditioned_result.preconditioner_condition_number_upper_bound
            <= 1e6,
        "Preconditioner condition-number bound exceeds target.");

    expect(
        preconditioned_result.rotations.size() == X_initial.size(),
        "Preconditioned RTR returned incorrect dimensions.");

    expect(
        (preconditioned_result.rotations.segment<9>(0) -
         X_initial.segment<9>(0)).norm() == 0.0,
        "Preconditioned RTR changed the fixed rotation.");

    std::cout
        << "\\n[Preconditioner comparison]\\n"
        << "  Identity PTCG iterations: "
        << result.total_ptcg_iterations << '\n'
        << "  Cholesky PTCG iterations: "
        << preconditioned_result.total_ptcg_iterations << '\n'
        << "  Identity final cost: "
        << result.final_cost << '\n'
        << "  Cholesky final cost: "
        << preconditioned_result.final_cost << '\n'
        << "  Regularization: "
        << preconditioned_result.preconditioner_regularization << '\n'
        << "  Condition bound: "
        << preconditioned_result.preconditioner_condition_number_upper_bound
        << '\n';

    expect(
        result.final_cost <= initial_cost,
        "RTR increased the final objective.");

    expect(
        result.rotations.size() == X_initial.size(),
        "RTR returned incorrect rotation dimensions.");

    // The reference rotation must remain exactly fixed.
    expect(
        (result.rotations.segment<9>(0) -
         X_initial.segment<9>(0)).norm() == 0.0,
        "RTR changed the fixed reference rotation.");

    // Validate every returned rotation.
    for (int pose = 0; pose < 4; ++pose) {

        Eigen::Map<const Eigen::Matrix3d> R(
            result.rotations.data() + 9 * pose);

        expect(
            (R.transpose() * R -
             Eigen::Matrix3d::Identity()).norm() < 1e-9,
            "RTR returned a non-orthogonal rotation.");

        expect(
            std::abs(R.determinant() - 1.0) < 1e-9,
            "RTR returned an invalid rotation determinant.");
    }

    // Accepted objective values must be monotonic.
    for (std::size_t i = 1;
         i < result.cost_history.size(); ++i) {

        expect(
            result.cost_history[i] <=
                result.cost_history[i - 1] + 1e-12,
            "RTR cost history is not monotonic.");
    }

    std::cout
        << "[PASS] Gauge-fixed SE3 RTR convergence\n"
        << "       Initial cost: " << initial_cost << '\n'
        << "       Final cost:   " << result.final_cost << '\n'
        << "       Gradient:     " << result.gradient_norm << '\n'
        << "       Iterations:   " << result.iterations << '\n'
        << "       Accepted:     " << result.accepted_steps << '\n'
        << "       Rejected:     " << result.rejected_steps << '\n'
        << "       PTCG total:   "
        << result.total_ptcg_iterations << '\n'
        << "       Status:       " << result.status << '\n';
}

void testInvalidGaugeAnchorRejected() {
    const auto truth = makeGroundTruth();

    const auto measurements = {
        makeRelativeMeasurement(truth, 0, 1, 1.0, 1.0),
        makeRelativeMeasurement(truth, 1, 2, 1.0, 1.0),
        makeRelativeMeasurement(truth, 2, 3, 1.0, 1.0)
    };

    const auto graph =
        assembleSparserSE3Graph(truth, measurements);

    const auto translation =
        factorizeSparserSE3Translations(graph, measurements);

    const auto problem =
        buildSparserSE3ReducedProblem(graph, translation);

    const Eigen::VectorXd initial =
        packSparserSE3GraphRotations(truth);

    SparserSE3RTROptions options;
    options.fixed_rotation_poses = {0, 0};

    bool rejected = false;

    try {
        (void)optimizeSparserSE3RotationsRTR(
            problem, initial, options);

    } catch (const std::invalid_argument&) {
        rejected = true;
    }

    expect(rejected, "Duplicate rotational gauge anchor was accepted.");

    std::cout << "[PASS] Invalid rotational gauge validation\n";
}

}  // namespace

int main() {
    try {
        testGaugeFixedRTRConvergence();
        testInvalidGaugeAnchorRejected();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(3) RTR TESTS PASSED\n"
            << "============================================\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "\nTEST FAILURE: "
                  << error.what() << '\n';
        return 1;
    }
}
