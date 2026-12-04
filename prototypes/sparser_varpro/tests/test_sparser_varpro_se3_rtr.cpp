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

void validateAllRotations(
    const Eigen::VectorXd& packed_rotations,
    int num_poses) {

    expect(
        packed_rotations.size() == 9 * num_poses,
        "RTR returned incorrect rotation dimensions.");

    for (int pose = 0; pose < num_poses; ++pose) {
        Eigen::Map<const Eigen::Matrix3d> R(
            packed_rotations.data() + 9 * pose);

        expect(
            (R.transpose() * R -
             Eigen::Matrix3d::Identity()).norm() < 1e-9,
            "RTR returned a non-orthogonal rotation.");

        expect(
            std::abs(R.determinant() - 1.0) < 1e-9,
            "RTR returned an invalid rotation determinant.");
    }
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

void testRiemannianGradientAndHessianFiniteDifference() {
    const std::vector<Pose3State> truth = makeGroundTruth();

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
        factorizeSparserSE3Translations(graph, measurements);

    const SparserSE3ReducedProblem problem =
        buildSparserSE3ReducedProblem(graph, translation);

    std::vector<Pose3State> point = truth;
    point[0].R = point[0].R * rotation(Eigen::Vector3d(2, 1, 3), 0.19);
    point[1].R = point[1].R * rotation(Eigen::Vector3d(1, 2, 3), -0.31);
    point[2].R = point[2].R * rotation(Eigen::Vector3d(3, 1, 2), 0.27);
    point[3].R = point[3].R * rotation(Eigen::Vector3d(1, 3, 2), -0.22);

    const Eigen::VectorXd R = packSparserSE3GraphRotations(point);

    Eigen::VectorXd ambient_dir(R.size());
    for (Eigen::Index i = 0; i < R.size(); ++i) {
        ambient_dir(i) = std::sin(0.41 * static_cast<double>(i + 1)) +
                         0.3 * std::cos(0.17 * static_cast<double>(i + 3));
    }
    const Eigen::VectorXd xi =
        projectSparserSE3AmbientToTangent(R, ambient_dir).normalized();

    const Eigen::VectorXd rgrad =
        evaluateSparserSE3RiemannianGradient(problem, R);
    const Eigen::VectorXd rhvp =
        applySparserSE3RiemannianHessian(problem, R, xi);

    const double h = 1e-6;
    const Eigen::VectorXd R_plus = retractSparserSE3Rotations(R, h * xi);
    const Eigen::VectorXd R_minus = retractSparserSE3Rotations(R, -h * xi);

    const double f_plus =
        evaluateSparserSE3ReducedSquaredCost(problem, R_plus);
    const double f_minus =
        evaluateSparserSE3ReducedSquaredCost(problem, R_minus);

    const double fd_dir_deriv = (f_plus - f_minus) / (2.0 * h);
    const double analytic_dir_deriv = rgrad.dot(xi);
    const double grad_rel_err =
        std::abs(analytic_dir_deriv - fd_dir_deriv) /
        std::max(1.0, std::abs(fd_dir_deriv));

    expect(
        grad_rel_err < 1e-8,
        "Riemannian gradient failed geodesic finite-difference check.");

    const Eigen::VectorXd rgrad_plus =
        evaluateSparserSE3RiemannianGradient(problem, R_plus);
    const Eigen::VectorXd rgrad_minus =
        evaluateSparserSE3RiemannianGradient(problem, R_minus);

    const Eigen::VectorXd fd_rhvp =
        projectSparserSE3AmbientToTangent(
            R, (rgrad_plus - rgrad_minus) / (2.0 * h));

    const double hess_rel_err =
        (rhvp - fd_rhvp).norm() / std::max(1.0, fd_rhvp.norm());

    expect(
        hess_rel_err < 1e-7,
        "Riemannian Hessian-vector product failed geodesic finite-difference check.");

    std::cout
        << "[PASS] Riemannian gradient & HVP geodesic finite difference\n"
        << "       Grad rel err: " << grad_rel_err << '\n'
        << "       HVP  rel err: " << hess_rel_err << '\n';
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
        preconditioned_result.preconditioner_setup_ms >= 0.0 &&
        preconditioned_result.rtr_loop_ms >= 0.0,
        "Preconditioner setup and RTR loop timings were not recorded.");

    validateAllRotations(preconditioned_result.rotations, 4);

    expect(
        (preconditioned_result.rotations.segment<9>(0) -
         X_initial.segment<9>(0)).norm() == 0.0,
        "Preconditioned RTR changed the fixed rotation.");

    std::cout
        << "\n[Preconditioner comparison]\n"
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

    validateAllRotations(result.rotations, 4);

    expect(
        (result.rotations.segment<9>(0) -
         X_initial.segment<9>(0)).norm() == 0.0,
        "RTR changed the fixed reference rotation.");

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

void testHighPerturbationNegativeCurvatureAndRejection() {
    const double pi = std::acos(-1.0);

    std::vector<Pose3State> truth(2);
    truth[0].R = Eigen::Matrix3d::Identity();
    truth[0].t.setZero();
    truth[1].R = Eigen::Matrix3d::Identity();
    truth[1].t.setZero();

    const std::vector<RelativePoseMeasurement3> measurements = {
        makeRelativeMeasurement(truth, 0, 1, 2.0, 1.0)
    };

    const auto graph =
        assembleSparserSE3Graph(truth, measurements);

    const auto translation =
        factorizeSparserSE3Translations(graph, measurements);

    const auto problem =
        buildSparserSE3ReducedProblem(graph, translation);

    std::vector<Pose3State> initial = truth;
    initial[1].R = rotation(
        Eigen::Vector3d::UnitZ(),
        pi - 1e-2);

    const Eigen::VectorXd X_initial =
        packSparserSE3GraphRotations(initial);

    const double initial_cost =
        evaluateSparserSE3ReducedSquaredCost(problem, X_initial);

    SparserSE3RTROptions options;
    options.max_iterations = 100;
    options.gradient_tolerance = 1e-9;
    options.initial_radius = 8.0;
    options.maximum_radius = 20.0;
    options.minimum_radius = 1e-12;
    options.acceptance_threshold = 0.1;
    options.fixed_rotation_poses = {0};

    const SparserSE3RTRResult result =
        optimizeSparserSE3RotationsRTR(
            problem, X_initial, options);

    expect(
        result.negative_curvature_steps >= 1,
        "High-perturbation RTR test did not exercise pTCG negative curvature.");

    expect(
        result.rejected_steps >= 1,
        "High-perturbation RTR test did not exercise trust-region step rejection.");

    expect(
        result.radius_history.size() >= 2 &&
        result.radius_history[1] < options.initial_radius,
        "Trust-region radius did not shrink after rejected step.");

    expect(
        result.converged && result.final_cost < 1e-12,
        "RTR failed to recover and converge after negative-curvature saddle.");

    validateAllRotations(result.rotations, 2);

    std::cout
        << "[PASS] High-perturbation negative curvature & TR rejection\n"
        << "       Initial cost:     " << initial_cost << '\n'
        << "       Final cost:       " << result.final_cost << '\n'
        << "       Neg-curv steps:   " << result.negative_curvature_steps << '\n'
        << "       Rejected steps:   " << result.rejected_steps << '\n'
        << "       Accepted steps:   " << result.accepted_steps << '\n';
}

void testDisconnectedComponentGaugeRTR() {
    std::vector<Pose3State> truth(6);

    truth[0].R = rotation(Eigen::Vector3d::UnitZ(), 0.15);
    truth[0].t << 0.0, 0.0, 0.0;

    truth[1].R = rotation(Eigen::Vector3d::UnitX(), -0.25);
    truth[1].t << 1.0, 0.2, -0.1;

    truth[2].R = rotation(Eigen::Vector3d::UnitY(), 0.40);
    truth[2].t << 2.1, -0.3, 0.4;

    truth[3].R = rotation(Eigen::Vector3d(1, 1, 0), -0.30);
    truth[3].t << 10.0, -5.0, 2.0;

    truth[4].R = rotation(Eigen::Vector3d(0, 1, 2), 0.50);
    truth[4].t << 11.2, -4.5, 2.3;

    truth[5].R = rotation(Eigen::Vector3d(2, 0, 1), -0.18);
    truth[5].t << 12.0, -5.4, 1.7;

    const std::vector<RelativePoseMeasurement3> measurements = {
        makeRelativeMeasurement(truth, 0, 1, 2.0, 3.0),
        makeRelativeMeasurement(truth, 1, 2, 1.5, 2.5),
        makeRelativeMeasurement(truth, 0, 2, 1.0, 1.5),
        makeRelativeMeasurement(truth, 3, 4, 2.2, 2.8),
        makeRelativeMeasurement(truth, 4, 5, 1.3, 3.1),
        makeRelativeMeasurement(truth, 3, 5, 0.9, 1.8)
    };

    const auto graph =
        assembleSparserSE3Graph(truth, measurements);

    const auto translation =
        factorizeSparserSE3Translations(graph, measurements);

    const auto problem =
        buildSparserSE3ReducedProblem(graph, translation);

    std::vector<Pose3State> initial = truth;
    initial[1].R = initial[1].R * rotation(Eigen::Vector3d(1, 2, 3), 0.12);
    initial[2].R = initial[2].R * rotation(Eigen::Vector3d(3, 1, 2), -0.15);
    initial[4].R = initial[4].R * rotation(Eigen::Vector3d(2, 3, 1), -0.18);
    initial[5].R = initial[5].R * rotation(Eigen::Vector3d(1, 1, 2), 0.14);

    const Eigen::VectorXd X_initial =
        packSparserSE3GraphRotations(initial);

    const double initial_cost =
        evaluateSparserSE3ReducedSquaredCost(problem, X_initial);

    SparserSE3RTROptions options;
    options.max_iterations = 120;
    options.gradient_tolerance = 1e-9;
    options.initial_radius = 0.25;
    options.fixed_rotation_poses = {0, 3};
    options.use_regularized_cholesky_preconditioner = true;

    const SparserSE3RTRResult result =
        optimizeSparserSE3RotationsRTR(
            problem, X_initial, options);

    expect(
        result.converged && result.final_cost < initial_cost * 1e-7,
        "Disconnected-component RTR failed to converge.");

    expect(
        (result.rotations.segment<9>(0) -
         X_initial.segment<9>(0)).norm() == 0.0,
        "Disconnected-component RTR modified component 0 anchor (pose 0).");

    expect(
        (result.rotations.segment<9>(9 * 3) -
         X_initial.segment<9>(9 * 3)).norm() == 0.0,
        "Disconnected-component RTR modified component 1 anchor (pose 3).");

    validateAllRotations(result.rotations, 6);

    std::cout
        << "[PASS] Disconnected-component rotational gauge RTR\n"
        << "       Initial cost: " << initial_cost << '\n'
        << "       Final cost:   " << result.final_cost << '\n'
        << "       Iterations:   " << result.iterations << '\n';
}

void testInvalidGaugeAnchorRejected() {
    const auto truth = makeGroundTruth();

    const std::vector<RelativePoseMeasurement3> measurements = {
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

    const std::vector<std::vector<int>> invalid_anchors = {
        {0, 0},
        {-1},
        {4}
    };

    for (const auto& anchors : invalid_anchors) {
        SparserSE3RTROptions options;
        options.fixed_rotation_poses = anchors;

        bool rejected = false;
        try {
            (void)optimizeSparserSE3RotationsRTR(
                problem, initial, options);
        } catch (const std::logic_error&) {
            rejected = true;
        }

        expect(rejected, "Invalid rotational gauge anchor was accepted.");
    }

    std::cout << "[PASS] Invalid rotational gauge validation\n";
}


void testV12ParityAndV13Convergence() {
    using namespace cora_symforce;

    auto rot = [](const Eigen::Vector3d& axis, double angle) {
        return Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
    };

    std::vector<Pose3State> poses(4);
    poses[0] = {rot(Eigen::Vector3d::UnitZ(), 0.10), {0.0, 0.0, 0.0}};
    poses[1] = {rot(Eigen::Vector3d::UnitX(), 0.32), {1.1, -0.2, 0.3}};
    poses[2] = {rot(Eigen::Vector3d::UnitY(), -0.15), {2.0, 0.4, -0.5}};
    poses[3] = {rot(Eigen::Vector3d(1, 2, 1), 0.48), {2.7, 1.0, 0.7}};

    auto meas = [&](std::size_t i, std::size_t j, double ang,
                    const Eigen::Vector3d& ax, const Eigen::Vector3d& t,
                    double kappa, double tau) {
        RelativePoseMeasurement3 m;
        m.i = i; m.j = j; m.R = rot(ax, ang); m.t = t; m.kappa = kappa; m.tau = tau;
        return m;
    };

    const std::vector<RelativePoseMeasurement3> measurements = {
        meas(0, 1, 0.12, Eigen::Vector3d::UnitZ(), {0.9, 0.1, 0.2}, 2.5, 4.0),
        meas(1, 2, -0.17, Eigen::Vector3d::UnitX(), {0.8, -0.3, 0.1}, 0.7, 3.2),
        meas(2, 3, 0.21, Eigen::Vector3d::UnitY(), {1.0, 0.4, -0.2}, 1.2, 0.8),
        meas(0, 3, -0.25, Eigen::Vector3d(1, 2, 1), {2.7, 1.0, 0.7}, 3.0, 2.0),
        meas(0, 2, 0.05, Eigen::Vector3d(1, 1, 1), {2.0, 0.2, 0.8}, 0.5, 1.5)
    };

    const auto graph = assembleSparserSE3Graph(poses, measurements);
    const auto trans = factorizeSparserSE3Translations(graph, measurements);
    const auto reduced = buildSparserSE3ReducedProblem(graph, trans);
    const Eigen::VectorXd R0 = packSparserSE3GraphRotations(poses);

    SparserSE3RTROptions opts_v11;
    opts_v11.use_regularized_cholesky_preconditioner = true;
    opts_v11.preconditioner_max_condition_number = 1e6;
    const auto res_v11 = optimizeSparserSE3RotationsRTR(reduced, R0, opts_v11);

    SparserSE3RTROptions opts_v12 = opts_v11;
    opts_v12.use_row_grouped_operator = true;
    opts_v12.use_row_grouped_preconditioner = true;
    const auto res_v12 = optimizeSparserSE3RotationsRTR(reduced, R0, opts_v12);

    if (!res_v11.converged || !res_v12.converged ||
        res_v11.iterations != res_v12.iterations ||
        std::abs(res_v11.final_cost - res_v12.final_cost) > 1e-13 ||
        (res_v11.rotations - res_v12.rotations).norm() > 1e-12) {
        throw std::runtime_error("RTR V1.1 vs V1.2 RowMajor trajectory parity failed.");
    }

    SparserSE3RTROptions opts_v13 = opts_v12;
    opts_v13.use_adaptive_ptcg_forcing = true;
    opts_v13.forcing_max_tolerance = 0.5;
    opts_v13.preconditioner_max_condition_number = 1e8;
    const auto res_v13 = optimizeSparserSE3RotationsRTR(reduced, R0, opts_v13);

    if (!res_v13.converged ||
        std::abs(res_v13.final_cost - res_v11.final_cost) > 1e-12 ||
        (res_v13.rotations - res_v11.rotations).norm() > 1e-7) {
        throw std::runtime_error("RTR V1.3 adaptive forcing convergence/accuracy check failed.");
    }

    std::cout << "[PASS] End-to-end RTR V1.2 parity (< 1e-12) & V1.3 convergence\n";
}

}  // namespace

int main() {
    try {
        testRiemannianGradientAndHessianFiniteDifference();
        testGaugeFixedRTRConvergence();
        testHighPerturbationNegativeCurvatureAndRejection();
        testDisconnectedComponentGaugeRTR();
        testInvalidGaugeAnchorRejected();
        testV12ParityAndV13Convergence();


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
