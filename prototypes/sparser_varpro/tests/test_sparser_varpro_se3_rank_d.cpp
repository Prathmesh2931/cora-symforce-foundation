#include "cora_symforce/sparser_varpro_se3_g2o_dataset.hpp"
#include "cora_symforce/sparser_varpro_se3_graph.hpp"
#include "cora_symforce/sparser_varpro_se3_manifold.hpp"
#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"
#include "cora_symforce/sparser_varpro_se3_reduced.hpp"
#include "cora_symforce/sparser_varpro_se3_rtr.hpp"
#include "cora_symforce/sparser_varpro_se3_translation.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cora_symforce;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

struct SyntheticGraph {
    std::vector<Pose3State> gt_poses;
    std::vector<RelativePoseMeasurement3> measurements;
    SparserSE3GraphAssembly assembly;
    SparserSE3TranslationFactorization translation;
    SparserSE3ReducedProblem problem;
};

SyntheticGraph buildSyntheticLoopGraph(int num_poses, unsigned int seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);

    SyntheticGraph g;
    g.gt_poses.resize(static_cast<std::size_t>(num_poses));
    g.gt_poses[0].R = Eigen::Matrix3d::Identity();
    g.gt_poses[0].t = Eigen::Vector3d::Zero();

    for (int i = 1; i < num_poses; ++i) {
        const Eigen::Vector3d axis =
            Eigen::Vector3d(normal(rng), normal(rng), normal(rng)).normalized();
        const double angle = 0.35 * normal(rng);
        g.gt_poses[static_cast<std::size_t>(i)].R =
            Eigen::AngleAxisd(angle, axis).toRotationMatrix();
        g.gt_poses[static_cast<std::size_t>(i)].t =
            Eigen::Vector3d(1.5 * i + 0.2 * normal(rng),
                            0.5 * std::sin(0.6 * i),
                            0.4 * std::cos(0.4 * i));
    }

    auto add_edge = [&](int i, int j, double kappa, double tau) {
        const auto& pi = g.gt_poses[static_cast<std::size_t>(i)];
        const auto& pj = g.gt_poses[static_cast<std::size_t>(j)];
        RelativePoseMeasurement3 m;
        m.i = static_cast<std::size_t>(i);
        m.j = static_cast<std::size_t>(j);
        m.R = pi.R.transpose() * pj.R;
        m.t = pi.R.transpose() * (pj.t - pi.t);
        m.kappa = kappa;
        m.tau = tau;
        g.measurements.push_back(m);
    };

    // Odometry chain + multi-scale loop closures
    for (int i = 0; i + 1 < num_poses; ++i) {
        add_edge(i, i + 1, 15.0, 10.0);
    }
    add_edge(0, num_poses - 1, 12.0, 8.0);
    if (num_poses >= 8) {
        add_edge(1, num_poses - 2, 10.0, 6.0);
        add_edge(2, num_poses / 2, 8.0, 5.0);
    }

    g.assembly = assembleSparserSE3Graph(g.gt_poses, g.measurements);
    g.translation = factorizeSparserSE3Translations(g.assembly, g.measurements);
    g.problem = buildSparserSE3ReducedProblem(g.assembly, g.translation);
    return g;
}

Eigen::VectorXd liftSO3ToStiefelZeroPadded(
    const Eigen::VectorXd& Xc_so3,
    int stiefel_rank) {
    const Eigen::Index n = Xc_so3.size() / 9;
    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    Eigen::VectorXd out = Eigen::VectorXd::Zero(stride * n);

    using RowBlock = Eigen::Matrix<double, 3, Eigen::Dynamic, Eigen::RowMajor>;
    for (Eigen::Index pose = 0; pose < n; ++pose) {
        Eigen::Map<const Eigen::Matrix3d> R(Xc_so3.data() + 9 * pose);
        Eigen::Map<RowBlock> Y(out.data() + stride * pose, 3, stiefel_rank);
        Y.setZero();
        // RowMajor 3xD stores row r at offset r*D, which matches ColumnMajor R^T
        Y.leftCols<3>() = R.transpose();
    }
    return out;
}

void testStiefelGeometryAndFiniteDifferences() {
    const auto g = buildSyntheticLoopGraph(10, 101);
    const int n = g.problem.translation.num_poses;

    for (int D : {4, 5}) {
        const Eigen::VectorXd Y = sampleRandomSparserSE3Stiefel(n, D, 202 + D, true);

        // Random ambient vector -> tangent projection
        std::mt19937 rng(303 + D);
        std::normal_distribution<double> normal(0.0, 1.0);
        Eigen::VectorXd ambient(Y.size());
        for (Eigen::Index k = 0; k < ambient.size(); ++k) {
            ambient[k] = normal(rng);
        }
        ambient.head(3 * D).setZero();  // gauge pose 0

        Eigen::VectorXd eta = projectSparserSE3StiefelAmbientToTangent(Y, ambient, D);
        eta /= sparserSE3StiefelTangentNorm(eta, D);

        // 1. Retraction stays on St(3, D)^N and is second-order accurate
        const double t_step = 1e-4;
        const Eigen::VectorXd Y_ret = retractSparserSE3StiefelPolar(Y, eta, D, t_step);
        const double second_order_err = (Y_ret - (Y + t_step * eta)).norm();
        require(
            second_order_err < 1e-7,
            "Polar retraction is not second-order accurate at D=" + std::to_string(D));

        // 2. Finite-difference Riemannian gradient directional derivative
        const Eigen::VectorXd grad_e =
            evaluateSparserSE3ReducedGradientRankD(g.problem, Y, D);
        const Eigen::VectorXd grad_r =
            projectSparserSE3StiefelAmbientToTangent(Y, grad_e, D);

        const double eps = 1e-5;
        const Eigen::VectorXd Y_plus = retractSparserSE3StiefelPolar(Y, eta, D, eps);
        const Eigen::VectorXd Y_minus = retractSparserSE3StiefelPolar(Y, eta, D, -eps);
        const double f_plus = evaluateSparserSE3ReducedSquaredCostRankD(g.problem, Y_plus, D);
        const double f_minus = evaluateSparserSE3ReducedSquaredCostRankD(g.problem, Y_minus, D);

        const double fd_dir = (f_plus - f_minus) / (2.0 * eps);
        const double analytic_dir = grad_r.dot(eta);
        const double grad_rel_err =
            std::abs(fd_dir - analytic_dir) / std::max(1.0, std::abs(analytic_dir));
        if (!(grad_rel_err < 1e-8)) {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(12)
                << "Riemannian gradient FD mismatch at D=" << D
                << ": rel_err=" << grad_rel_err
                << " fd=" << fd_dir << " analytic=" << analytic_dir;
            throw std::runtime_error(oss.str());
        }

        // 3. Finite-difference Riemannian Hessian-vector product
        const Eigen::VectorXd grad_r_plus = projectSparserSE3StiefelAmbientToTangent(
            Y_plus, evaluateSparserSE3ReducedGradientRankD(g.problem, Y_plus, D), D);
        const Eigen::VectorXd grad_r_minus = projectSparserSE3StiefelAmbientToTangent(
            Y_minus, evaluateSparserSE3ReducedGradientRankD(g.problem, Y_minus, D), D);

        const Eigen::VectorXd fd_hvp = projectSparserSE3StiefelAmbientToTangent(
            Y, (grad_r_plus - grad_r_minus) / (2.0 * eps), D);
        const Eigen::VectorXd analytic_hvp =
            applySparserSE3StiefelRiemannianHessian(g.problem, Y, eta, grad_e, D, true);

        const double hvp_rel_err =
            (fd_hvp - analytic_hvp).norm() / std::max(1.0, analytic_hvp.norm());
        require(
            hvp_rel_err < 1e-7,
            "Riemannian Hessian FD mismatch at D=" + std::to_string(D) +
                ": rel_err=" + std::to_string(hvp_rel_err));
    }
    std::cout << "[PASS] Stiefel geometry & finite-difference derivatives (D=4, 5)\n";
}

void testZeroPaddedParityWithRank3() {
    const auto g = buildSyntheticLoopGraph(8, 404);
    const Eigen::VectorXd Xc_d3 = packSparserSE3GraphRotations(g.gt_poses);
    const double cost_d3 = evaluateSparserSE3ReducedSquaredCost(g.problem, Xc_d3);
    const Eigen::VectorXd op_d3 =
        applySparserSE3ReducedNormalOperatorRowGrouped(g.problem, Xc_d3);

    const auto precond = buildSparserSE3RowGroupedCholeskyPreconditioner(g.problem);
    SparserSE3RowGroupedPreconditionerWorkspace ws;
    ws.resize(precond.full_row_dimension);
    const Eigen::VectorXd p_d3 = precond.apply(op_d3, ws);

    for (int D : {4, 5}) {
        const Eigen::VectorXd Xc_d = liftSO3ToStiefelZeroPadded(Xc_d3, D);
        const double cost_d =
            evaluateSparserSE3ReducedSquaredCostRankD(g.problem, Xc_d, D);
        require(
            std::abs(cost_d - cost_d3) < 1e-12,
            "Zero-padded cost mismatch at D=" + std::to_string(D));

        const Eigen::VectorXd op_d =
            applySparserSE3ReducedNormalOperatorRowGroupedRankD(g.problem, Xc_d, D);
        const Eigen::VectorXd op_d_padded = liftSO3ToStiefelZeroPadded(op_d3, D);
        require(
            (op_d - op_d_padded).norm() < 1e-12,
            "Zero-padded normal operator mismatch at D=" + std::to_string(D));

        ws.resizeRankD(precond.full_row_dimension, D);
        const Eigen::VectorXd p_d = precond.applyRankD(op_d, ws, D);
        const Eigen::VectorXd p_d_padded = liftSO3ToStiefelZeroPadded(p_d3, D);
        require(
            (p_d - p_d_padded).norm() < 1e-12,
            "Zero-padded preconditioner mismatch at D=" + std::to_string(D));

        const Eigen::VectorXd rounded = roundSparserSE3StiefelToSO3(Xc_d, D);
        require(
            (rounded - Xc_d3).norm() < 1e-12,
            "SVD rounding failed to recover exact SO(3)^N at D=" + std::to_string(D));
    }
    std::cout << "[PASS] Zero-padded D=3 <-> D=4,5 operator, preconditioner & rounding parity\n";
}

void testSyntheticRankDRTRConvergence() {
    const auto g = buildSyntheticLoopGraph(12, 505);
    const int n = g.problem.translation.num_poses;

    for (int D : {4, 5}) {
        const Eigen::VectorXd Y0 = sampleRandomSparserSE3Stiefel(n, D, 606 + D, true);

        SparserSE3RTROptions opts;
        opts.stiefel_rank = D;
        opts.max_iterations = 150;
        opts.gradient_tolerance = 1e-10;
        opts.use_row_grouped_operator = true;
        opts.use_regularized_cholesky_preconditioner = true;
        opts.use_row_grouped_preconditioner = true;
        opts.use_adaptive_ptcg_forcing = true;

        const SparserSE3RTRResult res =
            optimizeSparserSE3RotationsRTR(g.problem, Y0, opts);

        require(
            res.converged,
            "Synthetic Stiefel RTR did not converge at D=" + std::to_string(D) +
                " (" + res.status + ")");
        if (!(res.final_cost < 1e-10)) {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(12)
                << "Synthetic Stiefel RTR failed to reach zero noiseless cost at D=" << D
                << ": cost=" << res.final_cost
                << " grad_norm=" << res.gradient_norm;
            throw std::runtime_error(oss.str());
        }

        const Eigen::VectorXd rounded_so3 =
            roundSparserSE3StiefelToSO3(res.rotations, D);
        const double rounded_cost =
            evaluateSparserSE3ReducedSquaredCost(g.problem, rounded_so3);
        require(
            rounded_cost < 1e-12,
            "Rounded SO(3) cost non-zero at D=" + std::to_string(D));
    }
    std::cout << "[PASS] End-to-end Rank-D RTR global convergence (D=4, 5)\n";
}

void testParkingGarageGlobalOptimalityRank5(const std::string& garage_path) {
    SparserSE3G2oLoadOptions load_opts;
    load_opts.allow_trace_projected_weights = true;
    const SparserSE3G2oDataset dataset =
        loadSparserSE3G2oDataset(garage_path, load_opts);

    std::vector<RelativePoseMeasurement3> measurements;
    measurements.reserve(dataset.edges.size());
    for (const auto& edge : dataset.edges) {
        measurements.push_back(edge.measurement);
    }

    const SparserSE3GraphAssembly assembly =
        assembleSparserSE3Graph(dataset.poses, measurements);
    const SparserSE3TranslationFactorization translation =
        factorizeSparserSE3Translations(assembly, measurements);
    const SparserSE3ReducedProblem problem =
        buildSparserSE3ReducedProblem(assembly, translation);

    const int n = problem.translation.num_poses;
    const int D = 5;
    const Eigen::VectorXd Y0 = sampleRandomSparserSE3Stiefel(n, D, 42, true);

    SparserSE3RTROptions opts;
    opts.stiefel_rank = D;
    opts.max_iterations = 350;
    opts.gradient_tolerance = 2e-9 * std::sqrt(static_cast<double>(n));
    opts.initial_radius = 1.0;
    opts.maximum_radius = 100.0;
    opts.preconditioner_max_condition_number = 1e8;
    opts.use_row_grouped_operator = true;
    opts.use_regularized_cholesky_preconditioner = true;
    opts.use_row_grouped_preconditioner = true;
    opts.use_adaptive_ptcg_forcing = true;
    opts.forcing_max_tolerance = 0.35;

    const SparserSE3RTRResult res =
        optimizeSparserSE3RotationsRTR(problem, Y0, opts);

    const Eigen::VectorXd rounded_so3 =
        roundSparserSE3StiefelToSO3(res.rotations, D);
    const double rounded_cost =
        evaluateSparserSE3ReducedSquaredCost(problem, rounded_so3);

    std::cout << "[INFO] parking-garage D=5 RTR: iters=" << res.iterations
              << " ptcg=" << res.total_ptcg_iterations
              << " lifted_cost=" << res.final_cost
              << " rounded_so3_cost=" << rounded_cost
              << " time_ms=" << res.rtr_loop_ms << "\n";

    require(
        res.converged,
        "parking-garage D=5 RTR did not converge: " + res.status);
    require(
        std::abs(res.final_cost - rounded_cost) < 1e-5,
        "Non-zero rank relaxation gap on parking-garage.");
    require(
        rounded_cost < 1.30,
        "parking-garage D=5 trapped in local minimum! Expected ~1.2625, got " +
            std::to_string(rounded_cost));

    std::cout << "[PASS] parking-garage escaped local minimum (cost="
              << rounded_cost << " < 1.30)\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        testStiefelGeometryAndFiniteDifferences();
        testZeroPaddedParityWithRank3();
        testSyntheticRankDRTRConvergence();

        if (argc >= 2) {
            testParkingGarageGlobalOptimalityRank5(argv[1]);
        }

        std::cout << "All SPARSER SE(3) Rank-D Stiefel lifting tests passed.\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "TEST FAILED: " << err.what() << "\n";
        return 1;
    }
}
