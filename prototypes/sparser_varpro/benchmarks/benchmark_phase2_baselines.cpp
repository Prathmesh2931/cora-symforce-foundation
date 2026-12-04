#include "cora_symforce/sparser_varpro_se3_coefficients.hpp"
#include "cora_symforce/sparser_varpro_se3_g2o_dataset.hpp"
#include "cora_symforce/sparser_varpro_se3_graph.hpp"
#include "cora_symforce/sparser_varpro_se3_manifold.hpp"
#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"
#include "cora_symforce/sparser_varpro_se3_reduced.hpp"
#include "cora_symforce/sparser_varpro_se3_rtr.hpp"
#include "cora_symforce/sparser_varpro_se3_translation.hpp"

#include <CORA/CORA.h>
#include <CORA/CORA_problem.h>
#include <CORA/CORA_types.h>
#include <CORA/Measurements.h>
#include <CORA/Symbol.h>
#include <Optimization/Riemannian/TNT.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using cora_symforce::Pose3State;
using cora_symforce::SparserSE3GraphAssembly;

double elapsedMs(const Clock::time_point& t0, const Clock::time_point& t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double readPeakRssMb() {
    std::ifstream in("/proc/self/status");
    std::string key;
    while (in >> key) {
        if (key == "VmHWM:") {
            double kb = 0.0;
            if (in >> kb) {
                return kb / 1024.0;
            }
            break;
        }
    }
    return 0.0;
}

struct TracePoint {
    int iter = 0;
    double time_ms = 0.0;
    double objective = 0.0;
    double grad_norm = 0.0;
    int linear_work = 0;
};

struct SolverBenchmarkResult {
    std::string solver_name;
    std::string init_mode;
    bool converged = false;
    std::string status;

    double initial_cost = 0.0;
    double final_cost = 0.0;
    double independent_ambient_cost = 0.0;
    double cost_discrepancy = 0.0;
    double final_grad_norm = 0.0;
    double max_orthogonality_error = 0.0;

    int outer_iterations = 0;
    int inner_linear_work = 0;  // pTCG iters for RTR; LDLT factorizations for LM

    double setup_ms = 0.0;
    double solve_ms = 0.0;
    double total_ms = 0.0;
    double peak_rss_mb = 0.0;

    std::vector<Pose3State> final_poses;
    std::vector<TracePoint> trace;
};

double computeMaxOrthogonalityError(const std::vector<Pose3State>& poses) {
    double max_err = 0.0;
    for (const auto& p : poses) {
        const double err =
            (p.R.transpose() * p.R - Eigen::Matrix3d::Identity()).norm();
        max_err = std::max(max_err, err);
    }
    return max_err;
}

std::vector<Pose3State> unpackPoses(
    const Eigen::VectorXd& rotations_vec,
    const Eigen::VectorXd& translations_vec) {
    const std::size_t n = static_cast<std::size_t>(rotations_vec.size() / 9);
    std::vector<Pose3State> poses(n);
    for (std::size_t i = 0; i < n; ++i) {
        poses[i].R = Eigen::Map<const Eigen::Matrix3d>(
            rotations_vec.data() + static_cast<Eigen::Index>(9 * i));
        poses[i].t = translations_vec.segment<3>(
            static_cast<Eigen::Index>(3 * i));
    }
    return poses;
}

// ============================================================================
// Solver 1: SPARSER V1 (Reduced-Variable RTR + Regularized Cholesky)
// ============================================================================
SolverBenchmarkResult runSparserV1(
    const std::vector<Pose3State>& init_poses,
    const std::vector<cora_symforce::RelativePoseMeasurement3>& measurements,
    const std::vector<int>& fixed_poses,
    const std::string& init_mode,
    double grad_tol,
    int max_iters) {
    using namespace cora_symforce;
    SolverBenchmarkResult res;
    res.solver_name = "SPARSER_V1_RegChol";
    res.init_mode = init_mode;

    const auto t_start = Clock::now();
    const SparserSE3GraphAssembly graph =
        assembleSparserSE3Graph(init_poses, measurements);
    const SparserSE3TranslationFactorization trans_fac =
        factorizeSparserSE3Translations(graph, measurements);
    const SparserSE3ReducedProblem reduced =
        buildSparserSE3ReducedProblem(graph, trans_fac);

    const Eigen::VectorXd R0 = packSparserSE3GraphRotations(init_poses);

    SparserSE3RTROptions opts;
    opts.max_iterations = max_iters;
    opts.gradient_tolerance = grad_tol;
    opts.initial_radius = 0.5;
    opts.maximum_radius = 100.0;
    opts.ptcg_options.max_iterations = 150;
    opts.ptcg_options.relative_tolerance = 1e-4;
    opts.use_regularized_cholesky_preconditioner = true;
    opts.preconditioner_max_condition_number = 1e6;
    opts.fixed_rotation_poses = fixed_poses;

    const SparserSE3RTRResult rtr =
        optimizeSparserSE3RotationsRTR(reduced, R0, opts);

    const Eigen::VectorXd t_opt =
        recoverSparserSE3AnchorFixedTranslations(reduced, rtr.rotations);
    res.final_poses = unpackPoses(rtr.rotations, t_opt);
    const auto t_end = Clock::now();

    const double build_ms =
        elapsedMs(t_start, t_end) - rtr.preconditioner_setup_ms - rtr.rtr_loop_ms;
    res.setup_ms = std::max(0.0, build_ms) + rtr.preconditioner_setup_ms;
    res.solve_ms = rtr.rtr_loop_ms;
    res.total_ms = elapsedMs(t_start, t_end);

    res.converged = rtr.converged;
    res.status = rtr.status;
    res.initial_cost = rtr.initial_cost;
    res.final_cost = rtr.final_cost;
    res.independent_ambient_cost =
        evaluateSparserSE3AmbientGraph(graph, res.final_poses).squaredNorm();
    res.cost_discrepancy =
        std::abs(res.final_cost - res.independent_ambient_cost);
    res.final_grad_norm = rtr.gradient_norm;
    res.max_orthogonality_error =
        computeMaxOrthogonalityError(res.final_poses);
    res.outer_iterations = rtr.iterations;
    res.inner_linear_work = rtr.total_ptcg_iterations;
    res.peak_rss_mb = readPeakRssMb();

    // Reconstruct approximate timestamps across RTR trace
    const int steps = static_cast<int>(rtr.cost_history.size());
    for (int k = 0; k < steps; ++k) {
        TracePoint tp;
        tp.iter = k;
        tp.time_ms = res.setup_ms +
            (steps > 1 ? res.solve_ms * (static_cast<double>(k) / (steps - 1)) : 0.0);
        tp.objective = rtr.cost_history[static_cast<std::size_t>(k)];
        tp.grad_norm = (k < static_cast<int>(rtr.gradient_norm_history.size()))
                           ? rtr.gradient_norm_history[static_cast<std::size_t>(k)]
                           : res.final_grad_norm;
        tp.linear_work = 0;
        res.trace.push_back(tp);
    }
    return res;
}

SolverBenchmarkResult runSparserV13(
    const std::vector<Pose3State>& init_poses,
    const std::vector<cora_symforce::RelativePoseMeasurement3>& measurements,
    const std::vector<int>& fixed_poses,
    const std::string& init_mode,
    double grad_tol,
    int max_iters) {
    using namespace cora_symforce;
    SolverBenchmarkResult res;
    res.solver_name = "SPARSER_V13";
    res.init_mode = init_mode;

    const auto t_start = Clock::now();
    const SparserSE3GraphAssembly graph =
        assembleSparserSE3Graph(init_poses, measurements);
    const SparserSE3TranslationFactorization trans_fac =
        factorizeSparserSE3Translations(graph, measurements);
    const SparserSE3ReducedProblem reduced =
        buildSparserSE3ReducedProblem(graph, trans_fac);

    const Eigen::VectorXd R0 = packSparserSE3GraphRotations(init_poses);

    SparserSE3RTROptions opts;
    opts.max_iterations = max_iters;
    opts.gradient_tolerance = grad_tol;
    opts.initial_radius = 0.5;
    opts.maximum_radius = 100.0;
    opts.ptcg_options.max_iterations = 150;
    opts.ptcg_options.relative_tolerance = 1e-4;
    opts.use_regularized_cholesky_preconditioner = true;
    opts.preconditioner_max_condition_number = 1e8;
    opts.use_row_grouped_operator = true;
    opts.use_row_grouped_preconditioner = true;
    opts.use_adaptive_ptcg_forcing = true;
    opts.forcing_max_tolerance = 0.5;
    opts.fixed_rotation_poses = fixed_poses;

    const SparserSE3RTRResult rtr =
        optimizeSparserSE3RotationsRTR(reduced, R0, opts);

    const Eigen::VectorXd t_opt =
        recoverSparserSE3AnchorFixedTranslations(reduced, rtr.rotations);
    res.final_poses = unpackPoses(rtr.rotations, t_opt);
    const auto t_end = Clock::now();

    const double build_ms =
        elapsedMs(t_start, t_end) - rtr.preconditioner_setup_ms - rtr.rtr_loop_ms;
    res.setup_ms = std::max(0.0, build_ms) + rtr.preconditioner_setup_ms;
    res.solve_ms = rtr.rtr_loop_ms;
    res.total_ms = elapsedMs(t_start, t_end);

    res.converged = rtr.converged;
    res.status = rtr.status;
    res.initial_cost = rtr.initial_cost;
    res.final_cost = rtr.final_cost;
    res.independent_ambient_cost =
        evaluateSparserSE3AmbientGraph(graph, res.final_poses).squaredNorm();
    res.cost_discrepancy =
        std::abs(res.final_cost - res.independent_ambient_cost);
    res.final_grad_norm = rtr.gradient_norm;
    res.max_orthogonality_error =
        computeMaxOrthogonalityError(res.final_poses);
    res.outer_iterations = rtr.iterations;
    res.inner_linear_work = rtr.total_ptcg_iterations;
    res.peak_rss_mb = readPeakRssMb();

    // Reconstruct approximate timestamps across RTR trace
    const int steps = static_cast<int>(rtr.cost_history.size());
    for (int k = 0; k < steps; ++k) {
        TracePoint tp;
        tp.iter = k;
        tp.time_ms = res.setup_ms +
            (steps > 1 ? res.solve_ms * (static_cast<double>(k) / (steps - 1)) : 0.0);
        tp.objective = rtr.cost_history[static_cast<std::size_t>(k)];
        tp.grad_norm = (k < static_cast<int>(rtr.gradient_norm_history.size()))
                           ? rtr.gradient_norm_history[static_cast<std::size_t>(k)]
                           : res.final_grad_norm;
        tp.linear_work = 0;
        res.trace.push_back(tp);
    }
    return res;
}

// ============================================================================
// Solver 2: CORA Explicit (Fixed Rank r = 3, RegularizedCholesky)
// ============================================================================
SolverBenchmarkResult runCoraExplicitRank3(
    const SparserSE3GraphAssembly& assembly,
    const std::vector<Pose3State>& init_poses,
    const std::vector<cora_symforce::RelativePoseMeasurement3>& measurements,
    const std::string& init_mode,
    double grad_tol,
    int max_iters) {
    SolverBenchmarkResult res;
    res.solver_name = "CORA_Explicit_r3";
    res.init_mode = init_mode;

    const int n = static_cast<int>(init_poses.size());
    const auto t_start = Clock::now();

    CORA::Problem problem(
        3, 3, CORA::Formulation::Explicit,
        CORA::Preconditioner::RegularizedCholesky);

    for (int i = 0; i < n; ++i) {
        problem.addPoseVariable(CORA::Symbol('x', static_cast<std::uint64_t>(i)));
    }

    for (const auto& m : measurements) {
        // CORA computes:
        //   getTransPrecision() = 3.0 / tr(cov_tt)
        //   getRotPrecision()   = 1.5 / tr(cov_rr)
        // and evaluates 0.5 * tr(Y^T Q Y).
        // Setting cov_tt = (1 / (2*tau)) I_3 and cov_rr = (1 / (4*kappa)) I_3
        // gives precisions 2*tau and 2*kappa, matching SPARSER's ||r||^2 1:1.
        if (m.tau <= 0.0 || m.kappa <= 0.0) {
            throw std::runtime_error(
                "CORA covariance mapping requires strictly positive tau and kappa.");
        }
        CORA::Matrix cov = CORA::Matrix::Zero(6, 6);
        cov.block<3, 3>(0, 0) =
            (1.0 / (2.0 * m.tau)) * Eigen::Matrix3d::Identity();
        cov.block<3, 3>(3, 3) =
            (1.0 / (4.0 * m.kappa)) * Eigen::Matrix3d::Identity();

        CORA::RelativePoseMeasurement rpm(
            CORA::Symbol('x', static_cast<std::uint64_t>(m.i)),
            CORA::Symbol('x', static_cast<std::uint64_t>(m.j)),
            m.R, m.t, cov);
        problem.addRelativePoseMeasurement(rpm);
    }

    problem.updateProblemData();

    CORA::Matrix Y0 = CORA::Matrix::Zero(problem.getExpectedVariableSize(), 3);
    for (int i = 0; i < n; ++i) {
        const CORA::Symbol sym('x', static_cast<std::uint64_t>(i));
        const int rot_row = 3 * static_cast<int>(problem.getRotationIdx(sym));
        const int trans_row = static_cast<int>(problem.getTranslationIdx(sym));
        Y0.block<3, 3>(rot_row, 0) = init_poses[static_cast<std::size_t>(i)].R.transpose();
        Y0.row(trans_row) = init_poses[static_cast<std::size_t>(i)].t.transpose();
    }
    Y0 = problem.projectToManifold(Y0);
    res.initial_cost = problem.evaluateObjective(Y0);

    const auto t_setup_done = Clock::now();
    res.setup_ms = elapsedMs(t_start, t_setup_done);

    Optimization::Objective<CORA::Matrix, CORA::Scalar, CORA::Matrix> f =
        [&problem](const CORA::Matrix& Y, const CORA::Matrix&) {
            return problem.evaluateObjective(Y);
        };

    Optimization::Riemannian::QuadraticModel<
        CORA::Matrix, CORA::Matrix, CORA::Matrix> QM =
        [&problem](
            const CORA::Matrix& Y,
            CORA::Matrix& grad,
            Optimization::Riemannian::LinearOperator<
                CORA::Matrix, CORA::Matrix, CORA::Matrix>& HessOp,
            CORA::Matrix& NablaF_Y) {
            NablaF_Y = problem.Euclidean_gradient(Y);
            grad = problem.Riemannian_gradient(Y, NablaF_Y);
            HessOp = [&problem](
                         const CORA::Matrix& Y_in,
                         const CORA::Matrix& Ydot,
                         const CORA::Matrix& Nabla) {
                return problem.Riemannian_Hessian_vector_product(
                    Y_in, Nabla, Ydot);
            };
        };

    Optimization::Riemannian::RiemannianMetric<
        CORA::Matrix, CORA::Matrix, CORA::Scalar, CORA::Matrix> metric =
        [](const CORA::Matrix&,
           const CORA::Matrix& V1,
           const CORA::Matrix& V2,
           const CORA::Matrix&) {
            return (V1.transpose() * V2).trace();
        };

    Optimization::Riemannian::Retraction<
        CORA::Matrix, CORA::Matrix, CORA::Matrix> retract =
        [&problem](const CORA::Matrix& Y, const CORA::Matrix& V, const CORA::Matrix&) {
            return problem.retract(Y, V);
        };

    std::optional<Optimization::Riemannian::LinearOperator<
        CORA::Matrix, CORA::Matrix, CORA::Matrix>> precon =
        [&problem](const CORA::Matrix& Y, const CORA::Matrix& Ydot, const CORA::Matrix&) {
            return problem.tangent_space_projection(Y, problem.precondition(Ydot));
        };

    Optimization::Riemannian::TNTParams<CORA::Scalar> params;
    params.Delta0 = 5.0;
    params.alpha2 = 3.0;
    params.max_TPCG_iterations = 150;
    params.max_iterations = static_cast<size_t>(max_iters);
    params.preconditioned_gradient_tolerance = grad_tol;
    params.gradient_tolerance = grad_tol;
    params.theta = 0.8;
    params.Delta_tolerance = 1e-6;
    params.verbose = false;
    params.max_computation_time = 120.0;
    params.relative_decrease_tolerance = 1e-10;
    params.stepsize_tolerance = 1e-10;
    params.log_iterates = false;

    int total_stpcg = 0;
    std::optional<CORA::InstrumentationFunction> user_fn =
        [&res, &t_setup_done, &total_stpcg](
            size_t iter,
            double,
            const CORA::Matrix&,
            CORA::Scalar fval,
            const CORA::Matrix& g,
            const Optimization::Riemannian::LinearOperator<
                CORA::Matrix, CORA::Matrix, CORA::Matrix>&,
            CORA::Scalar,
            size_t num_STPCG_iters,
            const CORA::Matrix&,
            CORA::Scalar,
            CORA::Scalar,
            bool,
            CORA::Matrix&) -> bool {
        total_stpcg += static_cast<int>(num_STPCG_iters);
        TracePoint tp;
        tp.iter = static_cast<int>(iter);
        tp.time_ms = res.setup_ms + elapsedMs(t_setup_done, Clock::now());
        tp.objective = fval;
        tp.grad_norm = g.norm();
        tp.linear_work = total_stpcg;
        res.trace.push_back(tp);
        return false;
    };

    CORA::Matrix NablaF_Y;
    const CORA::CoraTntResult tnt_res =
        Optimization::Riemannian::TNT<
            CORA::Matrix, CORA::Matrix, CORA::Scalar, CORA::Matrix>(
            f, QM, metric, retract, Y0, NablaF_Y, precon, params, user_fn);

    const auto t_solve_done = Clock::now();
    res.solve_ms = elapsedMs(t_setup_done, t_solve_done);
    res.total_ms = elapsedMs(t_start, t_solve_done);

    const CORA::Matrix Y_aligned = problem.alignEstimateToOrigin(tnt_res.x);
    res.final_poses.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const CORA::Symbol sym('x', static_cast<std::uint64_t>(i));
        const int rot_row = 3 * static_cast<int>(problem.getRotationIdx(sym));
        const int trans_row = static_cast<int>(problem.getTranslationIdx(sym));
        res.final_poses[static_cast<std::size_t>(i)].R =
            Y_aligned.block<3, 3>(rot_row, 0).transpose();
        res.final_poses[static_cast<std::size_t>(i)].t =
            Y_aligned.row(trans_row).transpose();
    }

    res.final_cost = tnt_res.f;
    res.independent_ambient_cost =
        cora_symforce::evaluateSparserSE3AmbientGraph(
            assembly, res.final_poses).squaredNorm();
    res.cost_discrepancy =
        std::abs(res.final_cost - res.independent_ambient_cost);
    res.final_grad_norm = tnt_res.gradfx_norm;
    res.converged = (res.final_grad_norm <= grad_tol);
    res.status = res.converged ? "Gradient tolerance reached"
                               : "Stopped (TNT status " +
                                     std::to_string(static_cast<int>(tnt_res.status)) + ")";
    res.max_orthogonality_error =
        computeMaxOrthogonalityError(res.final_poses);
    res.outer_iterations = static_cast<int>(res.trace.size());
    res.inner_linear_work = total_stpcg;
    res.peak_rss_mb = readPeakRssMb();
    return res;
}

// ============================================================================
// Solver 3: Standalone Sparse Full-Pose Levenberg-Marquardt (6-DOF SE(3))
// ============================================================================
Eigen::Matrix3d skew3(const Eigen::Vector3d& v) {
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
        -v.y(), v.x(), 0.0;
    return S;
}

Eigen::Matrix3d expSO3(const Eigen::Vector3d& phi) {
    const double theta = phi.norm();
    if (theta < 1e-12) {
        return Eigen::Matrix3d::Identity() + skew3(phi);
    }
    const Eigen::Vector3d axis = phi / theta;
    return Eigen::AngleAxisd(theta, axis).toRotationMatrix();
}

void evaluateFullPoseLMSystem(
    const std::vector<Pose3State>& poses,
    const std::vector<cora_symforce::RelativePoseMeasurement3>& measurements,
    const std::vector<int>& pose_to_dof_block,
    int num_free_poses,
    double& cost,
    Eigen::VectorXd& grad,
    Eigen::SparseMatrix<double>& H_sparse) {
    const int dim = 6 * num_free_poses;
    cost = 0.0;
    grad = Eigen::VectorXd::Zero(dim);

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(measurements.size() * 144);

    for (const auto& m : measurements) {
        const Pose3State& pi = poses[m.i];
        const Pose3State& pj = poses[m.j];
        const int bi = pose_to_dof_block[m.i];
        const int bj = pose_to_dof_block[m.j];

        // 1. Chordal rotation residual: sqrt(kappa) * vec(Rj - Ri * Rij) in R^9
        if (m.kappa > 0.0) {
            const double sk = std::sqrt(m.kappa);
            const Eigen::Matrix3d E_R = pj.R - pi.R * m.R;
            const Eigen::Map<const Eigen::Matrix<double, 9, 1>> r_R(E_R.data());
            cost += m.kappa * r_R.squaredNorm();

            Eigen::Matrix<double, 9, 3> Ji_phi;
            Eigen::Matrix<double, 9, 3> Jj_phi;
            for (int c = 0; c < 3; ++c) {
                Ji_phi.block<3, 3>(3 * c, 0) =
                    sk * (pi.R * skew3(m.R.col(c)));
                Eigen::Vector3d ec = Eigen::Vector3d::Zero();
                ec(c) = 1.0;
                Jj_phi.block<3, 3>(3 * c, 0) =
                    -sk * (pj.R * skew3(ec));
            }
            const Eigen::Matrix<double, 9, 1> wr_R = sk * r_R;

            if (bi >= 0) {
                grad.segment<3>(6 * bi) += Ji_phi.transpose() * wr_R;
                const Eigen::Matrix3d Hii = Ji_phi.transpose() * Ji_phi;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        triplets.emplace_back(6 * bi + r, 6 * bi + c, Hii(r, c));
            }
            if (bj >= 0) {
                grad.segment<3>(6 * bj) += Jj_phi.transpose() * wr_R;
                const Eigen::Matrix3d Hjj = Jj_phi.transpose() * Jj_phi;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        triplets.emplace_back(6 * bj + r, 6 * bj + c, Hjj(r, c));
            }
            if (bi >= 0 && bj >= 0) {
                const Eigen::Matrix3d Hij = Ji_phi.transpose() * Jj_phi;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        triplets.emplace_back(6 * bi + r, 6 * bj + c, Hij(r, c));
                        triplets.emplace_back(6 * bj + c, 6 * bi + r, Hij(r, c));
                    }
                }
            }
        }

        // 2. Translational residual: sqrt(tau) * (tj - ti - Ri * tij) in R^3
        if (m.tau > 0.0) {
            const double st = std::sqrt(m.tau);
            const Eigen::Vector3d e_t = pj.t - pi.t - pi.R * m.t;
            cost += m.tau * e_t.squaredNorm();

            const Eigen::Vector3d wr_t = st * e_t;
            const Eigen::Matrix3d Ji_phi = st * (pi.R * skew3(m.t));
            const Eigen::Matrix3d Ji_t = -st * Eigen::Matrix3d::Identity();
            const Eigen::Matrix3d Jj_t = st * Eigen::Matrix3d::Identity();

            if (bi >= 0) {
                grad.segment<3>(6 * bi) += Ji_phi.transpose() * wr_t;
                grad.segment<3>(6 * bi + 3) += Ji_t.transpose() * wr_t;

                const Eigen::Matrix3d H_pp = Ji_phi.transpose() * Ji_phi;
                const Eigen::Matrix3d H_pt = Ji_phi.transpose() * Ji_t;
                const Eigen::Matrix3d H_tt = m.tau * Eigen::Matrix3d::Identity();
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        triplets.emplace_back(6 * bi + r, 6 * bi + c, H_pp(r, c));
                        triplets.emplace_back(6 * bi + r, 6 * bi + 3 + c, H_pt(r, c));
                        triplets.emplace_back(6 * bi + 3 + c, 6 * bi + r, H_pt(r, c));
                        triplets.emplace_back(6 * bi + 3 + r, 6 * bi + 3 + c, H_tt(r, c));
                    }
                }
            }
            if (bj >= 0) {
                grad.segment<3>(6 * bj + 3) += Jj_t.transpose() * wr_t;
                const Eigen::Matrix3d H_tt = m.tau * Eigen::Matrix3d::Identity();
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        triplets.emplace_back(6 * bj + 3 + r, 6 * bj + 3 + c, H_tt(r, c));
            }
            if (bi >= 0 && bj >= 0) {
                const Eigen::Matrix3d H_pitj = Ji_phi.transpose() * Jj_t;
                const Eigen::Matrix3d H_titj = -m.tau * Eigen::Matrix3d::Identity();
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        triplets.emplace_back(6 * bi + r, 6 * bj + 3 + c, H_pitj(r, c));
                        triplets.emplace_back(6 * bj + 3 + c, 6 * bi + r, H_pitj(r, c));
                        triplets.emplace_back(6 * bi + 3 + r, 6 * bj + 3 + c, H_titj(r, c));
                        triplets.emplace_back(6 * bj + 3 + c, 6 * bi + 3 + r, H_titj(r, c));
                    }
                }
            }
        }
    }

    H_sparse.resize(dim, dim);
    H_sparse.setFromTriplets(triplets.begin(), triplets.end());
    H_sparse.makeCompressed();
}

void verifyFullPoseLMJacobian(
    const SparserSE3GraphAssembly& assembly,
    const std::vector<Pose3State>& poses,
    const std::vector<cora_symforce::RelativePoseMeasurement3>& measurements,
    const std::vector<int>& pose_to_dof_block,
    int num_free_poses) {
    double cost0 = 0.0;
    Eigen::VectorXd grad0;
    Eigen::SparseMatrix<double> H0;
    evaluateFullPoseLMSystem(
        poses, measurements, pose_to_dof_block, num_free_poses, cost0, grad0, H0);

    const int dim = 6 * num_free_poses;
    Eigen::VectorXd dir(dim);
    for (int i = 0; i < dim; ++i) {
        dir(i) = std::sin(0.29 * (i + 1)) + 0.25 * std::cos(0.13 * (i + 2));
    }
    dir.normalize();

    const double eps = 1e-7;
    auto perturb = [&](double alpha) {
        std::vector<Pose3State> out = poses;
        for (std::size_t i = 0; i < poses.size(); ++i) {
            const int b = pose_to_dof_block[i];
            if (b >= 0) {
                const Eigen::Vector3d dphi = alpha * dir.segment<3>(6 * b);
                const Eigen::Vector3d dt = alpha * dir.segment<3>(6 * b + 3);
                out[i].R = poses[i].R * expSO3(dphi);
                out[i].t = poses[i].t + dt;
            }
        }
        return out;
    };

    const double fp =
        cora_symforce::evaluateSparserSE3AmbientGraph(assembly, perturb(eps)).squaredNorm();
    const double fm =
        cora_symforce::evaluateSparserSE3AmbientGraph(assembly, perturb(-eps)).squaredNorm();
    const double fd_dir = (fp - fm) / (2.0 * eps);
    const double an_dir = 2.0 * grad0.dot(dir);
    const double rel_err =
        std::abs(an_dir - fd_dir) / std::max(1.0, std::abs(fd_dir));
    if (rel_err > 1e-6) {
        std::ostringstream oss;
        oss << std::scientific << rel_err;
        throw std::runtime_error(
            "Full-Pose LM Jacobian failed finite-difference check: rel_err=" +
            oss.str());
    }
}

SolverBenchmarkResult runFullPoseLM(
    const SparserSE3GraphAssembly& assembly,
    const std::vector<Pose3State>& init_poses,
    const std::vector<cora_symforce::RelativePoseMeasurement3>& measurements,
    const std::vector<int>& fixed_poses,
    const std::string& init_mode,
    double grad_tol,
    int max_iters) {
    SolverBenchmarkResult res;
    res.solver_name = "FullPose_LM_SparseLDLT";
    res.init_mode = init_mode;

    const auto t_start = Clock::now();
    const int n = static_cast<int>(init_poses.size());
    std::vector<bool> is_fixed(static_cast<std::size_t>(n), false);
    for (int idx : fixed_poses) {
        if (idx >= 0 && idx < n) {
            is_fixed[static_cast<std::size_t>(idx)] = true;
        }
    }

    std::vector<int> pose_to_dof_block(static_cast<std::size_t>(n), -1);
    int num_free = 0;
    for (int i = 0; i < n; ++i) {
        if (!is_fixed[static_cast<std::size_t>(i)]) {
            pose_to_dof_block[static_cast<std::size_t>(i)] = num_free++;
        }
    }

    std::vector<Pose3State> poses = init_poses;
    double cost = 0.0;
    Eigen::VectorXd grad;
    Eigen::SparseMatrix<double> H;
    evaluateFullPoseLMSystem(
        poses, measurements, pose_to_dof_block, num_free, cost, grad, H);

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
    ldlt.analyzePattern(H);

    const auto t_setup_done = Clock::now();
    res.setup_ms = elapsedMs(t_start, t_setup_done);
    res.initial_cost = cost;

    double lambda = 1e-3;
    double nu = 2.0;
    int ldlt_factorizations = 0;

    TracePoint tp0;
    tp0.iter = 0;
    tp0.time_ms = res.setup_ms;
    tp0.objective = cost;
    tp0.grad_norm = 2.0 * grad.norm();
    tp0.linear_work = 0;
    res.trace.push_back(tp0);

    int iter = 0;
    for (; iter < max_iters; ++iter) {
        const double gnorm = 2.0 * grad.norm();
        if (gnorm <= grad_tol) {
            res.converged = true;
            res.status = "Gradient tolerance reached";
            break;
        }

        bool step_accepted = false;
        for (int trial = 0; trial < 20; ++trial) {
            Eigen::SparseMatrix<double> H_damped = H;
            for (int k = 0; k < H_damped.rows(); ++k) {
                H_damped.coeffRef(k, k) += lambda;
            }
            ldlt.factorize(H_damped);
            ++ldlt_factorizations;

            if (ldlt.info() != Eigen::Success) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            const Eigen::VectorXd delta = ldlt.solve(-grad);
            if (ldlt.info() != Eigen::Success || !delta.allFinite()) {
                lambda *= nu;
                nu *= 2.0;
                continue;
            }

            std::vector<Pose3State> trial_poses = poses;
            for (int i = 0; i < n; ++i) {
                const int b = pose_to_dof_block[static_cast<std::size_t>(i)];
                if (b >= 0) {
                    const Eigen::Vector3d dphi = delta.segment<3>(6 * b);
                    const Eigen::Vector3d dt = delta.segment<3>(6 * b + 3);
                    trial_poses[static_cast<std::size_t>(i)].R =
                        poses[static_cast<std::size_t>(i)].R * expSO3(dphi);
                    trial_poses[static_cast<std::size_t>(i)].t =
                        poses[static_cast<std::size_t>(i)].t + dt;
                }
            }

            const double trial_cost =
                cora_symforce::evaluateSparserSE3AmbientGraph(
                    assembly, trial_poses).squaredNorm();
            const double pred_red =
                delta.dot(lambda * delta - grad);
            const double act_red = cost - trial_cost;

            if (act_red > 0.0 && pred_red > 0.0) {
                const double rho = act_red / pred_red;
                poses = std::move(trial_poses);
                evaluateFullPoseLMSystem(
                    poses, measurements, pose_to_dof_block, num_free,
                    cost, grad, H);
                lambda *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
                nu = 2.0;
                step_accepted = true;
                break;
            } else {
                lambda *= nu;
                nu *= 2.0;
            }
        }

        TracePoint tp;
        tp.iter = iter + 1;
        tp.time_ms = res.setup_ms + elapsedMs(t_setup_done, Clock::now());
        tp.objective = cost;
        tp.grad_norm = 2.0 * grad.norm();
        tp.linear_work = ldlt_factorizations;
        res.trace.push_back(tp);

        if (!step_accepted) {
            res.status = "LM damping exhausted (stalled)";
            break;
        }
    }

    if (!res.converged && res.status.empty()) {
        res.status = "Max LM iterations reached";
    }

    const auto t_solve_done = Clock::now();
    res.solve_ms = elapsedMs(t_setup_done, t_solve_done);
    res.total_ms = elapsedMs(t_start, t_solve_done);

    res.final_poses = std::move(poses);
    res.final_cost = cost;
    res.independent_ambient_cost =
        cora_symforce::evaluateSparserSE3AmbientGraph(
            assembly, res.final_poses).squaredNorm();
    res.cost_discrepancy =
        std::abs(res.final_cost - res.independent_ambient_cost);
    res.final_grad_norm = 2.0 * grad.norm();
    res.max_orthogonality_error =
        computeMaxOrthogonalityError(res.final_poses);
    res.outer_iterations = iter;
    res.inner_linear_work = ldlt_factorizations;
    res.peak_rss_mb = readPeakRssMb();
    return res;
}

void writeOutputs(
    const std::string& prefix,
    const std::vector<SolverBenchmarkResult>& results) {
    std::ofstream sum_out(prefix + "_summary.csv");
    sum_out << std::setprecision(16)
            << "solver,init_mode,converged,status,initial_cost,final_cost,"
               "independent_ambient_cost,cost_discrepancy,final_grad_norm,"
               "max_orth_err,outer_iters,inner_linear_work,setup_ms,solve_ms,"
               "total_ms,peak_rss_mb\n";

    std::ofstream tr_out(prefix + "_traces.csv");
    tr_out << std::setprecision(16)
           << "solver,init_mode,iter,time_ms,objective,grad_norm,linear_work\n";

    for (const auto& r : results) {
        sum_out << r.solver_name << ','
                << r.init_mode << ','
                << (r.converged ? 1 : 0) << ','
                << '"' << r.status << '"' << ','
                << r.initial_cost << ','
                << r.final_cost << ','
                << r.independent_ambient_cost << ','
                << r.cost_discrepancy << ','
                << r.final_grad_norm << ','
                << r.max_orthogonality_error << ','
                << r.outer_iterations << ','
                << r.inner_linear_work << ','
                << r.setup_ms << ','
                << r.solve_ms << ','
                << r.total_ms << ','
                << r.peak_rss_mb << '\n';

        for (const auto& tp : r.trace) {
            tr_out << r.solver_name << ','
                   << r.init_mode << ','
                   << tp.iter << ','
                   << tp.time_ms << ','
                   << tp.objective << ','
                   << tp.grad_norm << ','
                   << tp.linear_work << '\n';
        }
    }
}

void printComparisonTable(const std::vector<SolverBenchmarkResult>& results) {
    std::cout << "\n====================================================================================================\n";
    std::cout << std::left
              << std::setw(24) << "Solver"
              << std::setw(11) << "Init"
              << std::setw(6)  << "Conv"
              << std::setw(15) << "FinalCost"
              << std::setw(13) << "GradNorm"
              << std::setw(7)  << "OutIt"
              << std::setw(9)  << "LinWork"
              << std::setw(10) << "SetupMs"
              << std::setw(10) << "SolveMs"
              << std::setw(10) << "TotalMs" << '\n';
    std::cout << "----------------------------------------------------------------------------------------------------\n";
    for (const auto& r : results) {
        std::cout << std::left
                  << std::setw(24) << r.solver_name
                  << std::setw(11) << r.init_mode
                  << std::setw(6)  << (r.converged ? "YES" : "NO")
                  << std::scientific << std::setprecision(4)
                  << std::setw(15) << r.final_cost
                  << std::setw(13) << r.final_grad_norm
                  << std::defaultfloat
                  << std::setw(7)  << r.outer_iterations
                  << std::setw(9)  << r.inner_linear_work
                  << std::fixed << std::setprecision(2)
                  << std::setw(10) << r.setup_ms
                  << std::setw(10) << r.solve_ms
                  << std::setw(10) << r.total_ms << '\n';
    }
    std::cout << "====================================================================================================\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::cerr << "Usage: " << argv[0]
                      << " <dataset.g2o> <output_prefix>\n";
            return 1;
        }
        const std::string g2o_path = argv[1];
        const std::string out_prefix = argv[2];

        const auto dataset = cora_symforce::loadSparserSE3G2oDataset(g2o_path);
        std::vector<cora_symforce::RelativePoseMeasurement3> measurements;
        measurements.reserve(dataset.edges.size());
        for (const auto& edge : dataset.edges) {
            auto m = edge.measurement;
            m.kappa = edge.information.block<3, 3>(3, 3).trace() / 6.0;
            measurements.push_back(m);
        }

        // Compute optimal projected translations t*(R^(0)) for Mode B
        const auto graph0 =
            cora_symforce::assembleSparserSE3Graph(dataset.poses, measurements);
        const auto tfac0 =
            cora_symforce::factorizeSparserSE3Translations(graph0, measurements);
        const auto red0 =
            cora_symforce::buildSparserSE3ReducedProblem(graph0, tfac0);
        const Eigen::VectorXd R0 =
            cora_symforce::packSparserSE3GraphRotations(dataset.poses);
        const Eigen::VectorXd t_star_0 =
            cora_symforce::recoverSparserSE3AnchorFixedTranslations(red0, R0);
        const std::vector<Pose3State> projected_init_poses =
            unpackPoses(R0, t_star_0);

        // Verify Full-Pose LM Jacobian on a small gauge-fixed check
        {
            std::vector<int> p2b(dataset.poses.size(), -1);
            int free_cnt = 0;
            for (std::size_t i = 1; i < dataset.poses.size(); ++i) {
                p2b[i] = free_cnt++;
            }
            verifyFullPoseLMJacobian(
                graph0, projected_init_poses, measurements, p2b, free_cnt);
            std::cout << "[VERIFIED] Full-Pose LM analytical Jacobian matches finite differences.\n";
        }

        const double grad_tol = 1e-7;
        const int max_iters = 100;
        const std::vector<int> fixed_poses = {0};

        std::vector<SolverBenchmarkResult> all_results;

        std::cout << "[STAGE] Running Mode A (odometry)..." << std::endl;
        // Mode A: Raw Odometry Initialization (R^(0), t^(0))
        all_results.push_back(runSparserV1(
            dataset.poses, measurements, fixed_poses, "odometry", grad_tol, max_iters));
        all_results.push_back(runSparserV13(
            dataset.poses, measurements, fixed_poses, "odometry", grad_tol, max_iters));
        all_results.push_back(runCoraExplicitRank3(
            graph0, dataset.poses, measurements, "odometry", grad_tol, max_iters));
        all_results.push_back(runFullPoseLM(
            graph0, dataset.poses, measurements, fixed_poses, "odometry", grad_tol, max_iters));

        std::cout << "[STAGE] Running Mode B (projected)..." << std::endl;
        // Mode B: Projected-Translation Initialization (R^(0), t*(R^(0)))
        all_results.push_back(runSparserV1(
            projected_init_poses, measurements, fixed_poses, "projected", grad_tol, max_iters));
        all_results.push_back(runSparserV13(
            projected_init_poses, measurements, fixed_poses, "projected", grad_tol, max_iters));
        all_results.push_back(runCoraExplicitRank3(
            graph0, projected_init_poses, measurements, "projected", grad_tol, max_iters));
        all_results.push_back(runFullPoseLM(
            graph0, projected_init_poses, measurements, fixed_poses, "projected", grad_tol, max_iters));

        for (const auto& r : all_results) {
            const double rel_disc =
                r.cost_discrepancy /
                std::max(1.0, std::abs(r.independent_ambient_cost));
            if (rel_disc > 1e-7) {
                std::ostringstream oss;
                oss << std::scientific << std::setprecision(6)
                    << "final=" << r.final_cost
                    << ", ambient=" << r.independent_ambient_cost
                    << ", abs_diff=" << r.cost_discrepancy
                    << ", rel_diff=" << rel_disc;
                throw std::runtime_error(
                    "Objective mismatch detected in " + r.solver_name +
                    " (" + r.init_mode + "): " + oss.str());
            }
        }
        std::cout << "[VERIFIED] All 3 solvers match independent ambient objective to < 1e-7.\n";

        printComparisonTable(all_results);
        writeOutputs(out_prefix, all_results);
        std::cout << "Saved summary & traces to: " << out_prefix << "_{summary,traces}.csv\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "PHASE 2 BENCHMARK ERROR: " << ex.what() << '\n';
        return 1;
    }
}
