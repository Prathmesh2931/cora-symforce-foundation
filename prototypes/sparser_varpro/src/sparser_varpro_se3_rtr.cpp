#include "cora_symforce/sparser_varpro_se3_rtr.hpp"
#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cora_symforce {
namespace {

Eigen::VectorXd evaluateReducedResidual(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    const Eigen::VectorXd rhs =
        problem.B.transpose() * Xc;

    const Eigen::VectorXd q =
        -solveSparserSE3TranslationMetric(
            problem.translation, rhs);

    return problem.Ac * Xc +
           problem.translation.C * q;
}

void applyRotationGauge(
    Eigen::VectorXd& vector,
    const std::vector<int>& anchors) {

    for (const int pose : anchors) {
        vector.segment<9>(9 * pose).setZero();
    }
}

void validateAnchors(
    const SparserSE3ReducedProblem& problem,
    const std::vector<int>& anchors) {

    const int num_poses =
        problem.translation.num_poses;

    if (anchors.empty()) {
        throw std::invalid_argument(
            "SE3 RTR: at least one rotational gauge anchor is required.");
    }

    std::vector<bool> seen(
        static_cast<std::size_t>(num_poses), false);

    for (const int pose : anchors) {
        if (pose < 0 || pose >= num_poses) {
            throw std::out_of_range(
                "SE3 RTR: rotational gauge anchor is out of range.");
        }

        if (seen[static_cast<std::size_t>(pose)]) {
            throw std::invalid_argument(
                "SE3 RTR: duplicate rotational gauge anchor.");
        }

        seen[static_cast<std::size_t>(pose)] = true;
    }
}

void validateOptions(const SparserSE3RTROptions& o) {
    if (o.max_iterations <= 0) {
        throw std::invalid_argument(
            "SE3 RTR: max_iterations must be positive.");
    }

    if (!(o.gradient_tolerance >= 0.0) ||
        !std::isfinite(o.gradient_tolerance)) {
        throw std::invalid_argument(
            "SE3 RTR: invalid gradient tolerance.");
    }

    if (!(o.minimum_radius > 0.0) ||
        !(o.initial_radius >= o.minimum_radius) ||
        !(o.maximum_radius >= o.initial_radius) ||
        !std::isfinite(o.minimum_radius) ||
        !std::isfinite(o.initial_radius) ||
        !std::isfinite(o.maximum_radius)) {
        throw std::invalid_argument(
            "SE3 RTR: invalid trust-region radii.");
    }

    if (!(o.acceptance_threshold >= 0.0 &&
          o.acceptance_threshold < 1.0) ||
        !(o.shrink_threshold >= 0.0 &&
          o.shrink_threshold < o.expansion_threshold) ||
        !(o.expansion_threshold < 1.0)) {
        throw std::invalid_argument(
            "SE3 RTR: invalid acceptance thresholds.");
    }

    if (!(o.shrink_factor > 0.0 && o.shrink_factor < 1.0) ||
        !(o.expansion_factor > 1.0) ||
        !std::isfinite(o.shrink_factor) ||
        !std::isfinite(o.expansion_factor)) {
        throw std::invalid_argument(
            "SE3 RTR: invalid trust-region update factors.");
    }
}

}  // namespace


SparserSE3RTRResult optimizeSparserSE3RotationsRTR(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& initial_rotations,
    const SparserSE3RTROptions& options) {

    validateOptions(options);
    validateAnchors(problem, options.fixed_rotation_poses);

    if (initial_rotations.size() !=
            problem.num_rotation_variables ||
        initial_rotations.size() == 0 ||
        !initial_rotations.allFinite()) {

        throw std::invalid_argument(
            "SE3 RTR: invalid initial rotation vector.");
    }

    // A custom preconditioner and the built-in Cholesky
    // preconditioner are mutually exclusive.
    if (options.use_regularized_cholesky_preconditioner &&
        options.preconditioner) {
        throw std::invalid_argument(
            "SE3 RTR: choose either the built-in Cholesky "
            "preconditioner or a custom callback.");
    }

    SparserSE3RTRResult result;
    result.rotations = initial_rotations;

    // Factor once and reuse throughout the RTR iterations.
    SparserSE3RegularizedCholeskyPreconditioner regularized_preconditioner;

    if (options.use_regularized_cholesky_preconditioner) {
        const auto precond_start = std::chrono::steady_clock::now();

        regularized_preconditioner =
            buildSparserSE3RegularizedCholeskyPreconditioner(
                problem,
                options.preconditioner_max_condition_number);

        const auto precond_stop = std::chrono::steady_clock::now();

        result.preconditioner_setup_ms =
            std::chrono::duration<double, std::milli>(
                precond_stop - precond_start)
                .count();

        result.preconditioner_regularization =
            regularized_preconditioner.regularization;

        result.preconditioner_condition_number_upper_bound =
            regularized_preconditioner.condition_number_upper_bound;
    }

    // Validate and evaluate the original reduced objective.
    double cost =
        evaluateSparserSE3ReducedSquaredCost(
            problem, result.rotations);

    Eigen::VectorXd residual =
        evaluateReducedResidual(problem, result.rotations);

    if (std::abs(residual.squaredNorm() - cost) >
        1e-9 * std::max(1.0, cost)) {

        throw std::runtime_error(
            "SE3 RTR: reduced residual disagrees with reduced objective.");
    }

    Eigen::VectorXd gradient =
        evaluateSparserSE3RiemannianGradient(
            problem, result.rotations);

    applyRotationGauge(
        gradient, options.fixed_rotation_poses);

    double radius = options.initial_radius;

    result.initial_cost = cost;
    result.final_cost = cost;
    result.final_radius = radius;
    result.cost_history.push_back(cost);

    const auto rtr_loop_start = std::chrono::steady_clock::now();

    for (int iteration = 0;
         iteration < options.max_iterations;
         ++iteration) {

        const double gradient_norm =
            sparserSE3TangentNorm(gradient);

        result.gradient_norm = gradient_norm;
        result.gradient_norm_history.push_back(gradient_norm);
        result.radius_history.push_back(radius);

        if (gradient_norm <= options.gradient_tolerance) {
            result.converged = true;
            result.status =
                "Riemannian gradient tolerance reached";
            break;
        }

        if (radius <= options.minimum_radius) {
            result.status =
                "Minimum trust-region radius reached";
            break;
        }

        const Eigen::VectorXd current_rotations =
            result.rotations;

        // Hessian operator restricted to the gauge-fixed tangent space.
        SparserSE3LinearOperator hessian_operator =
            [&problem, &current_rotations, &options](
                const Eigen::VectorXd& input) {

                Eigen::VectorXd tangent =
                    projectSparserSE3AmbientToTangent(
                        current_rotations, input);

                applyRotationGauge(
                    tangent, options.fixed_rotation_poses);

                Eigen::VectorXd output =
                    applySparserSE3RiemannianHessian(
                        problem, current_rotations, tangent);

                applyRotationGauge(
                    output, options.fixed_rotation_poses);

                return output;
            };

        // Optional preconditioner. The identity is used when absent.
        SparserSE3LinearOperator tangent_preconditioner;

        if (options.use_regularized_cholesky_preconditioner) {
            tangent_preconditioner =
                [&regularized_preconditioner,
                 &current_rotations,
                 &options](const Eigen::VectorXd& input) {

                    const Eigen::VectorXd ambient =
                        regularized_preconditioner.apply(input);

                    Eigen::VectorXd tangent =
                        projectSparserSE3AmbientToTangent(
                            current_rotations, ambient);

                    applyRotationGauge(
                        tangent, options.fixed_rotation_poses);

                    return tangent;
                };

        } else if (options.preconditioner) {
            tangent_preconditioner =
                [&options, &current_rotations](
                    const Eigen::VectorXd& input) {

                    Eigen::VectorXd ambient =
                        options.preconditioner(input);

                    Eigen::VectorXd tangent =
                        projectSparserSE3AmbientToTangent(
                            current_rotations, ambient);

                    applyRotationGauge(
                        tangent, options.fixed_rotation_poses);

                    return tangent;
                };
        }

        // Existing, already-tested PTCG implementation.
        const SparserSE2PTCGResult subproblem =
            solveSparserSE2PTCG(
                gradient,
                hessian_operator,
                tangent_preconditioner,
                radius,
                options.ptcg_options);

        result.total_ptcg_iterations +=
            subproblem.iterations;

        if (subproblem.negative_curvature) {
            ++result.negative_curvature_steps;
        }

        Eigen::VectorXd step = subproblem.step;

        applyRotationGauge(
            step, options.fixed_rotation_poses);

        const double step_norm = step.norm();

        if (step_norm <=
            std::numeric_limits<double>::epsilon() *
            std::max(1.0, current_rotations.norm())) {

            result.status =
                "pTCG returned a numerically zero step";
            break;
        }

        // Candidate rotations remain on SO(3).
        const Eigen::VectorXd candidate_rotations =
            retractSparserSE3Rotations(
                current_rotations, step);

        // The variable-projection residual is linear in Xc.
        // Evaluate its difference for a stable actual reduction.
        const Eigen::VectorXd delta_rotations =
            candidate_rotations - current_rotations;

        const Eigen::VectorXd delta_residual =
            evaluateReducedResidual(
                problem, delta_rotations);

        const Eigen::VectorXd candidate_residual =
            residual + delta_residual;

        const double candidate_cost =
            candidate_residual.squaredNorm();

        const double actual_reduction =
            -2.0 * residual.dot(delta_residual)
            - delta_residual.squaredNorm();

        const double predicted_reduction =
            subproblem.predicted_reduction;

        double ratio =
            -std::numeric_limits<double>::infinity();

        if (predicted_reduction > 0.0 &&
            std::isfinite(predicted_reduction) &&
            std::isfinite(actual_reduction)) {

            ratio = actual_reduction / predicted_reduction;
        }

        result.actual_reduction_history.push_back(
            actual_reduction);

        result.predicted_reduction_history.push_back(
            predicted_reduction);

        result.acceptance_ratio_history.push_back(ratio);
        result.final_acceptance_ratio = ratio;

        const double old_radius = radius;

        if (ratio < options.shrink_threshold) {
            radius = std::max(
                options.minimum_radius,
                options.shrink_factor * radius);

        } else if (ratio > options.expansion_threshold &&
                   step_norm >= 0.8 * old_radius) {

            radius = std::min(
                options.maximum_radius,
                options.expansion_factor * radius);
        }

        if (ratio > options.acceptance_threshold &&
            actual_reduction > 0.0 &&
            std::isfinite(candidate_cost)) {

            result.rotations = candidate_rotations;
            residual = candidate_residual;
            cost = candidate_cost;

            ++result.accepted_steps;

            gradient =
                evaluateSparserSE3RiemannianGradient(
                    problem, result.rotations);

            applyRotationGauge(
                gradient, options.fixed_rotation_poses);

        } else {
            ++result.rejected_steps;
        }

        result.iterations = iteration + 1;
        result.final_cost = cost;
        result.final_radius = radius;
        result.cost_history.push_back(cost);

        if (radius <= options.minimum_radius) {
            result.status =
                "Minimum trust-region radius reached";
            break;
        }
    }

    const auto rtr_loop_stop = std::chrono::steady_clock::now();

    result.rtr_loop_ms =
        std::chrono::duration<double, std::milli>(
            rtr_loop_stop - rtr_loop_start)
            .count();

    // Recompute diagnostics at the final accepted iterate.
    gradient =
        evaluateSparserSE3RiemannianGradient(
            problem, result.rotations);

    applyRotationGauge(
        gradient, options.fixed_rotation_poses);

    result.final_cost =
        evaluateSparserSE3ReducedSquaredCost(
            problem, result.rotations);

    result.gradient_norm =
        sparserSE3TangentNorm(gradient);

    result.final_radius = radius;

    if (result.gradient_norm <= options.gradient_tolerance) {
        result.converged = true;
        result.status =
            "Riemannian gradient tolerance reached";

    } else if (result.status.empty()) {
        result.status =
            "Maximum RTR iterations reached";
    }

    return result;
}

}  // namespace cora_symforce
