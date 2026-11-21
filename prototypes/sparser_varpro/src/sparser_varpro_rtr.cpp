#include "cora_symforce/sparser_varpro_rtr.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cora_symforce {
namespace {

Eigen::VectorXd evaluateReducedResidual(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    const Eigen::VectorXd Xf =
        recoverSparserSE2AnchorFixedTranslations(problem, Xc);

    const Eigen::VectorXd q =
        problem.translation.R * Xf;

    return problem.Ac * Xc + problem.translation.C * q;
}

void validateOptions(const SparserSE2RTROptions& o) {
    if (o.max_iterations <= 0) {
        throw std::invalid_argument("RTR max_iterations must be positive");
    }

    if (!(o.gradient_tolerance >= 0.0) ||
        !std::isfinite(o.gradient_tolerance)) {
        throw std::invalid_argument("RTR gradient tolerance is invalid");
    }

    if (!(o.minimum_radius > 0.0) ||
        !(o.initial_radius >= o.minimum_radius) ||
        !(o.maximum_radius >= o.initial_radius) ||
        !std::isfinite(o.minimum_radius) ||
        !std::isfinite(o.initial_radius) ||
        !std::isfinite(o.maximum_radius)) {
        throw std::invalid_argument("RTR trust-region radii are invalid");
    }

    if (!(o.acceptance_threshold >= 0.0 &&
          o.acceptance_threshold < 1.0) ||
        !(o.shrink_threshold >= 0.0 &&
          o.shrink_threshold < o.expansion_threshold) ||
        !(o.expansion_threshold < 1.0)) {
        throw std::invalid_argument("RTR acceptance thresholds are invalid");
    }

    if (!(o.shrink_factor > 0.0 && o.shrink_factor < 1.0) ||
        !(o.expansion_factor > 1.0) ||
        !std::isfinite(o.shrink_factor) ||
        !std::isfinite(o.expansion_factor)) {
        throw std::invalid_argument("RTR radius update factors are invalid");
    }
}

}  // namespace

SparserSE2RTRResult optimizeSparserSE2RotationsRTR(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& initial_rotations,
    const SparserSE2RTROptions& options) {

    validateOptions(options);

    if (initial_rotations.size() != problem.num_rotation_variables ||
        initial_rotations.size() == 0 ||
        !initial_rotations.allFinite()) {
        throw std::invalid_argument(
            "RTR initial rotation vector has invalid size or values");
    }

    if (options.use_regularized_cholesky_preconditioner &&
        options.preconditioner) {
        throw std::invalid_argument(
            "Choose either the regularized Cholesky preconditioner "
            "or a custom preconditioner, not both");
    }

    SparserSE2RegularizedCholeskyPreconditioner regularized_preconditioner;
    if (options.use_regularized_cholesky_preconditioner) {
        regularized_preconditioner =
            buildSparserSE2RegularizedCholeskyPreconditioner(
                problem, options.preconditioner_max_condition_number);
    }

    SparserSE2RTRResult result;
    result.rotations = initial_rotations;

    if (options.use_regularized_cholesky_preconditioner) {
        result.preconditioner_regularization =
            regularized_preconditioner.regularization;
        result.preconditioner_condition_number_upper_bound =
            regularized_preconditioner.condition_number_upper_bound;
    }

    // These calls also validate the rotation-vector dimensions and
    // exercise the existing objective/manifold interfaces.
    Eigen::VectorXd reduced_residual =
        evaluateReducedResidual(problem, result.rotations);

    double cost = reduced_residual.squaredNorm();

    const double direct_initial_cost =
        evaluateSparserSE2ReducedSquaredCost(problem, result.rotations);

    if (std::abs(cost - direct_initial_cost) >
        1e-8 * std::max(1.0, std::abs(direct_initial_cost))) {
        throw std::runtime_error(
            "RTR reduced residual disagrees with reduced objective");
    }

    Eigen::VectorXd gradient =
        evaluateSparserSE2RiemannianGradient(
            problem, result.rotations);

    double radius = options.initial_radius;

    result.initial_cost = cost;
    result.final_cost = cost;
    result.final_radius = radius;
    result.cost_history.push_back(cost);

    for (int iteration = 0;
         iteration < options.max_iterations;
         ++iteration) {

        const double gradient_norm =
            sparserSE2TangentNorm(gradient);

        result.gradient_norm = gradient_norm;
        result.gradient_norm_history.push_back(gradient_norm);
        result.radius_history.push_back(radius);

        if (gradient_norm <= options.gradient_tolerance) {
            result.converged = true;
            result.status = "Riemannian gradient tolerance reached";
            break;
        }

        if (radius <= options.minimum_radius) {
            result.status = "minimum trust-region radius reached";
            break;
        }

        // The Hessian is evaluated at the current RTR iterate.
        // pTCG operates entirely in this fixed tangent space.
        const Eigen::VectorXd current_rotations = result.rotations;

        SparserSE2LinearOperator hessian_operator =
            [&problem, &current_rotations](
                const Eigen::VectorXd& eta) {
                return applySparserSE2RiemannianHessian(
                    problem, current_rotations, eta);
            };

        // The full-space Cholesky preconditioner returns an ambient
        // rotation vector. Project it into T_X SO(2)^n before pTCG
        // uses it. The same projection is applied to custom callbacks.
        SparserSE2LinearOperator tangent_preconditioner;

        if (options.use_regularized_cholesky_preconditioner) {
            tangent_preconditioner =
                [&regularized_preconditioner, &current_rotations](
                    const Eigen::VectorXd& residual) {
                    const Eigen::VectorXd ambient =
                        regularized_preconditioner.apply(residual);

                    return projectSparserSE2AmbientToTangent(
                        current_rotations, ambient);
                };
        } else if (options.preconditioner) {
            tangent_preconditioner =
                [&options, &current_rotations](
                    const Eigen::VectorXd& residual) {
                    const Eigen::VectorXd ambient =
                        options.preconditioner(residual);

                    return projectSparserSE2AmbientToTangent(
                        current_rotations, ambient);
                };
        }

        const SparserSE2PTCGResult subproblem =
            solveSparserSE2PTCG(
                gradient,
                hessian_operator,
                tangent_preconditioner,
                radius,
                options.ptcg_options);

        result.total_ptcg_iterations += subproblem.iterations;

        const double step_norm = subproblem.step.norm();

        // A sufficiently small pTCG step cannot make useful progress.
        if (step_norm <= std::numeric_limits<double>::epsilon() *
                             std::max(1.0, current_rotations.norm())) {
            result.status = "pTCG returned a numerically zero step";
            break;
        }

        const Eigen::VectorXd candidate_rotations =
            retractSparserSE2Rotations(
                current_rotations, subproblem.step);

        // The reduced residual is linear in Xc because translation
        // elimination is linear. Compute its change directly instead
        // of subtracting two nearly equal squared objective values.
        const Eigen::VectorXd delta_rotations =
            candidate_rotations - current_rotations;

        const Eigen::VectorXd delta_residual =
            evaluateReducedResidual(problem, delta_rotations);

        const Eigen::VectorXd candidate_residual =
            reduced_residual + delta_residual;

        const double candidate_cost =
            candidate_residual.squaredNorm();

        const double actual_reduction =
            -2.0 * reduced_residual.dot(delta_residual)
            - delta_residual.squaredNorm();

        const double predicted_reduction =
            subproblem.predicted_reduction;

        double ratio = -std::numeric_limits<double>::infinity();

        // Do not impose an absolute epsilon * objective cutoff here.
        // The residual-difference expression above is the more stable
        // reduction estimate for small trust-region steps.
        if (predicted_reduction > 0.0 &&
            std::isfinite(predicted_reduction) &&
            std::isfinite(actual_reduction)) {
            ratio = actual_reduction / predicted_reduction;
        }

        result.actual_reduction_history.push_back(actual_reduction);
        result.predicted_reduction_history.push_back(predicted_reduction);
        result.acceptance_ratio_history.push_back(ratio);
        result.final_acceptance_ratio = ratio;

        const double old_radius = radius;

        // Standard trust-region radius update.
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

        // Accept only a candidate with sufficient actual agreement.
        if (ratio > options.acceptance_threshold &&
            actual_reduction > 0.0 &&
            std::isfinite(candidate_cost)) {

            result.rotations = candidate_rotations;
            reduced_residual = candidate_residual;
            cost = candidate_cost;
            ++result.accepted_steps;

            gradient = evaluateSparserSE2RiemannianGradient(
                problem, result.rotations);
        } else {
            ++result.rejected_steps;
            // Keep the previous rotations, objective, and gradient.
        }

        result.iterations = iteration + 1;
        result.final_cost = cost;
        result.final_radius = radius;
        result.cost_history.push_back(cost);

        if (radius <= options.minimum_radius) {
            result.status = "minimum trust-region radius reached";
            break;
        }
    }

    // Always report diagnostics at the final accepted iterate.
    gradient = evaluateSparserSE2RiemannianGradient(
        problem, result.rotations);

    result.final_cost = evaluateSparserSE2ReducedSquaredCost(
        problem, result.rotations);

    result.gradient_norm = sparserSE2TangentNorm(gradient);
    result.final_radius = radius;

    if (result.gradient_norm <= options.gradient_tolerance) {
        result.converged = true;
        result.status = "Riemannian gradient tolerance reached";
    } else if (result.status.empty()) {
        result.status = "maximum RTR iterations reached";
    }

    return result;
}

}  // namespace cora_symforce
