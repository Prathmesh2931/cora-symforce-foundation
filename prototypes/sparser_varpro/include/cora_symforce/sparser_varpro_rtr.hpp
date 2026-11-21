#pragma once

#include "cora_symforce/sparser_varpro_ptcg.hpp"
#include "cora_symforce/sparser_varpro_se2_manifold.hpp"
#include "cora_symforce/sparser_varpro_preconditioner.hpp"

#include <Eigen/Core>

#include <functional>
#include <string>
#include <vector>

namespace cora_symforce {

struct SparserSE2RTROptions {
    int max_iterations = 100;

    double gradient_tolerance = 1e-8;

    double initial_radius = 0.5;
    double maximum_radius = 100.0;
    double minimum_radius = 1e-12;

    double acceptance_threshold = 0.1;
    double shrink_threshold = 0.25;
    double expansion_threshold = 0.75;

    double shrink_factor = 0.25;
    double expansion_factor = 2.0;

    SparserSE2PTCGOptions ptcg_options;

    bool use_regularized_cholesky_preconditioner = false;
    double preconditioner_max_condition_number = 1e6;

    // Empty means identity preconditioning.
    // A non-empty callback must be positive definite on the tangent space.
    SparserSE2LinearOperator preconditioner;
};

struct SparserSE2RTRResult {
    Eigen::VectorXd rotations;

    double initial_cost = 0.0;
    double final_cost = 0.0;
    double gradient_norm = 0.0;
    double final_radius = 0.0;
    double preconditioner_regularization = 0.0;
    double preconditioner_condition_number_upper_bound = 0.0;

    int iterations = 0;
    int total_ptcg_iterations = 0;
    int accepted_steps = 0;
    int rejected_steps = 0;

    bool converged = false;
    std::string status;

    std::vector<double> cost_history;
    std::vector<double> gradient_norm_history;
    std::vector<double> radius_history;
    std::vector<double> actual_reduction_history;
    std::vector<double> predicted_reduction_history;
    std::vector<double> acceptance_ratio_history;

    double final_acceptance_ratio = 0.0;
};

/**
 * Riemannian trust-region optimization over SO(2)^n.
 *
 * The reduced objective and its Riemannian derivatives are supplied
 * by the existing reduced and manifold modules.
 *
 * Each trust-region subproblem is solved by pTCG in the tangent
 * space at the current rotation estimate.
 *
 * Candidate steps are mapped back to SO(2)^n using the exact
 * exponential-map retraction.
 */
SparserSE2RTRResult optimizeSparserSE2RotationsRTR(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& initial_rotations,
    const SparserSE2RTROptions& options = {});

}  // namespace cora_symforce
