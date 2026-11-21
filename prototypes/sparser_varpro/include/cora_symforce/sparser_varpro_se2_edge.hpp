#pragma once

#include <Eigen/Core>

#include <vector>

#include "cora_symforce/measurement.hpp"
#include "cora_symforce/pose2.hpp"

namespace cora_symforce {

using SparserSE2EdgeAc = Eigen::Matrix<double, 6, 8>;
using SparserSE2EdgeAf = Eigen::Matrix<double, 6, 4>;
using SparserSE2EdgeResidual = Eigen::Matrix<double, 6, 1>;

/**
 * Local ambient coefficient representation for one SE(2) edge.
 *
 * Local constrained-variable ordering:
 *
 *   Xc = [vec(R_i), vec(R_j)]
 *
 * Each rotation is vectorized column-major:
 *
 *   vec(R) = [R(0,0), R(1,0), R(0,1), R(1,1)]^T
 *
 * Local free-variable ordering:
 *
 *   Xf = [t_i.x, t_i.y, t_j.x, t_j.y]^T
 *
 * Residual row ordering:
 *
 *   [rotation residual (4 entries), translation residual (2 entries)]
 *
 * The representation is:
 *
 *   r_ij = Ac * Xc + Af * Xf
 *
 * Ac has dimensions 6 x 8.
 * Af has dimensions 6 x 4.
 *
 * Square-root measurement weights are already incorporated
 * into Ac and Af.
 */
struct SparserSE2EdgeBlocks {
    SparserSE2EdgeAc Ac = SparserSE2EdgeAc::Zero();
    SparserSE2EdgeAf Af = SparserSE2EdgeAf::Zero();
};

/**
 * Result of comparing the ambient residual against the
 * SymForce-generated residual.
 */
struct SparserSE2EdgeCheck {
    SparserSE2EdgeResidual ambient_residual =
        SparserSE2EdgeResidual::Zero();

    SparserSE2EdgeResidual symforce_residual =
        SparserSE2EdgeResidual::Zero();

    double absolute_error = 0.0;
    double relative_error = 0.0;

    bool passed = false;
};

/**
 * Build the local coefficient blocks for one measurement.
 *
 * Uses:
 *
 *   measurement.R     measured relative rotation
 *   measurement.t     measured relative translation
 *   measurement.kappa rotation precision
 *   measurement.tau   translation precision
 *
 * Throws std::invalid_argument for non-finite measurements,
 * non-finite weights or negative weights.
 */
SparserSE2EdgeBlocks buildSparserSE2EdgeBlocks(
    const RelativePoseMeasurement& measurement);

/**
 * Evaluate one edge using the ambient coefficient representation.
 *
 * Pose indices are obtained from measurement.i and measurement.j.
 *
 * Throws std::out_of_range for invalid pose indices.
 */
SparserSE2EdgeResidual evaluateSparserSE2AmbientEdge(
    const std::vector<Pose2State>& poses,
    const RelativePoseMeasurement& measurement);

/**
 * Compare the ambient edge residual with SymForce's generated
 * EdgeResidual<double>() implementation.
 *
 * relative_error =
 *
 *   ||r_ambient - r_symforce|| / max(1, ||r_symforce||)
 *
 * A comparison passes when relative_error <= tolerance.
 */
SparserSE2EdgeCheck checkSparserSE2Edge(
    const std::vector<Pose2State>& poses,
    const RelativePoseMeasurement& measurement,
    double tolerance = 1e-12);

}  // namespace cora_symforce
