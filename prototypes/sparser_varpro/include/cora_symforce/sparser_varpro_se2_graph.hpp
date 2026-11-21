#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <vector>

#include "cora_symforce/measurement.hpp"
#include "cora_symforce/pose2.hpp"

namespace cora_symforce {

using SparserSE2SparseMatrix =
    Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

/**
 * Global ambient coefficient matrices for an SE(2) pose graph.
 *
 * Xc ordering:
 *   [vec(R0), vec(R1), ..., vec(R_(n-1))]
 *
 * Four ambient entries per pose, column-major.
 *
 * Xf ordering:
 *   [t0.x, t0.y, t1.x, t1.y, ...]
 *
 * Two translation entries per pose.
 *
 * Residual row ordering:
 *   Six rows per measurement, in measurement order.
 */
struct SparserSE2GraphAssembly {
    SparserSE2SparseMatrix Ac;
    SparserSE2SparseMatrix Af;

    int num_poses = 0;
    int num_edges = 0;
};

/**
 * Assemble all local edge coefficient blocks into global sparse matrices.
 *
 * Ac dimensions: (6*m) x (4*n)
 * Af dimensions: (6*m) x (2*n)
 *
 * Translation gauge removal is intentionally NOT performed here.
 *
 * Duplicate triplet coordinates are summed by Eigen. This also
 * handles self-edges where source and destination indices coincide.
 */
SparserSE2GraphAssembly assembleSparserSE2Graph(
    const std::vector<Pose2State>& poses,
    const std::vector<RelativePoseMeasurement>& measurements);

/**
 * Pack all rotations in global column-major ambient ordering.
 *
 * Rotations are reconstructed from atan2(R(1,0), R(0,0)) to
 * match the convention of the existing SymForce-generated residual.
 */
Eigen::VectorXd packSparserSE2GraphRotations(
    const std::vector<Pose2State>& poses);

/**
 * Pack all translations in global pose ordering.
 */
Eigen::VectorXd packSparserSE2GraphTranslations(
    const std::vector<Pose2State>& poses);

/**
 * Evaluate the complete ambient graph residual:
 *
 *   Ac * Xc + Af * Xf
 */
Eigen::VectorXd evaluateSparserSE2AmbientGraph(
    const SparserSE2GraphAssembly& assembly,
    const std::vector<Pose2State>& poses);

}  // namespace cora_symforce
