#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <vector>

#include "cora_symforce/sparser_varpro_se2_graph.hpp"
#include "cora_symforce/measurement.hpp"

namespace cora_symforce {

/**
 * Translation variable-projection factorization.
 *
 * Starting representation:
 *
 *     r = Ac * Xc + Af * Xf
 *
 * Translation factorization:
 *
 *     Af = C * R
 *
 * C:
 *     A full-column-rank basis for col(Af).
 *
 * R:
 *     Maps absolute translations into anchor-relative translations.
 *
 * Reduced metric:
 *
 *     G = C.transpose() * C
 *
 * Cholesky factor:
 *
 *     G = L * L.transpose()
 *
 * IMPORTANT:
 * Square-root measurement weights are already incorporated into Af.
 * Therefore Omega = I and G = C^T C.
 *
 * Translation ordering in Xf:
 *
 *     [tx0, ty0, tx1, ty1, ...]
 *
 * Reduced ordering:
 *
 *     For every non-anchor pose p:
 *       [tx_p - tx_anchor, ty_p - ty_anchor]
 */
struct SparserSE2TranslationFactorization {
    using SparseMatrix = SparserSE2SparseMatrix;

    SparseMatrix C;
    SparseMatrix R;
    SparseMatrix G;
    SparseMatrix L;

    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> permutationP;

    // Translation-connected component anchor for every pose.
    std::vector<int> anchor_by_pose;

    // Starting column in the reduced coordinate vector.
    // -1 means this pose is the component anchor.
    std::vector<int> reduced_col_by_pose;

    int num_poses = 0;
    int num_edges = 0;
    int num_components = 0;
    int num_free_translation_poses = 0;

    double factorization_relative_error = 0.0;
    double cholesky_relative_error = 0.0;

    bool cholesky_computed = false;
};

/**
 * Factorize the free translation coefficient matrix:
 *
 *     Af = C * R
 *
 * Connected components are determined using edges with tau > 0.
 * One smallest-index pose is selected as the translation anchor
 * of each component.
 *
 * C consists of the columns of Af corresponding to non-anchor poses.
 *
 * R maps each absolute translation to:
 *
 *     t_pose - t_component_anchor
 *
 * Then computes:
 *
 *     G = C^T C
 *     G = L L^T
 *
 * measurements must be exactly the measurement sequence used to
 * construct assembly.
 *
 * Throws on inconsistent dimensions, invalid indices, invalid weights,
 * failed factorization, or an inaccurate Af = C R reconstruction.
 */
SparserSE2TranslationFactorization
factorizeSparserSE2Translations(
    const SparserSE2GraphAssembly& assembly,
    const std::vector<RelativePoseMeasurement>& measurements,
    double tolerance = 1e-12);

/**
 * Pack absolute translations in the global Xf ordering.
 */
Eigen::VectorXd packSparserSE2Translations(
    const std::vector<Pose2State>& poses);

/**
 * Pack anchor-relative translations:
 *
 *     q = R * Xf
 */
Eigen::VectorXd packSparserSE2RelativeTranslations(
    const SparserSE2TranslationFactorization& factorization,
    const std::vector<Pose2State>& poses);

}  // namespace cora_symforce
