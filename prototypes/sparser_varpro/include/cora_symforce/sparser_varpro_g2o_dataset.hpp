#pragma once

#include "cora_symforce/measurement.hpp"
#include "cora_symforce/pose2.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace cora_symforce {

struct SparserSE2G2ODataset {
    std::string source_path;
    std::vector<int> vertex_ids;
    std::vector<Pose2State> initial_poses;
    std::vector<RelativePoseMeasurement> measurements;
};

/**
 * Strict reader for planar g2o files:
 *
 *   VERTEX_SE2 id x y theta
 *   EDGE_SE2 id_i id_j dx dy dtheta
 *            I11 I12 I13 I22 I23 I33
 *
 * Current measurement representation supports:
 *   - isotropic translational information: I11 ~= I22
 *   - zero off-diagonal information entries
 *
 * Maps information weights as:
 *   tau   = (I11 + I22) / 2
 *   kappa = I33 / 2
 *
 * The kappa mapping matches the local quadratic approximation
 * of the current chordal SO(2) residual. It is not an exact
 * finite-angle equivalence to the standard g2o angular residual.
 *
 * Unsupported information matrices are rejected, not approximated.
 */
SparserSE2G2ODataset loadSparserSE2G2ODataset(
    const std::string& path,
    double information_tolerance = 1e-9);

}  // namespace cora_symforce
