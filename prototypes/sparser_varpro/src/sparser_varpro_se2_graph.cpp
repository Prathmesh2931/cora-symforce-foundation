#include "cora_symforce/sparser_varpro_se2_graph.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cora_symforce/sparser_varpro_se2_edge.hpp"

namespace cora_symforce {
namespace {

using Triplet = Eigen::Triplet<double, int>;

void validateGraphSizes(
    const std::vector<Pose2State>& poses,
    const std::vector<RelativePoseMeasurement>& measurements) {

    const std::size_t max_index =
        static_cast<std::size_t>(
            std::numeric_limits<int>::max());

    if (poses.size() > max_index / 4) {
        throw std::invalid_argument(
            "SPARSER graph: too many poses for sparse integer indexing.");
    }

    if (measurements.size() > max_index / 6) {
        throw std::invalid_argument(
            "SPARSER graph: too many edges for sparse integer indexing.");
    }
}

void validateEdgeIndices(
    std::size_t num_poses,
    const RelativePoseMeasurement& measurement) {

    if (measurement.i >= num_poses ||
        measurement.j >= num_poses) {
        throw std::out_of_range(
            "SPARSER graph: measurement references an invalid pose.");
    }
}

Eigen::Matrix2d rotationFromPose(
    const Eigen::Matrix2d& R) {

    if (!R.allFinite()) {
        throw std::invalid_argument(
            "SPARSER graph: non-finite rotation matrix.");
    }

    const double theta = std::atan2(R(1, 0), R(0, 0));
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    Eigen::Matrix2d canonical;
    canonical << c, -s,
                 s,  c;

    return canonical;
}

}  // namespace

SparserSE2GraphAssembly assembleSparserSE2Graph(
    const std::vector<Pose2State>& poses,
    const std::vector<RelativePoseMeasurement>& measurements) {

    validateGraphSizes(poses, measurements);

    const int n = static_cast<int>(poses.size());
    const int m = static_cast<int>(measurements.size());

    const int rows = 6 * m;
    const int rotation_columns = 4 * n;
    const int translation_columns = 2 * n;

    SparserSE2GraphAssembly result;

    result.num_poses = n;
    result.num_edges = m;

    result.Ac.resize(rows, rotation_columns);
    result.Af.resize(rows, translation_columns);

    std::vector<Triplet> ac_triplets;
    std::vector<Triplet> af_triplets;

    for (int edge_index = 0; edge_index < m; ++edge_index) {

        const RelativePoseMeasurement& measurement =
            measurements[static_cast<std::size_t>(edge_index)];

        validateEdgeIndices(poses.size(), measurement);

        const int i = static_cast<int>(measurement.i);
        const int j = static_cast<int>(measurement.j);

        const int row_offset = 6 * edge_index;

        // Obtain the already-validated local 6x8 and 6x4 blocks.
        const SparserSE2EdgeBlocks local =
            buildSparserSE2EdgeBlocks(measurement);

        // ------------------------------------------------------
        // Assemble Ac.
        //
        // Local columns 0..3: source rotation i.
        // Local columns 4..7: destination rotation j.
        //
        // Global columns:
        //   source      = 4*i + local_column
        //   destination = 4*j + local_column - 4
        // ------------------------------------------------------

        for (int local_row = 0; local_row < 6; ++local_row) {

            const int global_row = row_offset + local_row;

            for (int local_col = 0; local_col < 8; ++local_col) {

                const double value =
                    local.Ac(local_row, local_col);

                if (value == 0.0) {
                    continue;
                }

                const int pose_index =
                    (local_col < 4) ? i : j;

                const int coordinate =
                    (local_col < 4)
                        ? local_col
                        : local_col - 4;

                const int global_col =
                    4 * pose_index + coordinate;

                ac_triplets.emplace_back(
                    global_row, global_col, value);
            }
        }

        // ------------------------------------------------------
        // Assemble Af.
        //
        // Local columns 0..1: source translation i.
        // Local columns 2..3: destination translation j.
        //
        // Global columns:
        //   source      = 2*i + local_column
        //   destination = 2*j + local_column - 2
        // ------------------------------------------------------

        for (int local_row = 0; local_row < 6; ++local_row) {

            const int global_row = row_offset + local_row;

            for (int local_col = 0; local_col < 4; ++local_col) {

                const double value =
                    local.Af(local_row, local_col);

                if (value == 0.0) {
                    continue;
                }

                const int pose_index =
                    (local_col < 2) ? i : j;

                const int coordinate =
                    (local_col < 2)
                        ? local_col
                        : local_col - 2;

                const int global_col =
                    2 * pose_index + coordinate;

                af_triplets.emplace_back(
                    global_row, global_col, value);
            }
        }
    }

    // Eigen sums duplicate triplet coordinates.
    // This is important for repeated pose indices and self-edges.
    result.Ac.setFromTriplets(
        ac_triplets.begin(), ac_triplets.end());

    result.Af.setFromTriplets(
        af_triplets.begin(), af_triplets.end());

    result.Ac.makeCompressed();
    result.Af.makeCompressed();

    return result;
}

Eigen::VectorXd packSparserSE2GraphRotations(
    const std::vector<Pose2State>& poses) {

    Eigen::VectorXd Xc(4 * static_cast<Eigen::Index>(poses.size()));

    for (std::size_t pose_index = 0;
         pose_index < poses.size();
         ++pose_index) {

        const Eigen::Matrix2d R =
            rotationFromPose(poses[pose_index].R);

        const Eigen::Index offset =
            4 * static_cast<Eigen::Index>(pose_index);

        Xc(offset + 0) = R(0, 0);
        Xc(offset + 1) = R(1, 0);
        Xc(offset + 2) = R(0, 1);
        Xc(offset + 3) = R(1, 1);
    }

    return Xc;
}

Eigen::VectorXd packSparserSE2GraphTranslations(
    const std::vector<Pose2State>& poses) {

    Eigen::VectorXd Xf(2 * static_cast<Eigen::Index>(poses.size()));

    for (std::size_t pose_index = 0;
         pose_index < poses.size();
         ++pose_index) {

        const Eigen::Vector2d& t =
            poses[pose_index].t;

        if (!t.allFinite()) {
            throw std::invalid_argument(
                "SPARSER graph: non-finite translation.");
        }

        const Eigen::Index offset =
            2 * static_cast<Eigen::Index>(pose_index);

        Xf.segment<2>(offset) = t;
    }

    return Xf;
}

Eigen::VectorXd evaluateSparserSE2AmbientGraph(
    const SparserSE2GraphAssembly& assembly,
    const std::vector<Pose2State>& poses) {

    if (static_cast<int>(poses.size()) != assembly.num_poses) {
        throw std::invalid_argument(
            "SPARSER graph evaluation: pose count does not match assembly.");
    }

    const Eigen::VectorXd Xc =
        packSparserSE2GraphRotations(poses);

    const Eigen::VectorXd Xf =
        packSparserSE2GraphTranslations(poses);

    return assembly.Ac * Xc + assembly.Af * Xf;
}

}  // namespace cora_symforce
