#include "cora_symforce/sparser_varpro_se2_translation.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/SparseCholesky>

namespace cora_symforce {
namespace {

class DisjointSet {
public:
    explicit DisjointSet(int n)
        : parent_(static_cast<std::size_t>(n)),
          rank_(static_cast<std::size_t>(n), 0) {
        std::iota(parent_.begin(), parent_.end(), 0);
    }

    int find(int x) {
        const std::size_t index = static_cast<std::size_t>(x);

        if (parent_[index] != x) {
            parent_[index] = find(parent_[index]);
        }

        return parent_[index];
    }

    void unite(int a, int b) {
        a = find(a);
        b = find(b);

        if (a == b) {
            return;
        }

        const std::size_t ia = static_cast<std::size_t>(a);
        const std::size_t ib = static_cast<std::size_t>(b);

        if (rank_[ia] < rank_[ib]) {
            std::swap(a, b);
        }

        const std::size_t root_a = static_cast<std::size_t>(a);
        const std::size_t root_b = static_cast<std::size_t>(b);

        parent_[root_b] = a;

        if (rank_[root_a] == rank_[root_b]) {
            ++rank_[root_a];
        }
    }

private:
    std::vector<int> parent_;
    std::vector<int> rank_;
};

double relativeSparseError(
    const SparserSE2SparseMatrix& reference,
    const SparserSE2SparseMatrix& approximation) {

    if (reference.rows() != approximation.rows() ||
        reference.cols() != approximation.cols()) {
        throw std::invalid_argument(
            "Sparse matrix comparison: dimension mismatch.");
    }

    const SparserSE2SparseMatrix difference =
        reference - approximation;

    return difference.norm() /
        std::max(1.0, reference.norm());
}

void validateInput(
    const SparserSE2GraphAssembly& assembly,
    const std::vector<RelativePoseMeasurement>& measurements,
    double tolerance) {

    if (assembly.num_poses < 0 || assembly.num_edges < 0) {
        throw std::invalid_argument(
            "Translation factorization: negative graph dimensions.");
    }

    if (static_cast<int>(measurements.size()) != assembly.num_edges) {
        throw std::invalid_argument(
            "Translation factorization: measurement count mismatch.");
    }

    const int expected_rows = 6 * assembly.num_edges;
    const int expected_af_cols = 2 * assembly.num_poses;
    const int expected_ac_cols = 4 * assembly.num_poses;

    if (assembly.Ac.rows() != expected_rows ||
        assembly.Ac.cols() != expected_ac_cols ||
        assembly.Af.rows() != expected_rows ||
        assembly.Af.cols() != expected_af_cols) {
        throw std::invalid_argument(
            "Translation factorization: assembly dimensions are inconsistent.");
    }

    if (!std::isfinite(tolerance) || tolerance < 0.0) {
        throw std::invalid_argument(
            "Translation factorization: invalid tolerance.");
    }

    for (const auto& measurement : measurements) {
        if (measurement.i >=
                static_cast<std::size_t>(assembly.num_poses) ||
            measurement.j >=
                static_cast<std::size_t>(assembly.num_poses)) {
            throw std::out_of_range(
                "Translation factorization: invalid measurement pose index.");
        }

        if (!std::isfinite(measurement.tau) ||
            measurement.tau < 0.0) {
            throw std::invalid_argument(
                "Translation factorization: tau must be finite and non-negative.");
        }
    }
}

}  // namespace

SparserSE2TranslationFactorization
factorizeSparserSE2Translations(
    const SparserSE2GraphAssembly& assembly,
    const std::vector<RelativePoseMeasurement>& measurements,
    double tolerance) {

    validateInput(assembly, measurements, tolerance);

    const int n = assembly.num_poses;
    const int m = assembly.num_edges;
    const int rows = 6 * m;
    const int full_translation_columns = 2 * n;

    using SparseMatrix = SparserSE2SparseMatrix;
    using Triplet = Eigen::Triplet<double, int>;

    SparserSE2TranslationFactorization result;

    result.num_poses = n;
    result.num_edges = m;

    // --------------------------------------------------------
    // 1. Build translation-connected components.
    //
    // Only measurements with tau > 0 constrain relative
    // translations. Rotation-only edges must NOT connect
    // translation components.
    // --------------------------------------------------------

    DisjointSet dsu(n);

    for (const auto& measurement : measurements) {
        if (measurement.tau > 0.0) {
            dsu.unite(
                static_cast<int>(measurement.i),
                static_cast<int>(measurement.j));
        }
    }

    // Find the smallest pose index in each component.
    std::vector<int> smallest_by_root(
        static_cast<std::size_t>(n), n);

    for (int pose = 0; pose < n; ++pose) {
        const int root = dsu.find(pose);

        int& smallest =
            smallest_by_root[static_cast<std::size_t>(root)];

        smallest = std::min(smallest, pose);
    }

    result.anchor_by_pose.resize(static_cast<std::size_t>(n));

    for (int pose = 0; pose < n; ++pose) {
        const int root = dsu.find(pose);

        result.anchor_by_pose[static_cast<std::size_t>(pose)] =
            smallest_by_root[static_cast<std::size_t>(root)];
    }

    // Count connected components.
    for (int pose = 0; pose < n; ++pose) {
        if (result.anchor_by_pose[static_cast<std::size_t>(pose)] == pose) {
            ++result.num_components;
        }
    }

    // --------------------------------------------------------
    // 2. Assign reduced coordinates.
    //
    // Each non-anchor pose gets two reduced coordinates:
    //
    //     tx_pose - tx_anchor
    //     ty_pose - ty_anchor
    // --------------------------------------------------------

    result.reduced_col_by_pose.assign(
        static_cast<std::size_t>(n), -1);

    int free_pose_count = 0;

    for (int pose = 0; pose < n; ++pose) {
        const int anchor =
            result.anchor_by_pose[static_cast<std::size_t>(pose)];

        if (pose == anchor) {
            continue;
        }

        result.reduced_col_by_pose[static_cast<std::size_t>(pose)] =
            2 * free_pose_count;

        ++free_pose_count;
    }

    result.num_free_translation_poses = free_pose_count;

    const int reduced_dimension = 2 * free_pose_count;

    // --------------------------------------------------------
    // 3. Construct C by selecting non-anchor columns of Af.
    //
    // C = Af(:, non_anchor_translation_columns)
    //
    // Since Af is a weighted graph incidence matrix, its
    // anchor columns are minus the sum of the non-anchor
    // columns in each connected component.
    // --------------------------------------------------------

    result.C.resize(rows, reduced_dimension);

    std::vector<Triplet> c_triplets;
    c_triplets.reserve(
        static_cast<std::size_t>(assembly.Af.nonZeros()));

    for (int pose = 0; pose < n; ++pose) {
        const int reduced_base =
            result.reduced_col_by_pose[static_cast<std::size_t>(pose)];

        if (reduced_base < 0) {
            continue;
        }

        for (int axis = 0; axis < 2; ++axis) {
            const int source_column = 2 * pose + axis;
            const int target_column = reduced_base + axis;

            for (SparseMatrix::InnerIterator it(
                     assembly.Af, source_column);
                 it; ++it) {

                c_triplets.emplace_back(
                    it.row(), target_column, it.value());
            }
        }
    }

    result.C.setFromTriplets(
        c_triplets.begin(), c_triplets.end());

    result.C.makeCompressed();

    // --------------------------------------------------------
    // 4. Construct R.
    //
    // For each non-anchor pose p with anchor a:
    //
    //     q_p.x = t_p.x - t_a.x
    //     q_p.y = t_p.y - t_a.y
    //
    // Thus:
    //
    //     Af * Xf = C * (R * Xf)
    // --------------------------------------------------------

    result.R.resize(reduced_dimension, full_translation_columns);

    std::vector<Triplet> r_triplets;
    r_triplets.reserve(
        static_cast<std::size_t>(4 * free_pose_count));

    for (int pose = 0; pose < n; ++pose) {
        const int reduced_base =
            result.reduced_col_by_pose[static_cast<std::size_t>(pose)];

        if (reduced_base < 0) {
            continue;
        }

        const int anchor =
            result.anchor_by_pose[static_cast<std::size_t>(pose)];

        for (int axis = 0; axis < 2; ++axis) {
            const int reduced_row = reduced_base + axis;

            const int pose_column = 2 * pose + axis;
            const int anchor_column = 2 * anchor + axis;

            r_triplets.emplace_back(
                reduced_row, pose_column, 1.0);

            r_triplets.emplace_back(
                reduced_row, anchor_column, -1.0);
        }
    }

    result.R.setFromTriplets(
        r_triplets.begin(), r_triplets.end());

    result.R.makeCompressed();

    // --------------------------------------------------------
    // 5. Verify Af = C * R.
    // --------------------------------------------------------

    const SparseMatrix reconstructed_Af =
        result.C * result.R;

    result.factorization_relative_error =
        relativeSparseError(assembly.Af, reconstructed_Af);

    if (result.factorization_relative_error > tolerance) {
        throw std::runtime_error(
            "Translation factorization failed: Af != C*R. Relative error = " +
            std::to_string(result.factorization_relative_error));
    }

    // --------------------------------------------------------
    // 6. Construct reduced metric G = C^T C.
    //
    // Square-root weights are already in Af and therefore C.
    // --------------------------------------------------------

    result.G = result.C.transpose() * result.C;
    result.G.makeCompressed();

    // --------------------------------------------------------
    // 7. Sparse Cholesky:
    //
    //     G = L * L^T
    //
    // If there are no free variables, G is 0x0 and there
    // is no numerical factorization to perform.
    // --------------------------------------------------------

    result.L.resize(reduced_dimension, reduced_dimension);

    if (reduced_dimension > 0) {
        Eigen::SimplicialLLT<SparseMatrix> llt;

        llt.compute(result.G);

        if (llt.info() != Eigen::Success) {
            throw std::runtime_error(
                "Translation factorization: sparse Cholesky failed.");
        }

        result.L = llt.matrixL();
        result.L.makeCompressed();

        // Eigen applies a fill-reducing symmetric permutation:
        // P * G * P^T = L * L^T.
        result.permutationP = llt.permutationP();

        result.cholesky_computed = true;

        const SparseMatrix permuted_G =
            result.permutationP *
            result.G *
            result.permutationP.transpose();

        const SparseMatrix reconstructed_G =
            result.L * result.L.transpose();

        result.cholesky_relative_error =
            relativeSparseError(permuted_G, reconstructed_G);

        if (result.cholesky_relative_error > tolerance) {
            throw std::runtime_error(
                "Translation factorization: G != L*L^T. Relative error = " +
                std::to_string(result.cholesky_relative_error));
        }
    } else {
        result.cholesky_computed = false;
        result.cholesky_relative_error = 0.0;
    }

    return result;
}

Eigen::VectorXd packSparserSE2Translations(
    const std::vector<Pose2State>& poses) {

    Eigen::VectorXd Xf(
        2 * static_cast<Eigen::Index>(poses.size()));

    for (std::size_t pose = 0; pose < poses.size(); ++pose) {
        if (!poses[pose].t.allFinite()) {
            throw std::invalid_argument(
                "Translation packing: non-finite pose translation.");
        }

        Xf.segment<2>(
            2 * static_cast<Eigen::Index>(pose)) = poses[pose].t;
    }

    return Xf;
}

Eigen::VectorXd packSparserSE2RelativeTranslations(
    const SparserSE2TranslationFactorization& factorization,
    const std::vector<Pose2State>& poses) {

    if (static_cast<int>(poses.size()) != factorization.num_poses) {
        throw std::invalid_argument(
            "Reduced translation packing: pose count mismatch.");
    }

    const Eigen::VectorXd Xf =
        packSparserSE2Translations(poses);

    return factorization.R * Xf;
}

}  // namespace cora_symforce
