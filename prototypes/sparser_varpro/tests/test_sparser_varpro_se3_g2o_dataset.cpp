#include "cora_symforce/sparser_varpro_se3_g2o_dataset.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error(
                "Usage: test_sparser_varpro_se3_g2o_dataset <dataset.g2o>");
        }

        const cora_symforce::SparserSE3G2oDataset dataset =
            cora_symforce::loadSparserSE3G2oDataset(argv[1]);

        require(
            dataset.poses.size() == 1661,
            "Expected 1661 poses.");

        require(
            dataset.vertex_ids.size() == dataset.poses.size(),
            "Vertex ID count does not match pose count.");

        require(
            dataset.edges.size() == 6275,
            "Expected 6275 edges.");

        // Verify deterministic ascending vertex-ID ordering.
        for (std::size_t i = 1; i < dataset.vertex_ids.size(); ++i) {
            require(
                dataset.vertex_ids[i - 1] < dataset.vertex_ids[i],
                "Vertex IDs are not strictly increasing.");
        }

        // Verify all pose states.
        for (std::size_t i = 0; i < dataset.poses.size(); ++i) {
            const auto& pose = dataset.poses[i];

            require(
                pose.R.allFinite() && pose.t.allFinite(),
                "Pose contains non-finite values.");

            require(
                (pose.R.transpose() * pose.R -
                 Eigen::Matrix3d::Identity()).norm() < 1e-10,
                "Loaded rotation is not orthogonal.");

            require(
                std::abs(pose.R.determinant() - 1.0) < 1e-10,
                "Loaded rotation determinant is not +1.");
        }

        // The first Garage vertex is the identity pose.
        require(
            dataset.vertex_ids.front() == 0,
            "Unexpected first vertex ID.");

        require(
            dataset.poses.front().t.norm() < 1e-12,
            "Unexpected first vertex translation.");

        require(
            (dataset.poses.front().R -
             Eigen::Matrix3d::Identity()).norm() < 1e-12,
            "Unexpected first vertex rotation.");

        double maximum_cross_block = 0.0;
        double maximum_translation_anisotropy = 0.0;
        double maximum_rotation_off_diagonal = 0.0;

        for (const auto& edge : dataset.edges) {
            const auto& measurement = edge.measurement;
            const auto& information = edge.information;

            require(
                measurement.i < dataset.poses.size() &&
                measurement.j < dataset.poses.size(),
                "Edge has invalid internal pose indices.");

            require(
                dataset.vertex_ids[measurement.i] ==
                    edge.source_vertex_i &&
                dataset.vertex_ids[measurement.j] ==
                    edge.source_vertex_j,
                "Original vertex IDs do not match internal indices.");

            require(
                edge.source_line > 0,
                "Edge has invalid source line number.");

            require(
                measurement.R.allFinite() &&
                measurement.t.allFinite(),
                "Edge measurement contains non-finite values.");

            require(
                information.allFinite(),
                "Information matrix contains non-finite values.");

            require(
                (information - information.transpose()).norm() < 1e-12,
                "Information matrix is not symmetric.");

            require(
                std::abs(measurement.kappa) < 1e-15,
                "Translation-only experiment must have kappa = 0.");

            const double tau = information(0, 0);

            require(
                tau >= 0.0 &&
                std::abs(measurement.tau - tau) < 1e-12,
                "Extracted translation weight is incorrect.");

            const Eigen::Matrix3d translation_block =
                information.block<3, 3>(0, 0);

            require(
                (translation_block -
                 tau * Eigen::Matrix3d::Identity()).norm() < 1e-10,
                "Translation information block is not tau * I.");

            const Eigen::Matrix3d cross_block =
                information.block<3, 3>(0, 3);

            maximum_cross_block = std::max(
                maximum_cross_block,
                cross_block.cwiseAbs().maxCoeff());

            const Eigen::Matrix3d rotation_block =
                information.block<3, 3>(3, 3);

            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    if (r != c) {
                        maximum_rotation_off_diagonal = std::max(
                            maximum_rotation_off_diagonal,
                            std::abs(rotation_block(r, c)));
                    }
                }
            }

            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>
                translation_eigen(
                    translation_block);

            require(
                translation_eigen.info() == Eigen::Success,
                "Translation information eigendecomposition failed.");

            const double lambda_min =
                translation_eigen.eigenvalues().minCoeff();

            const double lambda_max =
                translation_eigen.eigenvalues().maxCoeff();

            if (lambda_max > 0.0) {
                maximum_translation_anisotropy = std::max(
                    maximum_translation_anisotropy,
                    1.0 - lambda_min / lambda_max);
            }
        }

        require(
            maximum_cross_block < 1e-10,
            "Translation-rotation cross block is unexpectedly nonzero.");

        require(
            maximum_translation_anisotropy < 1e-10,
            "Translation information is unexpectedly anisotropic.");

        // Verify that rotational anisotropy was preserved rather than
        // silently replaced by an isotropic scalar weight.
        require(
            maximum_rotation_off_diagonal > 0.01,
            "Expected nonzero rotational off-diagonal information.");

        const auto& first_information =
            dataset.edges.front().information;

        require(
            std::abs(first_information(0, 0) - 1.0) < 1e-10,
            "First edge translation information changed.");

        require(
            std::abs(first_information(3, 3) - 4.00073) < 1e-4,
            "First edge rotational information was not preserved.");

        require(
            std::abs(first_information(3, 5) - 0.0691425) < 1e-4,
            "First edge rotational off-diagonal information was not preserved.");

        std::cout << "SE3 g2o dataset loader test passed.\n";
        std::cout << "  Poses: " << dataset.poses.size() << '\n';
        std::cout << "  Edges: " << dataset.edges.size() << '\n';
        std::cout << "  FIX records: " << dataset.fixed_vertex_ids.size() << '\n';
        std::cout << "  Maximum translation anisotropy: "
                  << maximum_translation_anisotropy << '\n';
        std::cout << "  Maximum translation-rotation coupling: "
                  << maximum_cross_block << '\n';
        std::cout << "  Maximum rotational off-diagonal: "
                  << maximum_rotation_off_diagonal << '\n';

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "TEST FAILED: " << error.what() << '\n';
        return 1;
    }
}
