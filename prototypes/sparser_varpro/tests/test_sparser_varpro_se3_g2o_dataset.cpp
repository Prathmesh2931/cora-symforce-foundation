#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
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


namespace sparser_g2o_extra_tests {

struct TempG2oFile {
    std::string path;
    explicit TempG2oFile(const std::string& filename, const std::string& content)
        : path("/tmp/" + filename) {
        std::ofstream out(path);
        if (!out.is_open()) {
            throw std::runtime_error("Failed to create temp g2o file: " + path);
        }
        out << content;
    }
    ~TempG2oFile() {
        std::remove(path.c_str());
    }
};

void g2oExpect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void testFixRecordParsing() {
    const std::string content =
        "VERTEX_SE3:QUAT 10 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "VERTEX_SE3:QUAT 20 1.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "EDGE_SE3:QUAT 10 20 1.0 0.0 0.0 0.0 0.0 0.0 1.0 "
        "5.0 0.0 0.0 0.0 0.0 0.0 "
        "5.0 0.0 0.0 0.0 0.0 "
        "5.0 0.0 0.0 0.0 "
        "2.0 0.1 0.0 "
        "3.0 -0.2 "
        "4.0\n"
        "FIX 10\n";

    TempG2oFile tmp("sparser_test_fix_record.g2o", content);
    const auto dataset = cora_symforce::loadSparserSE3G2oDataset(tmp.path);

    g2oExpect(dataset.poses.size() == 2, "FIX test: expected 2 poses.");
    g2oExpect(
        dataset.vertex_ids == std::vector<std::int64_t>({10, 20}),
        "FIX test: vertex_ids mismatch.");
    g2oExpect(
        dataset.fixed_vertex_ids == std::vector<std::int64_t>({10}),
        "FIX test: fixed_vertex_ids did not record FIX 10.");
    g2oExpect(dataset.edges.size() == 1, "FIX test: expected 1 edge.");
    g2oExpect(
        std::abs(dataset.edges[0].measurement.tau - 5.0) < 1e-12,
        "FIX test: extracted tau mismatch.");
    g2oExpect(
        dataset.edges[0].measurement.kappa == 0.0,
        "FIX test: kappa should remain 0.0 on load.");
}

void testAnisotropicTranslationRejected() {
    const std::string diag_aniso =
        "VERTEX_SE3:QUAT 0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "VERTEX_SE3:QUAT 1 1.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "EDGE_SE3:QUAT 0 1 1.0 0.0 0.0 0.0 0.0 0.0 1.0 "
        "5.0 0.0 0.0 0.0 0.0 0.0 "
        "5.0 0.0 0.0 0.0 0.0 "
        "2.0 0.0 0.0 0.0 "
        "1.0 0.0 0.0 "
        "1.0 0.0 "
        "1.0\n";

    bool rejected_diag = false;
    try {
        TempG2oFile tmp("sparser_test_aniso_diag.g2o", diag_aniso);
        (void)cora_symforce::loadSparserSE3G2oDataset(tmp.path);
    } catch (const std::runtime_error&) {
        rejected_diag = true;
    }
    g2oExpect(rejected_diag, "Anisotropic diagonal Omega_tt was accepted.");

    const std::string offdiag_aniso =
        "VERTEX_SE3:QUAT 0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "VERTEX_SE3:QUAT 1 1.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "EDGE_SE3:QUAT 0 1 1.0 0.0 0.0 0.0 0.0 0.0 1.0 "
        "5.0 0.25 0.0 0.0 0.0 0.0 "
        "5.0 0.0 0.0 0.0 0.0 "
        "5.0 0.0 0.0 0.0 "
        "1.0 0.0 0.0 "
        "1.0 0.0 "
        "1.0\n";

    bool rejected_offdiag = false;
    try {
        TempG2oFile tmp("sparser_test_aniso_offdiag.g2o", offdiag_aniso);
        (void)cora_symforce::loadSparserSE3G2oDataset(tmp.path);
    } catch (const std::runtime_error&) {
        rejected_offdiag = true;
    }
    g2oExpect(rejected_offdiag, "Off-diagonal Omega_tt was accepted.");
}

void testTranslationRotationCouplingRejected() {
    const std::string coupled =
        "VERTEX_SE3:QUAT 0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "VERTEX_SE3:QUAT 1 1.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "EDGE_SE3:QUAT 0 1 1.0 0.0 0.0 0.0 0.0 0.0 1.0 "
        "5.0 0.0 0.0 1e-3 0.0 0.0 "
        "5.0 0.0 0.0 0.0 0.0 "
        "5.0 0.0 0.0 0.0 "
        "1.0 0.0 0.0 "
        "1.0 0.0 "
        "1.0\n";

    bool rejected = false;
    try {
        TempG2oFile tmp("sparser_test_tr_coupling.g2o", coupled);
        (void)cora_symforce::loadSparserSE3G2oDataset(tmp.path);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    g2oExpect(rejected, "Non-zero Omega_tr coupling was accepted.");
}

void testInvalidQuaternionRejected() {
    const std::string bad_vertex_q =
        "VERTEX_SE3:QUAT 0 0.0 0.0 0.0 0.0 0.0 0.0 2.0\n";

    bool rejected_vertex = false;
    try {
        TempG2oFile tmp("sparser_test_bad_vertex_q.g2o", bad_vertex_q);
        (void)cora_symforce::loadSparserSE3G2oDataset(tmp.path);
    } catch (const std::runtime_error&) {
        rejected_vertex = true;
    }
    g2oExpect(rejected_vertex, "Unnormalized vertex quaternion was accepted.");

    const std::string bad_edge_q =
        "VERTEX_SE3:QUAT 0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "VERTEX_SE3:QUAT 1 1.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        "EDGE_SE3:QUAT 0 1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 "
        "5.0 0.0 0.0 0.0 0.0 0.0 "
        "5.0 0.0 0.0 0.0 0.0 "
        "5.0 0.0 0.0 0.0 "
        "1.0 0.0 0.0 "
        "1.0 0.0 "
        "1.0\n";

    bool rejected_edge = false;
    try {
        TempG2oFile tmp("sparser_test_bad_edge_q.g2o", bad_edge_q);
        (void)cora_symforce::loadSparserSE3G2oDataset(tmp.path);
    } catch (const std::runtime_error&) {
        rejected_edge = true;
    }
    g2oExpect(rejected_edge, "Zero edge quaternion was accepted.");
}

void runAllExtraG2oParserTests() {
    testFixRecordParsing();
    testAnisotropicTranslationRejected();
    testTranslationRotationCouplingRejected();
    testInvalidQuaternionRejected();
}

}  // namespace sparser_g2o_extra_tests

int main(int argc, char** argv) {
    try {
    sparser_g2o_extra_tests::runAllExtraG2oParserTests();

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
