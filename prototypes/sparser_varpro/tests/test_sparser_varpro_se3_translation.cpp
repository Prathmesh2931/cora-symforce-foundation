#include "cora_symforce/sparser_varpro_se3_translation.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cora_symforce::Pose3State;
using cora_symforce::RelativePoseMeasurement3;
using cora_symforce::SparserSE3GraphAssembly;
using cora_symforce::SparserSE3TranslationFactorization;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Eigen::Matrix3d rotation(
    const Eigen::Vector3d& axis,
    double angle) {
    return Eigen::AngleAxisd(
        angle, axis.normalized()).toRotationMatrix();
}

Pose3State makePose(
    double angle,
    const Eigen::Vector3d& axis,
    double x, double y, double z) {

    Pose3State pose;
    pose.R = rotation(axis, angle);
    pose.t << x, y, z;
    return pose;
}

RelativePoseMeasurement3 makeMeasurement(
    std::size_t i,
    std::size_t j,
    double angle,
    const Eigen::Vector3d& axis,
    const Eigen::Vector3d& translation,
    double kappa,
    double tau) {

    RelativePoseMeasurement3 measurement;
    measurement.i = i;
    measurement.j = j;
    measurement.R = rotation(axis, angle);
    measurement.t = translation;
    measurement.kappa = kappa;
    measurement.tau = tau;
    return measurement;
}

SparserSE3GraphAssembly assemble(
    const std::vector<Pose3State>& poses,
    const std::vector<RelativePoseMeasurement3>& measurements) {
    return cora_symforce::assembleSparserSE3Graph(
        poses, measurements);
}

void verifyTranslationCoordinateMap(
    const SparserSE3TranslationFactorization& factorization,
    const std::vector<Pose3State>& poses) {

    const Eigen::VectorXd Xf =
        cora_symforce::packSparserSE3Translations(poses);

    const Eigen::VectorXd reduced =
        factorization.R * Xf;

    for (int pose = 0; pose < factorization.num_poses; ++pose) {
        const int base = factorization.reduced_col_by_pose[
            static_cast<std::size_t>(pose)];

        if (base < 0) {
            continue;
        }

        const int anchor = factorization.anchor_by_pose[
            static_cast<std::size_t>(pose)];

        const Eigen::Vector3d expected =
            poses[static_cast<std::size_t>(pose)].t -
            poses[static_cast<std::size_t>(anchor)].t;

        const Eigen::Vector3d actual = reduced.segment<3>(base);

        expect(
            (actual - expected).norm() < 1e-12,
            "Reduced translation is not pose minus component anchor.");
    }
}

void verifyFullColumnRank(
    const SparserSE3TranslationFactorization& factorization) {

    if (factorization.C.cols() == 0) {
        return;
    }

    const Eigen::MatrixXd dense_C = Eigen::MatrixXd(factorization.C);
    const Eigen::FullPivLU<Eigen::MatrixXd> lu(dense_C);

    expect(
        lu.rank() == factorization.C.cols(),
        "C is not full column rank.");
}

Eigen::VectorXd solveStoredCholesky(
    const SparserSE3TranslationFactorization& factorization,
    const Eigen::VectorXd& rhs) {

    if (!factorization.cholesky_computed) {
        if (rhs.size() != 0) {
            throw std::invalid_argument("Expected empty right-hand side.");
        }
        return Eigen::VectorXd(0);
    }

    const Eigen::VectorXd permuted_rhs =
        factorization.permutationP * rhs;

    const Eigen::VectorXd forward =
        factorization.L.triangularView<Eigen::Lower>().solve(
            permuted_rhs);

    const Eigen::VectorXd backward =
        factorization.L.transpose()
            .triangularView<Eigen::Upper>().solve(forward);

    return factorization.permutationP.transpose() * backward;
}

void verifyCholeskySolve(
    const SparserSE3TranslationFactorization& factorization) {

    if (factorization.G.rows() == 0) {
        return;
    }

    Eigen::VectorXd rhs(factorization.G.rows());

    for (Eigen::Index i = 0; i < rhs.size(); ++i) {
        rhs(i) = std::sin(0.31 * static_cast<double>(i + 1));
    }

    const Eigen::VectorXd sparse_solution =
        solveStoredCholesky(factorization, rhs);

    const Eigen::MatrixXd dense_G =
        Eigen::MatrixXd(factorization.G);

    const Eigen::VectorXd dense_solution =
        dense_G.ldlt().solve(rhs);

    expect(
        (sparse_solution - dense_solution).norm() <
            1e-10 * std::max(1.0, dense_solution.norm()),
        "Permutation-aware Cholesky solve disagrees with dense solve.");

    expect(
        (factorization.G * sparse_solution - rhs).norm() <
            1e-10 * std::max(1.0, rhs.norm()),
        "Cholesky solution has excessive residual.");
}

void testConnectedGraph() {
    const std::vector<Pose3State> poses = {
        makePose(0.10, Eigen::Vector3d::UnitZ(),  0.0, 0.0, 0.0),
        makePose(0.32, Eigen::Vector3d::UnitX(),  1.1,-0.2, 0.3),
        makePose(-0.15,Eigen::Vector3d::UnitY(),  2.0, 0.4,-0.5),
        makePose(0.48, Eigen::Vector3d(1,2,1),    2.7, 1.0, 0.7),
        makePose(-0.30,Eigen::Vector3d(1,-1,2),   3.5,-0.7, 1.1)
    };

    const std::vector<RelativePoseMeasurement3> measurements = {
        makeMeasurement(0, 1,  0.12, Eigen::Vector3d::UnitZ(),
                        {0.9, 0.1, 0.2}, 2.5, 4.0),
        makeMeasurement(1, 2, -0.17, Eigen::Vector3d::UnitX(),
                        {0.8,-0.3, 0.1}, 0.7, 3.2),
        makeMeasurement(2, 3,  0.21, Eigen::Vector3d::UnitY(),
                        {1.0, 0.4,-0.2}, 1.2, 0.8),
        makeMeasurement(3, 4, -0.25, Eigen::Vector3d(1,2,1),
                        {0.7,-0.5, 0.4}, 3.0, 2.0),
        makeMeasurement(0, 4,  0.05, Eigen::Vector3d(1,1,1),
                        {3.0, 0.2, 0.8}, 0.5, 1.5),
        makeMeasurement(1, 3,  0.14, Eigen::Vector3d(1,-1,2),
                        {1.6, 0.9,-0.3}, 1.7, 0.9)
    };

    const auto graph = assemble(poses, measurements);

    const auto factorization =
        cora_symforce::factorizeSparserSE3Translations(
            graph, measurements);

    expect(factorization.num_components == 1,
           "Connected graph should have one component.");

    expect(factorization.num_free_translation_poses == 4,
           "Connected graph should have n-1 free poses.");

    expect(factorization.C.rows() == 72 &&
           factorization.C.cols() == 12,
           "Connected graph C dimensions are incorrect.");

    expect(factorization.R.rows() == 12 &&
           factorization.R.cols() == 15,
           "Connected graph R dimensions are incorrect.");

    expect(factorization.G.rows() == 12 &&
           factorization.G.cols() == 12,
           "Connected graph G dimensions are incorrect.");

    expect(factorization.cholesky_computed,
           "Cholesky should be computed.");

    expect(factorization.factorization_relative_error < 1e-12,
           "Af = C*R reconstruction failed.");

    expect(factorization.cholesky_relative_error < 1e-12,
           "Permuted G = L*L^T reconstruction failed.");

    for (int pose = 0; pose < 5; ++pose) {
        expect(factorization.anchor_by_pose[
                   static_cast<std::size_t>(pose)] == 0,
               "Pose 0 should anchor the connected component.");
    }

    verifyTranslationCoordinateMap(factorization, poses);
    verifyFullColumnRank(factorization);
    verifyCholeskySolve(factorization);

    std::cout << "[PASS] Connected graph factorization\n"
              << "       Components: " << factorization.num_components << "\n"
              << "       Free poses: "
              << factorization.num_free_translation_poses << "\n"
              << "       C: " << factorization.C.rows()
              << " x " << factorization.C.cols() << "\n"
              << "       R: " << factorization.R.rows()
              << " x " << factorization.R.cols() << "\n"
              << "       G: " << factorization.G.rows()
              << " x " << factorization.G.cols() << "\n"
              << "       Af = C*R error: "
              << factorization.factorization_relative_error << "\n"
              << "       Permuted G = L*L^T error: "
              << factorization.cholesky_relative_error << "\n\n";
}

void testDisconnectedGraphAndIsolatedPose() {
    const std::vector<Pose3State> poses = {
        makePose(0.1, Eigen::Vector3d::UnitZ(), 0,0,0),
        makePose(0.2, Eigen::Vector3d::UnitY(), 1,0,0),
        makePose(0.3, Eigen::Vector3d::UnitX(), 2,0,0),
        makePose(0.4, Eigen::Vector3d::UnitZ(), 3,0,0),
        makePose(0.5, Eigen::Vector3d::UnitY(), 4,0,0),
        makePose(0.6, Eigen::Vector3d::UnitX(), 5,0,0)
    };

    const std::vector<RelativePoseMeasurement3> measurements = {
        // Translation component {0,1,2}.
        makeMeasurement(0, 1, 0.1, Eigen::Vector3d::UnitZ(),
                        {1,0,0}, 1.0, 1.0),
        makeMeasurement(1, 2, 0.1, Eigen::Vector3d::UnitY(),
                        {1,0,0}, 1.0, 2.0),

        // Translation component {3,4}.
        makeMeasurement(3, 4, 0.1, Eigen::Vector3d::UnitX(),
                        {1,0,0}, 1.0, 3.0),

        // Rotation-only edge must not join translation components.
        makeMeasurement(2, 3, 0.1, Eigen::Vector3d::UnitZ(),
                        {1,0,0}, 1.0, 0.0)
    };

    const auto graph = assemble(poses, measurements);

    const auto factorization =
        cora_symforce::factorizeSparserSE3Translations(
            graph, measurements);

    expect(factorization.num_components == 3,
           "Expected three translation components.");

    expect(factorization.num_free_translation_poses == 3,
           "Expected three free translation poses.");

    const std::vector<int> expected_anchors = {0,0,0,3,3,5};

    expect(factorization.anchor_by_pose == expected_anchors,
           "Disconnected component anchors are incorrect.");

    expect(factorization.C.rows() == 48 &&
           factorization.C.cols() == 9,
           "Disconnected graph C dimensions are incorrect.");

    expect(factorization.R.rows() == 9 &&
           factorization.R.cols() == 18,
           "Disconnected graph R dimensions are incorrect.");

    verifyTranslationCoordinateMap(factorization, poses);
    verifyFullColumnRank(factorization);
    verifyCholeskySolve(factorization);

    std::cout << "[PASS] Disconnected graph and isolated pose\n"
              << "       Components: " << factorization.num_components
              << "\n       Anchors: 0, 3, 5\n\n";
}

void testNoTranslationConstraints() {
    const std::vector<Pose3State> poses = {
        makePose(0.1, Eigen::Vector3d::UnitZ(), 0,0,0),
        makePose(0.2, Eigen::Vector3d::UnitY(), 1,0,0),
        makePose(0.3, Eigen::Vector3d::UnitX(), 2,0,0)
    };

    const std::vector<RelativePoseMeasurement3> measurements = {
        makeMeasurement(0, 1, 0.1, Eigen::Vector3d::UnitZ(),
                        {1,0,0}, 1.0, 0.0)
    };

    const auto graph = assemble(poses, measurements);

    const auto factorization =
        cora_symforce::factorizeSparserSE3Translations(
            graph, measurements);

    expect(factorization.num_components == 3,
           "Every pose should be isolated.");

    expect(factorization.num_free_translation_poses == 0,
           "No free translation poses should remain.");

    expect(factorization.C.rows() == 12 &&
           factorization.C.cols() == 0,
           "C should have zero columns.");

    expect(factorization.R.rows() == 0 &&
           factorization.R.cols() == 9,
           "R should have zero rows.");

    expect(factorization.G.rows() == 0 &&
           factorization.G.cols() == 0,
           "G should be empty.");

    expect(!factorization.cholesky_computed,
           "Cholesky should be skipped for empty G.");

    expect(factorization.factorization_relative_error == 0.0,
           "Empty Af should reconstruct exactly.");

    expect(
        cora_symforce::packSparserSE3RelativeTranslations(
            factorization, poses).size() == 0,
        "Reduced translation vector should be empty.");

    std::cout << "[PASS] No translation constraints\n\n";
}

void testInvalidWeightRejected() {
    const std::vector<Pose3State> poses = {
        makePose(0.1, Eigen::Vector3d::UnitZ(), 0,0,0),
        makePose(0.2, Eigen::Vector3d::UnitY(), 1,0,0)
    };

    const auto valid = makeMeasurement(
        0, 1, 0.1, Eigen::Vector3d::UnitZ(),
        {1,0,0}, 1.0, 1.0);

    const auto graph = assemble(poses, {valid});

    auto invalid = valid;
    invalid.tau = -1.0;

    bool threw = false;

    try {
        (void)cora_symforce::factorizeSparserSE3Translations(
            graph, {invalid});
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    expect(threw, "Negative tau should be rejected.");

    std::cout << "[PASS] Invalid translation weight validation\n\n";
}

void testInvalidPoseIndexRejected() {
    const std::vector<Pose3State> poses = {
        makePose(0.1, Eigen::Vector3d::UnitZ(), 0,0,0),
        makePose(0.2, Eigen::Vector3d::UnitY(), 1,0,0)
    };

    const auto valid = makeMeasurement(
        0, 1, 0.1, Eigen::Vector3d::UnitZ(),
        {1,0,0}, 1.0, 1.0);

    const auto graph = assemble(poses, {valid});

    auto invalid = valid;
    invalid.j = 9;

    bool threw = false;

    try {
        (void)cora_symforce::factorizeSparserSE3Translations(
            graph, {invalid});
    } catch (const std::out_of_range&) {
        threw = true;
    }

    expect(threw, "Invalid pose index should be rejected.");

    std::cout << "[PASS] Invalid pose index validation\n\n";
}

}  // namespace

int main() {
    try {
        testConnectedGraph();
        testDisconnectedGraphAndIsolatedPose();
        testNoTranslationConstraints();
        testInvalidWeightRejected();
        testInvalidPoseIndexRejected();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(3) TRANSLATION TESTS PASSED\n"
            << "============================================\n";

        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "\nTEST FAILURE: "
                  << exception.what() << "\n";
        return 1;
    }
}
