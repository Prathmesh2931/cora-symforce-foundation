#include "cora_symforce/sparser_varpro_se2_translation.hpp"

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cora_symforce::Pose2State;
using cora_symforce::RelativePoseMeasurement;
using cora_symforce::SparserSE2GraphAssembly;
using cora_symforce::SparserSE2TranslationFactorization;

Eigen::Matrix2d rotation(double theta) {
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    Eigen::Matrix2d R;
    R << c, -s,
         s,  c;

    return R;
}

Pose2State makePose(double theta, double tx, double ty) {
    Pose2State pose;
    pose.R = rotation(theta);
    pose.t << tx, ty;
    return pose;
}

RelativePoseMeasurement makeMeasurement(
    std::size_t i,
    std::size_t j,
    double angle,
    double tx,
    double ty,
    double kappa,
    double tau) {

    RelativePoseMeasurement measurement;
    measurement.i = i;
    measurement.j = j;
    measurement.R = rotation(angle);
    measurement.t << tx, ty;
    measurement.kappa = kappa;
    measurement.tau = tau;

    return measurement;
}

void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

SparserSE2GraphAssembly assemble(
    const std::vector<Pose2State>& poses,
    const std::vector<RelativePoseMeasurement>& measurements) {

    return cora_symforce::assembleSparserSE2Graph(
        poses, measurements);
}

void verifyTranslationCoordinateMap(
    const SparserSE2TranslationFactorization& factorization,
    const std::vector<Pose2State>& poses) {

    const Eigen::VectorXd Xf =
        cora_symforce::packSparserSE2Translations(poses);

    const Eigen::VectorXd reduced =
        factorization.R * Xf;

    for (int pose = 0; pose < factorization.num_poses; ++pose) {
        const int base =
            factorization.reduced_col_by_pose[
                static_cast<std::size_t>(pose)];

        if (base < 0) {
            continue;
        }

        const int anchor =
            factorization.anchor_by_pose[
                static_cast<std::size_t>(pose)];

        const Eigen::Vector2d expected =
            poses[static_cast<std::size_t>(pose)].t -
            poses[static_cast<std::size_t>(anchor)].t;

        const Eigen::Vector2d actual =
            reduced.segment<2>(base);

        expect(
            (actual - expected).norm() < 1e-12,
            "Reduced translation is not pose minus component anchor.");
    }
}

void verifyFullColumnRank(
    const SparserSE2TranslationFactorization& factorization) {

    if (factorization.C.cols() == 0) {
        return;
    }

    const Eigen::MatrixXd dense_C =
        Eigen::MatrixXd(factorization.C);

    const Eigen::FullPivLU<Eigen::MatrixXd> lu(dense_C);

    expect(
        lu.rank() == factorization.C.cols(),
        "C is not full column rank.");
}

void testConnectedGraph() {
    const std::vector<Pose2State> poses = {
        makePose( 0.10,  0.0,  0.0),
        makePose( 0.32,  1.1, -0.2),
        makePose(-0.15,  2.0,  0.4),
        makePose( 0.48,  2.7,  1.0),
        makePose(-0.30,  3.5, -0.7)
    };

    const std::vector<RelativePoseMeasurement> measurements = {
        makeMeasurement(0, 1,  0.12,  0.9,  0.1, 2.5, 4.0),
        makeMeasurement(1, 2, -0.17,  0.8, -0.3, 0.7, 3.2),
        makeMeasurement(2, 3,  0.21,  1.0,  0.4, 1.2, 0.8),
        makeMeasurement(3, 4, -0.25,  0.7, -0.5, 3.0, 2.0),
        makeMeasurement(0, 4,  0.05,  3.0,  0.2, 0.5, 1.5),
        makeMeasurement(1, 3,  0.14,  1.6,  0.9, 1.7, 0.9)
    };

    const auto graph = assemble(poses, measurements);

    const auto factorization =
        cora_symforce::factorizeSparserSE2Translations(
            graph, measurements);

    expect(factorization.num_components == 1,
           "Connected graph should have one component.");

    expect(factorization.num_free_translation_poses == 4,
           "Connected graph should have n-1 free translation poses.");

    expect(factorization.C.rows() == graph.Af.rows() &&
           factorization.C.cols() == 8,
           "Connected graph C dimensions are incorrect.");

    expect(factorization.R.rows() == 8 &&
           factorization.R.cols() == 10,
           "Connected graph R dimensions are incorrect.");

    expect(factorization.G.rows() == 8 &&
           factorization.G.cols() == 8,
           "Connected graph G dimensions are incorrect.");

    expect(factorization.cholesky_computed,
           "Cholesky should be computed for nonempty G.");

    expect(factorization.factorization_relative_error < 1e-12,
           "Af = C*R reconstruction failed.");

    expect(factorization.cholesky_relative_error < 1e-12,
           "G = L*L^T reconstruction failed.");

    for (int pose = 0; pose < 5; ++pose) {
        expect(factorization.anchor_by_pose[
                   static_cast<std::size_t>(pose)] == 0,
               "Pose 0 should anchor the connected component.");
    }

    verifyTranslationCoordinateMap(factorization, poses);
    verifyFullColumnRank(factorization);

    std::cout << "[PASS] Connected graph factorization\n"
              << "       Components: "
              << factorization.num_components << "\n"
              << "       Free poses: "
              << factorization.num_free_translation_poses << "\n"
              << "       C: "
              << factorization.C.rows() << " x "
              << factorization.C.cols() << "\n"
              << "       R: "
              << factorization.R.rows() << " x "
              << factorization.R.cols() << "\n"
              << "       G: "
              << factorization.G.rows() << " x "
              << factorization.G.cols() << "\n"
              << "       Af = C*R relative error: "
              << factorization.factorization_relative_error << "\n"
              << "       G = L*L^T relative error: "
              << factorization.cholesky_relative_error << "\n\n";
}

void testDisconnectedGraphAndIsolatedPose() {
    const std::vector<Pose2State> poses = {
        makePose(0.1, 0.0, 0.0),
        makePose(0.2, 1.0, 0.2),
        makePose(0.3, 2.0, 0.4),
        makePose(0.4, 3.0, 0.6),
        makePose(0.5, 4.0, 0.8),
        makePose(0.6, 5.0, 1.0)
    };

    const std::vector<RelativePoseMeasurement> measurements = {
        // Translation component {0,1,2}.
        makeMeasurement(0, 1, 0.1, 1.0, 0.0, 1.0, 1.0),
        makeMeasurement(1, 2, 0.1, 1.0, 0.0, 1.0, 2.0),

        // Translation component {3,4}.
        makeMeasurement(3, 4, 0.1, 1.0, 0.0, 1.0, 3.0),

        // Rotation-only edge must NOT join translation components.
        makeMeasurement(2, 3, 0.1, 1.0, 0.0, 1.0, 0.0)
    };

    const auto graph = assemble(poses, measurements);

    const auto factorization =
        cora_symforce::factorizeSparserSE2Translations(
            graph, measurements);

    expect(factorization.num_components == 3,
           "Expected three translation-connected components.");

    expect(factorization.num_free_translation_poses == 3,
           "Expected three non-anchor poses.");

    const std::vector<int> expected_anchors = {
        0, 0, 0, 3, 3, 5
    };

    expect(factorization.anchor_by_pose == expected_anchors,
           "Disconnected component anchors are incorrect.");

    expect(factorization.C.cols() == 6,
           "Disconnected graph C should have six columns.");

    expect(factorization.R.rows() == 6 &&
           factorization.R.cols() == 12,
           "Disconnected graph R dimensions are incorrect.");

    expect(factorization.cholesky_computed,
           "Disconnected nonempty G should be factorized.");

    verifyTranslationCoordinateMap(factorization, poses);
    verifyFullColumnRank(factorization);

    std::cout << "[PASS] Disconnected graph and isolated pose\n"
              << "       Components: "
              << factorization.num_components << "\n"
              << "       Anchors: 0, 3, 5\n"
              << "       Free poses: "
              << factorization.num_free_translation_poses << "\n"
              << "       Af = C*R relative error: "
              << factorization.factorization_relative_error << "\n"
              << "       G = L*L^T relative error: "
              << factorization.cholesky_relative_error << "\n\n";
}

void testNoTranslationConstraints() {
    const std::vector<Pose2State> poses = {
        makePose(0.1, 0.0, 0.0),
        makePose(0.2, 1.0, 0.0),
        makePose(0.3, 2.0, 0.0)
    };

    const std::vector<RelativePoseMeasurement> measurements = {
        // Rotation constraint only.
        makeMeasurement(0, 1, 0.1, 1.0, 0.0, 1.0, 0.0)
    };

    const auto graph = assemble(poses, measurements);

    const auto factorization =
        cora_symforce::factorizeSparserSE2Translations(
            graph, measurements);

    expect(factorization.num_components == 3,
           "With no translation constraints, each pose is isolated.");

    expect(factorization.num_free_translation_poses == 0,
           "No translation variables should remain after anchoring isolated poses.");

    expect(factorization.C.rows() == 6 &&
           factorization.C.cols() == 0,
           "C should have zero columns.");

    expect(factorization.R.rows() == 0 &&
           factorization.R.cols() == 6,
           "R should have zero rows.");

    expect(factorization.G.rows() == 0 &&
           factorization.G.cols() == 0,
           "G should be empty.");

    expect(!factorization.cholesky_computed,
           "Cholesky should be skipped for empty G.");

    expect(factorization.factorization_relative_error == 0.0,
           "Zero translation matrix should reconstruct exactly.");

    std::cout << "[PASS] No translation constraints\n\n";
}

void testInvalidWeightRejected() {
    const std::vector<Pose2State> poses = {
        makePose(0.1, 0.0, 0.0),
        makePose(0.2, 1.0, 0.0)
    };

    const std::vector<RelativePoseMeasurement> measurements = {
        makeMeasurement(0, 1, 0.1, 1.0, 0.0, 1.0, -1.0)
    };

    const auto graph = assemble(
        poses,
        std::vector<RelativePoseMeasurement>{
            makeMeasurement(0, 1, 0.1, 1.0, 0.0, 1.0, 1.0)
        });

    bool threw = false;

    try {
        (void)cora_symforce::factorizeSparserSE2Translations(
            graph, measurements);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    expect(threw, "Negative tau should be rejected.");

    std::cout << "[PASS] Invalid translation weight validation\n\n";
}

}  // namespace

int main() {
    try {
        testConnectedGraph();
        testDisconnectedGraphAndIsolatedPose();
        testNoTranslationConstraints();
        testInvalidWeightRejected();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(2) TRANSLATION TESTS PASSED\n"
            << "============================================\n";

        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "\nTEST FAILURE: "
                  << exception.what() << "\n";
        return 1;
    }
}
