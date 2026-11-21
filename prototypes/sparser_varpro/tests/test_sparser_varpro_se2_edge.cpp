#include "cora_symforce/sparser_varpro_se2_edge.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cora_symforce::Pose2State;
using cora_symforce::RelativePoseMeasurement;

Eigen::Matrix2d rotation(double theta) {
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    Eigen::Matrix2d R;
    R << c, -s,
         s,  c;

    return R;
}

Pose2State makePose(
    double theta,
    double tx,
    double ty) {

    Pose2State pose;
    pose.R = rotation(theta);
    pose.t << tx, ty;

    return pose;
}

RelativePoseMeasurement makeMeasurement(
    std::size_t i,
    std::size_t j,
    double measured_angle,
    double tx,
    double ty,
    double kappa,
    double tau) {

    RelativePoseMeasurement measurement;

    measurement.i = i;
    measurement.j = j;
    measurement.R = rotation(measured_angle);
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

void runParityCase(
    const std::string& name,
    const std::vector<Pose2State>& poses,
    const RelativePoseMeasurement& measurement) {

    const auto check =
        cora_symforce::checkSparserSE2Edge(poses, measurement);

    std::cout << "[CASE] " << name << "\n";
    std::cout << "       Absolute error: "
              << check.absolute_error << "\n";
    std::cout << "       Relative error: "
              << check.relative_error << "\n";

    expect(check.passed, name + ": ambient residual does not match SymForce.");

    std::cout << "[PASS] " << name << "\n\n";
}

void testEdgeMatrixDimensionsAndFiniteness() {
    const auto measurement =
        makeMeasurement(0, 1, 0.12, 0.8, 0.15, 2.5, 4.0);

    const auto blocks =
        cora_symforce::buildSparserSE2EdgeBlocks(measurement);

    expect(blocks.Ac.rows() == 6 && blocks.Ac.cols() == 8,
           "Ac dimensions must be 6 x 8.");

    expect(blocks.Af.rows() == 6 && blocks.Af.cols() == 4,
           "Af dimensions must be 6 x 4.");

    expect(blocks.Ac.allFinite(),
           "Ac contains non-finite coefficients.");

    expect(blocks.Af.allFinite(),
           "Af contains non-finite coefficients.");

    std::cout << "[PASS] Edge matrix dimensions and finiteness\n\n";
}

void testInvalidWeightRejected() {
    auto measurement =
        makeMeasurement(0, 1, 0.12, 0.8, 0.15, 2.5, 4.0);

    measurement.kappa = -1.0;

    bool threw = false;

    try {
        (void)cora_symforce::buildSparserSE2EdgeBlocks(measurement);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    expect(threw, "Negative measurement weight should be rejected.");

    std::cout << "[PASS] Negative weight validation\n\n";
}

void testInvalidPoseIndexRejected() {
    const std::vector<Pose2State> poses = {
        makePose(0.1, 0.0, 0.0),
        makePose(0.2, 1.0, 0.0)
    };

    const auto measurement =
        makeMeasurement(0, 5, 0.12, 0.8, 0.15, 2.5, 4.0);

    bool threw = false;

    try {
        (void)cora_symforce::evaluateSparserSE2AmbientEdge(
            poses, measurement);
    } catch (const std::out_of_range&) {
        threw = true;
    }

    expect(threw, "Invalid pose index should be rejected.");

    std::cout << "[PASS] Invalid pose index validation\n\n";
}

}  // namespace

int main() {
    try {
        const std::vector<Pose2State> poses = {
            makePose(0.35, 1.2, -0.4),
            makePose(-0.20, 2.0, 0.7),
            makePose(0.48, 3.1, -1.2)
        };

        testEdgeMatrixDimensionsAndFiniteness();

        runParityCase(
            "General weighted edge 0 -> 1",
            poses,
            makeMeasurement(0, 1, 0.12, 0.8, 0.15, 2.5, 4.0));

        runParityCase(
            "General weighted edge 1 -> 2",
            poses,
            makeMeasurement(1, 2, -0.17, 1.1, -0.3, 0.7, 3.2));

        runParityCase(
            "Rotation-only edge",
            poses,
            makeMeasurement(0, 2, 0.25, 0.4, 0.2, 2.0, 0.0));

        runParityCase(
            "Translation-only edge",
            poses,
            makeMeasurement(0, 1, -0.1, 0.6, -0.2, 0.0, 5.0));

        runParityCase(
            "Zero-weight edge",
            poses,
            makeMeasurement(1, 2, 0.3, 0.9, 0.1, 0.0, 0.0));

        testInvalidWeightRejected();
        testInvalidPoseIndexRejected();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(2) EDGE TESTS PASSED\n"
            << "============================================\n";

        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "\nTEST FAILURE: "
                  << exception.what() << "\n";
        return 1;
    }
}
