#include "cora_symforce/sparser_varpro_se3_coefficients.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cora_symforce::Pose3State;
using cora_symforce::RelativePoseMeasurement3;

void expect(
    bool condition,
    const std::string& message) {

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
    const Eigen::Vector3d& axis,
    double angle,
    double x,
    double y,
    double z) {

    Pose3State pose;

    pose.R = rotation(axis, angle);
    pose.t << x, y, z;

    return pose;
}

RelativePoseMeasurement3 makeMeasurement(
    std::size_t i,
    std::size_t j,
    const Eigen::Vector3d& axis,
    double angle,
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

void runParityCase(
    const std::string& name,
    const std::vector<Pose3State>& poses,
    const RelativePoseMeasurement3& measurement) {

    const auto check =
        cora_symforce::checkSparserSE3Edge(poses, measurement);

    std::cout << "[CASE] " << name << "\n";
    std::cout << "       Absolute error: "
              << check.absolute_error << "\n";
    std::cout << "       Relative error: "
              << check.relative_error << "\n";

    expect(
        check.passed,
        name + ": direct residual differs from coefficient residual.");

    std::cout << "[PASS] " << name << "\n\n";
}

void testDimensionsAndFiniteness() {
    const auto measurement = makeMeasurement(
        0, 1,
        Eigen::Vector3d(1.0, 2.0, -1.0),
        0.31,
        Eigen::Vector3d(0.8, -0.2, 0.45),
        2.5, 4.0);

    const auto blocks =
        cora_symforce::buildSparserSE3EdgeBlocks(measurement);

    expect(
        blocks.Ac.rows() == 12 && blocks.Ac.cols() == 18,
        "Ac must have dimensions 12 x 18.");

    expect(
        blocks.Af.rows() == 12 && blocks.Af.cols() == 6,
        "Af must have dimensions 12 x 6.");

    expect(blocks.Ac.allFinite(), "Ac contains non-finite entries.");
    expect(blocks.Af.allFinite(), "Af contains non-finite entries.");

    std::cout << "[PASS] Edge dimensions and finiteness\n\n";
}

void testRotationPacking() {
    Eigen::Matrix3d R;
    R << 1.0, 2.0, 3.0,
         4.0, 5.0, 6.0,
         7.0, 8.0, 9.0;

    const auto packed =
        cora_symforce::packSparserSE3Rotation(R);

    Eigen::Matrix<double, 9, 1> expected;
    expected << 1.0, 4.0, 7.0,
                2.0, 5.0, 8.0,
                3.0, 6.0, 9.0;

    expect(
        (packed - expected).norm() == 0.0,
        "Rotation packing must use column-major ordering.");

    std::cout << "[PASS] Column-major rotation packing\n\n";
}

void testInvalidWeightRejected() {
    auto measurement = makeMeasurement(
        0, 1,
        Eigen::Vector3d::UnitZ(),
        0.1,
        Eigen::Vector3d(1.0, 0.2, -0.1),
        1.0, 2.0);

    measurement.kappa = -1.0;

    bool threw = false;

    try {
        (void)cora_symforce::buildSparserSE3EdgeBlocks(measurement);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    expect(threw, "Negative rotation weight should be rejected.");

    std::cout << "[PASS] Negative weight validation\n\n";
}

void testInvalidPoseIndexRejected() {
    const std::vector<Pose3State> poses = {
        makePose(Eigen::Vector3d::UnitZ(), 0.1, 0.0, 0.0, 0.0)
    };

    const auto measurement = makeMeasurement(
        0, 4,
        Eigen::Vector3d::UnitY(),
        0.2,
        Eigen::Vector3d(0.5, 0.1, 0.0),
        1.0, 1.0);

    bool threw = false;

    try {
        (void)cora_symforce::evaluateSparserSE3AmbientEdge(
            poses, measurement);
    } catch (const std::out_of_range&) {
        threw = true;
    }

    expect(threw, "Invalid pose index should be rejected.");

    std::cout << "[PASS] Invalid pose index validation\n\n";
}

void testNonFiniteMeasurementRejected() {
    auto measurement = makeMeasurement(
        0, 1,
        Eigen::Vector3d::UnitZ(),
        0.1,
        Eigen::Vector3d(0.5, 0.1, 0.0),
        1.0, 1.0);

    measurement.t(1) =
        std::numeric_limits<double>::quiet_NaN();

    bool threw = false;

    try {
        (void)cora_symforce::buildSparserSE3EdgeBlocks(measurement);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    expect(threw, "Non-finite measurement should be rejected.");

    std::cout << "[PASS] Non-finite measurement validation\n\n";
}

}  // namespace

int main() {
    try {
        const std::vector<Pose3State> poses = {
            makePose(
                Eigen::Vector3d(1.0, 2.0, 1.0),
                0.35, 1.2, -0.4, 0.7),

            makePose(
                Eigen::Vector3d(-1.0, 1.0, 2.0),
                -0.24, 2.0, 0.7, -0.2),

            makePose(
                Eigen::Vector3d(1.0, -2.0, 1.0),
                0.48, 3.1, -1.2, 1.4)
        };

        testDimensionsAndFiniteness();
        testRotationPacking();

        runParityCase(
            "General weighted edge 0 -> 1",
            poses,
            makeMeasurement(
                0, 1,
                Eigen::Vector3d(1.0, 2.0, -1.0),
                0.12,
                Eigen::Vector3d(0.8, 0.15, -0.3),
                2.5, 4.0));

        runParityCase(
            "General weighted edge 1 -> 2",
            poses,
            makeMeasurement(
                1, 2,
                Eigen::Vector3d(-1.0, 1.0, 2.0),
                -0.17,
                Eigen::Vector3d(1.1, -0.3, 0.5),
                0.7, 3.2));

        runParityCase(
            "Rotation-only edge",
            poses,
            makeMeasurement(
                0, 2,
                Eigen::Vector3d::UnitY(),
                0.25,
                Eigen::Vector3d(0.4, 0.2, -0.1),
                2.0, 0.0));

        runParityCase(
            "Translation-only edge",
            poses,
            makeMeasurement(
                0, 1,
                Eigen::Vector3d::UnitZ(),
                -0.1,
                Eigen::Vector3d(0.6, -0.2, 0.3),
                0.0, 5.0));

        runParityCase(
            "Zero-weight edge",
            poses,
            makeMeasurement(
                1, 2,
                Eigen::Vector3d::UnitX(),
                0.3,
                Eigen::Vector3d(0.9, 0.1, -0.4),
                0.0, 0.0));

        testInvalidWeightRejected();
        testInvalidPoseIndexRejected();
        testNonFiniteMeasurementRejected();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(3) COEFFICIENT TESTS PASSED\n"
            << "============================================\n";

        return 0;

    } catch (const std::exception& exception) {
        std::cerr << "\nTEST FAILURE: "
                  << exception.what() << "\n";
        return 1;
    }
}
