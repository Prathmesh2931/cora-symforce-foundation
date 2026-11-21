#include "cora_symforce/sparser_varpro_se2_graph.hpp"
#include "cora_symforce/sparser_varpro_se2_edge.hpp"

#include <algorithm>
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

Eigen::VectorXd buildStackedSymForceReference(
    const std::vector<Pose2State>& poses,
    const std::vector<RelativePoseMeasurement>& measurements) {

    Eigen::VectorXd reference(
        6 * static_cast<Eigen::Index>(measurements.size()));

    for (std::size_t edge = 0;
         edge < measurements.size();
         ++edge) {

        const auto check =
            cora_symforce::checkSparserSE2Edge(
                poses, measurements[edge]);

        expect(check.passed,
               "Individual edge does not match SymForce.");

        reference.segment<6>(
            6 * static_cast<Eigen::Index>(edge)) =
                check.symforce_residual;
    }

    return reference;
}

void testGlobalDimensionsAndResidualParity() {

    const std::vector<Pose2State> poses = {
        makePose( 0.10,  0.0,  0.0),
        makePose( 0.32,  1.1, -0.2),
        makePose(-0.15,  2.0,  0.4),
        makePose( 0.48,  2.7,  1.0),
        makePose(-0.30,  3.5, -0.7)
    };

    // Multiple edges share poses.
    // This tests local-to-global column mapping.
    const std::vector<RelativePoseMeasurement> measurements = {
        makeMeasurement(0, 1,  0.12,  0.9,  0.1, 2.5, 4.0),
        makeMeasurement(1, 2, -0.17,  0.8, -0.3, 0.7, 3.2),
        makeMeasurement(2, 3,  0.21,  1.0,  0.4, 1.2, 0.8),
        makeMeasurement(3, 4, -0.25,  0.7, -0.5, 3.0, 2.0),
        makeMeasurement(0, 2,  0.05,  1.8,  0.2, 0.5, 1.5),
        makeMeasurement(4, 1,  0.31, -2.0,  0.8, 1.7, 0.9),
        makeMeasurement(2, 0, -0.09, -1.7, -0.1, 2.1, 1.1),
        makeMeasurement(1, 3,  0.14,  1.6,  0.9, 0.0, 2.3)
    };

    const auto assembly =
        cora_symforce::assembleSparserSE2Graph(
            poses, measurements);

    const int n = static_cast<int>(poses.size());
    const int m = static_cast<int>(measurements.size());

    expect(assembly.Ac.rows() == 6 * m,
           "Ac has incorrect row dimension.");

    expect(assembly.Ac.cols() == 4 * n,
           "Ac has incorrect column dimension.");

    expect(assembly.Af.rows() == 6 * m,
           "Af has incorrect row dimension.");

    expect(assembly.Af.cols() == 2 * n,
           "Af has incorrect column dimension.");

    expect(assembly.Ac.isCompressed(),
           "Ac should be compressed.");

    expect(assembly.Af.isCompressed(),
           "Af should be compressed.");

    const Eigen::VectorXd predicted =
        cora_symforce::evaluateSparserSE2AmbientGraph(
            assembly, poses);

    const Eigen::VectorXd reference =
        buildStackedSymForceReference(
            poses, measurements);

    const double absolute_error =
        (predicted - reference).norm();

    const double relative_error =
        absolute_error / std::max(1.0, reference.norm());

    std::cout << "Global Ac dimensions: "
              << assembly.Ac.rows() << " x "
              << assembly.Ac.cols() << "\n";

    std::cout << "Global Af dimensions: "
              << assembly.Af.rows() << " x "
              << assembly.Af.cols() << "\n";

    std::cout << "Ac nonzeros: "
              << assembly.Ac.nonZeros() << "\n";

    std::cout << "Af nonzeros: "
              << assembly.Af.nonZeros() << "\n";

    std::cout << "Reference residual norm: "
              << reference.norm() << "\n";

    std::cout << "Absolute residual difference: "
              << absolute_error << "\n";

    std::cout << "Relative residual difference: "
              << relative_error << "\n";

    expect(relative_error < 1e-12,
           "Global ambient residual does not match stacked SymForce residual.");

    std::cout << "[PASS] Global graph residual equivalence\n\n";
}

void testEmptyMeasurementGraph() {

    const std::vector<Pose2State> poses = {
        makePose(0.1, 0.0, 0.0),
        makePose(0.2, 1.0, 0.0),
        makePose(0.3, 2.0, 0.0)
    };

    const std::vector<RelativePoseMeasurement> measurements;

    const auto assembly =
        cora_symforce::assembleSparserSE2Graph(
            poses, measurements);

    expect(assembly.Ac.rows() == 0 &&
           assembly.Ac.cols() == 12,
           "Empty graph Ac dimensions are incorrect.");

    expect(assembly.Af.rows() == 0 &&
           assembly.Af.cols() == 6,
           "Empty graph Af dimensions are incorrect.");

    const Eigen::VectorXd residual =
        cora_symforce::evaluateSparserSE2AmbientGraph(
            assembly, poses);

    expect(residual.size() == 0,
           "Empty graph should produce an empty residual.");

    std::cout << "[PASS] Empty measurement graph\n\n";
}

void testInvalidMeasurementIndexRejected() {

    const std::vector<Pose2State> poses = {
        makePose(0.1, 0.0, 0.0),
        makePose(0.2, 1.0, 0.0)
    };

    auto measurements = std::vector<RelativePoseMeasurement>{
        makeMeasurement(0, 5, 0.1, 1.0, 0.0, 1.0, 1.0)
    };

    bool threw = false;

    try {
        (void)cora_symforce::assembleSparserSE2Graph(
            poses, measurements);
    } catch (const std::out_of_range&) {
        threw = true;
    }

    expect(threw,
           "Invalid graph measurement index should be rejected.");

    std::cout << "[PASS] Invalid graph measurement index validation\n\n";
}

void testNegativeWeightRejected() {

    const std::vector<Pose2State> poses = {
        makePose(0.1, 0.0, 0.0),
        makePose(0.2, 1.0, 0.0)
    };

    auto measurements = std::vector<RelativePoseMeasurement>{
        makeMeasurement(0, 1, 0.1, 1.0, 0.0, 1.0, -1.0)
    };

    bool threw = false;

    try {
        (void)cora_symforce::assembleSparserSE2Graph(
            poses, measurements);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    expect(threw,
           "Negative graph measurement weight should be rejected.");

    std::cout << "[PASS] Negative graph weight validation\n\n";
}

}  // namespace

int main() {
    try {
        testGlobalDimensionsAndResidualParity();
        testEmptyMeasurementGraph();
        testInvalidMeasurementIndexRejected();
        testNegativeWeightRejected();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(2) GRAPH TESTS PASSED\n"
            << "============================================\n";

        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "\nTEST FAILURE: "
                  << exception.what() << "\n";
        return 1;
    }
}
