#include "cora_symforce/sparser_varpro_se3_graph.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cora_symforce::Pose3State;
using cora_symforce::RelativePoseMeasurement3;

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

RelativePoseMeasurement3 makeEdge(
    std::size_t i,
    std::size_t j,
    const Eigen::Vector3d& axis,
    double angle,
    const Eigen::Vector3d& translation,
    double kappa,
    double tau) {

    RelativePoseMeasurement3 edge;
    edge.i = i;
    edge.j = j;
    edge.R = rotation(axis, angle);
    edge.t = translation;
    edge.kappa = kappa;
    edge.tau = tau;

    return edge;
}

void testAssemblyDimensions(
    const cora_symforce::SparserSE3GraphAssembly& assembly) {

    expect(
        assembly.Ac.rows() == 48 &&
        assembly.Ac.cols() == 36,
        "Ac dimensions should be 48 x 36.");

    expect(
        assembly.Af.rows() == 48 &&
        assembly.Af.cols() == 12,
        "Af dimensions should be 48 x 12.");

    expect(assembly.Ac.isCompressed(), "Ac should be compressed.");
    expect(assembly.Af.isCompressed(), "Af should be compressed.");

    expect(
        assembly.Ac.nonZeros() > 0 &&
        assembly.Af.nonZeros() > 0,
        "Sparse matrices should contain nonzero entries.");

    std::cout << "[PASS] Global sparse matrix dimensions\n";
}

void testPacking(
    const std::vector<Pose3State>& poses) {

    const Eigen::VectorXd Xc =
        cora_symforce::packSparserSE3GraphRotations(poses);

    const Eigen::VectorXd Xf =
        cora_symforce::packSparserSE3GraphTranslations(poses);

    expect(Xc.size() == 9 * static_cast<int>(poses.size()),
           "Rotation vector dimension is incorrect.");

    expect(Xf.size() == 3 * static_cast<int>(poses.size()),
           "Translation vector dimension is incorrect.");

    for (std::size_t i = 0; i < poses.size(); ++i) {
        expect(
            (Xc.segment<9>(9 * static_cast<int>(i)) -
             cora_symforce::packSparserSE3Rotation(poses[i].R)).norm()
                < 1e-14,
            "Rotation packing mismatch.");

        expect(
            (Xf.segment<3>(3 * static_cast<int>(i)) -
             poses[i].t).norm() < 1e-14,
            "Translation packing mismatch.");
    }

    std::cout << "[PASS] Global state packing\n";
}

void testGlobalResidualMatchesLocalResiduals(
    const std::vector<Pose3State>& poses,
    const std::vector<RelativePoseMeasurement3>& edges,
    const cora_symforce::SparserSE3GraphAssembly& assembly) {

    const Eigen::VectorXd global =
        cora_symforce::evaluateSparserSE3AmbientGraph(
            assembly, poses);

    Eigen::VectorXd direct(
        12 * static_cast<Eigen::Index>(edges.size()));

    for (std::size_t e = 0; e < edges.size(); ++e) {
        direct.segment<12>(12 * static_cast<Eigen::Index>(e)) =
            cora_symforce::evaluateSparserSE3DirectEdge(
                poses, edges[e]);
    }

    const double error = (global - direct).norm();

    std::cout << "       Global/direct residual error: "
              << error << "\n";

    expect(
        error < 1e-12 * std::max(1.0, direct.norm()),
        "Global sparse residual does not match direct edge residuals.");

    std::cout << "[PASS] Global residual matches direct edge residuals\n";
}

void testSelfEdgeDuplicateAccumulation() {
    const std::vector<Pose3State> poses = {
        makePose(
            Eigen::Vector3d(1.0, 2.0, 1.0),
            0.31, 1.0, -0.5, 0.3)
    };

    const std::vector<RelativePoseMeasurement3> edges = {
        makeEdge(
            0, 0,
            Eigen::Vector3d::UnitZ(),
            0.2,
            Eigen::Vector3d(0.4, -0.2, 0.1),
            1.5, 2.0)
    };

    const auto assembly =
        cora_symforce::assembleSparserSE3Graph(poses, edges);

    const Eigen::VectorXd global =
        cora_symforce::evaluateSparserSE3AmbientGraph(
            assembly, poses);

    const Eigen::VectorXd direct =
        cora_symforce::evaluateSparserSE3DirectEdge(
            poses, edges.front());

    expect(
        (global - direct).norm() < 1e-12,
        "Self-edge duplicate triplets were not accumulated correctly.");

    std::cout << "[PASS] Self-edge duplicate triplet accumulation\n";
}

void testInvalidPoseIndexRejected() {
    const std::vector<Pose3State> poses = {
        makePose(Eigen::Vector3d::UnitZ(), 0.1, 0.0, 0.0, 0.0)
    };

    const std::vector<RelativePoseMeasurement3> edges = {
        makeEdge(
            0, 4,
            Eigen::Vector3d::UnitY(),
            0.2,
            Eigen::Vector3d(0.5, 0.1, 0.0),
            1.0, 1.0)
    };

    bool threw = false;

    try {
        (void)cora_symforce::assembleSparserSE3Graph(
            poses, edges);
    } catch (const std::out_of_range&) {
        threw = true;
    }

    expect(threw, "Invalid edge pose index should be rejected.");

    std::cout << "[PASS] Invalid graph pose index validation\n";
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
                0.48, 3.1, -1.2, 1.4),

            makePose(
                Eigen::Vector3d(2.0, 1.0, -1.0),
                -0.13, -0.5, 1.7, 0.8)
        };

        const std::vector<RelativePoseMeasurement3> edges = {
            makeEdge(
                0, 1,
                Eigen::Vector3d(1.0, 2.0, -1.0),
                0.12, Eigen::Vector3d(0.8, 0.15, -0.3),
                2.5, 4.0),

            makeEdge(
                1, 2,
                Eigen::Vector3d(-1.0, 1.0, 2.0),
                -0.17, Eigen::Vector3d(1.1, -0.3, 0.5),
                0.7, 3.2),

            makeEdge(
                0, 2,
                Eigen::Vector3d::UnitY(),
                0.25, Eigen::Vector3d(0.4, 0.2, -0.1),
                2.0, 0.0),

            makeEdge(
                2, 3,
                Eigen::Vector3d::UnitX(),
                -0.1, Eigen::Vector3d(0.6, -0.2, 0.3),
                0.0, 5.0)
        };

        const auto assembly =
            cora_symforce::assembleSparserSE3Graph(poses, edges);

        testAssemblyDimensions(assembly);
        testPacking(poses);
        testGlobalResidualMatchesLocalResiduals(
            poses, edges, assembly);

        testSelfEdgeDuplicateAccumulation();
        testInvalidPoseIndexRejected();

        std::cout
            << "============================================\n"
            << "ALL SPARSER SE(3) GRAPH TESTS PASSED\n"
            << "============================================\n";

        return 0;

    } catch (const std::exception& exception) {
        std::cerr << "\nTEST FAILURE: "
                  << exception.what() << "\n";
        return 1;
    }
}
