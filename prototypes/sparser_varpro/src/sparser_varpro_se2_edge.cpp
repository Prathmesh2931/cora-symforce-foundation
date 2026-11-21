#include "cora_symforce/sparser_varpro_se2_edge.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "edge_residual.h"

namespace cora_symforce {
namespace {

double rotationAngle(const Eigen::Matrix2d& R) {
    return std::atan2(R(1, 0), R(0, 0));
}

void validateMeasurement(
    const RelativePoseMeasurement& measurement) {

    if (!measurement.R.allFinite() ||
        !measurement.t.allFinite()) {
        throw std::invalid_argument(
            "SPARSER edge: measurement contains non-finite values.");
    }

    if (!std::isfinite(measurement.kappa) ||
        !std::isfinite(measurement.tau) ||
        measurement.kappa < 0.0 ||
        measurement.tau < 0.0) {
        throw std::invalid_argument(
            "SPARSER edge: weights must be finite and non-negative.");
    }
}

void validatePose(const Pose2State& pose) {
    if (!pose.R.allFinite() || !pose.t.allFinite()) {
        throw std::invalid_argument(
            "SPARSER edge: pose contains non-finite values.");
    }
}

/**
 * Column-major vectorization.
 *
 * [R00, R10, R01, R11]^T
 */
Eigen::Vector4d packRotation(const Eigen::Matrix2d& R) {
    Eigen::Vector4d result;

    result << R(0, 0),
              R(1, 0),
              R(0, 1),
              R(1, 1);

    return result;
}

/**
 * Build K such that:
 *
 *   vec(R * Z) = K * vec(R)
 *
 * K = Z^T kron I_2.
 */
Eigen::Matrix4d rotationProductCoefficient(
    const Eigen::Matrix2d& Z) {

    Eigen::Matrix4d K = Eigen::Matrix4d::Zero();

    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            for (int k = 0; k < 2; ++k) {
                K(2 * j + i, 2 * k + i) = Z(k, j);
            }
        }
    }

    return K;
}

/**
 * Build B such that:
 *
 *   R * t = B * vec(R)
 *
 * for column-major vec(R).
 */
Eigen::Matrix<double, 2, 4> translationRotationCoefficient(
    const Eigen::Vector2d& t) {

    const double u = t(0);
    const double v = t(1);

    Eigen::Matrix<double, 2, 4> B;

    B << u, 0.0, v, 0.0,
         0.0, u, 0.0, v;

    return B;
}

/**
 * Match the rotation convention of the existing generated
 * SymForce residual, which receives theta rather than R.
 *
 * For valid SO(2) states, this reconstructs the same rotation
 * represented by pose.R.
 */
Eigen::Matrix2d rotationFromPose(
    const Eigen::Matrix2d& R) {

    const double theta = rotationAngle(R);
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    Eigen::Matrix2d result;
    result << c, -s,
              s,  c;

    return result;
}

void validateEdgePoseIndices(
    const std::vector<Pose2State>& poses,
    const RelativePoseMeasurement& measurement) {

    if (measurement.i >= poses.size() ||
        measurement.j >= poses.size()) {
        throw std::out_of_range(
            "SPARSER edge: measurement references an invalid pose index.");
    }

    validatePose(poses[measurement.i]);
    validatePose(poses[measurement.j]);
}

/**
 * Reference residual from the actual generated SymForce kernel.
 */
SparserSE2EdgeResidual evaluateSymForceResidual(
    const std::vector<Pose2State>& poses,
    const RelativePoseMeasurement& measurement) {

    validateMeasurement(measurement);
    validateEdgePoseIndices(poses, measurement);

    const Pose2State& pose_i = poses[measurement.i];
    const Pose2State& pose_j = poses[measurement.j];

    const double theta_i = rotationAngle(pose_i.R);
    const double theta_j = rotationAngle(pose_j.R);

    return cora_symforce_generated::EdgeResidual<double>(
        theta_i,
        pose_i.t,
        theta_j,
        pose_j.t,
        measurement.R,
        measurement.t,
        measurement.kappa,
        measurement.tau);
}

}  // namespace

SparserSE2EdgeBlocks buildSparserSE2EdgeBlocks(
    const RelativePoseMeasurement& measurement) {

    validateMeasurement(measurement);

    SparserSE2EdgeBlocks result;

    result.Ac.setZero();
    result.Af.setZero();

    const Eigen::Matrix4d K =
        rotationProductCoefficient(measurement.R);

    const Eigen::Matrix<double, 2, 4> B =
        translationRotationCoefficient(measurement.t);

    const double sqrt_kappa = std::sqrt(measurement.kappa);
    const double sqrt_tau = std::sqrt(measurement.tau);

    // Rotation residual rows of Ac.
    result.Ac.block<4, 4>(0, 0) = -sqrt_kappa * K;

    result.Ac.block<4, 4>(0, 4) =
        sqrt_kappa * Eigen::Matrix4d::Identity();

    // Translation residual rows of Ac.
    result.Ac.block<2, 4>(4, 0) = -sqrt_tau * B;

    // Translation residual rows of Af.
    result.Af.block<2, 2>(4, 0) =
        -sqrt_tau * Eigen::Matrix2d::Identity();

    result.Af.block<2, 2>(4, 2) =
        sqrt_tau * Eigen::Matrix2d::Identity();

    return result;
}

SparserSE2EdgeResidual evaluateSparserSE2AmbientEdge(
    const std::vector<Pose2State>& poses,
    const RelativePoseMeasurement& measurement) {

    validateMeasurement(measurement);
    validateEdgePoseIndices(poses, measurement);

    const Pose2State& pose_i = poses[measurement.i];
    const Pose2State& pose_j = poses[measurement.j];

    const SparserSE2EdgeBlocks blocks =
        buildSparserSE2EdgeBlocks(measurement);

    Eigen::Matrix<double, 8, 1> Xc;

    Xc.head<4>() = packRotation(rotationFromPose(pose_i.R));
    Xc.tail<4>() = packRotation(rotationFromPose(pose_j.R));

    Eigen::Matrix<double, 4, 1> Xf;

    Xf.head<2>() = pose_i.t;
    Xf.tail<2>() = pose_j.t;

    return blocks.Ac * Xc + blocks.Af * Xf;
}

SparserSE2EdgeCheck checkSparserSE2Edge(
    const std::vector<Pose2State>& poses,
    const RelativePoseMeasurement& measurement,
    double tolerance) {

    if (!std::isfinite(tolerance) || tolerance < 0.0) {
        throw std::invalid_argument(
            "SPARSER edge check: tolerance must be finite and non-negative.");
    }

    SparserSE2EdgeCheck result;

    result.ambient_residual =
        evaluateSparserSE2AmbientEdge(poses, measurement);

    result.symforce_residual =
        evaluateSymForceResidual(poses, measurement);

    result.absolute_error =
        (result.ambient_residual - result.symforce_residual).norm();

    result.relative_error =
        result.absolute_error /
        std::max(1.0, result.symforce_residual.norm());

    result.passed =
        std::isfinite(result.relative_error) &&
        result.relative_error <= tolerance;

    return result;
}

}  // namespace cora_symforce
