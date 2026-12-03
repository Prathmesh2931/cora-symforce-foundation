#include "cora_symforce/sparser_varpro_se3_manifold.hpp"

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace cora_symforce {
namespace {

using Matrix3d = Eigen::Matrix3d;

Matrix3d unpackRotation(
    const Eigen::VectorXd& Xc,
    Eigen::Index pose) {

    Eigen::Map<const Matrix3d> mapped(
        Xc.data() + 9 * pose);

    return mapped;
}

Matrix3d unpackBlock(
    const Eigen::VectorXd& vector,
    Eigen::Index pose) {

    Eigen::Map<const Matrix3d> mapped(
        vector.data() + 9 * pose);

    return mapped;
}

void setBlock(
    Eigen::VectorXd& vector,
    Eigen::Index pose,
    const Matrix3d& value) {

    Eigen::Map<Matrix3d> mapped(
        vector.data() + 9 * pose);

    mapped = value;
}

Matrix3d skew(const Matrix3d& A) {
    return 0.5 * (A - A.transpose());
}

Matrix3d sym(const Matrix3d& A) {
    return 0.5 * (A + A.transpose());
}

/**
 * Stable Rodrigues exponential:
 *
 * exp(Omega) = I + a Omega + b Omega^2
 *
 * a = sin(theta)/theta
 * b = (1-cos(theta))/theta^2
 */
Matrix3d so3Exponential(const Matrix3d& Omega) {

    const double theta_squared =
        0.5 * (Omega.transpose() * Omega).trace();

    if (!std::isfinite(theta_squared) ||
        theta_squared < 0.0) {
        throw std::runtime_error(
            "SO3 exponential: invalid rotation magnitude.");
    }

    double a;
    double b;

    if (theta_squared < 1e-8) {

        // Taylor expansions near zero.
        const double theta_fourth =
            theta_squared * theta_squared;

        a = 1.0
            - theta_squared / 6.0
            + theta_fourth / 120.0;

        b = 0.5
            - theta_squared / 24.0
            + theta_fourth / 720.0;

    } else {

        const double theta = std::sqrt(theta_squared);

        a = std::sin(theta) / theta;
        b = (1.0 - std::cos(theta)) / theta_squared;
    }

    return Matrix3d::Identity()
        + a * Omega
        + b * Omega * Omega;
}

void validateRotationVector(
    const Eigen::VectorXd& Xc,
    const char* function_name) {

    if (Xc.size() == 0 || Xc.size() % 9 != 0) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": Xc must contain nine entries per pose.");
    }

    if (!Xc.allFinite()) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": Xc contains non-finite values.");
    }

    const Eigen::Index n = Xc.size() / 9;

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);

        const double orthogonality_error =
            (R.transpose() * R - Matrix3d::Identity()).norm();

        const double determinant_error =
            std::abs(R.determinant() - 1.0);

        if (orthogonality_error > 1e-8 ||
            determinant_error > 1e-8) {

            throw std::invalid_argument(
                std::string(function_name) +
                ": Xc contains a block that is not a valid SO(3) rotation.");
        }
    }
}

void validateVectorPair(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& vector,
    const char* function_name) {

    validateRotationVector(Xc, function_name);

    if (vector.size() != Xc.size()) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": vector dimension does not match Xc.");
    }

    if (!vector.allFinite()) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": vector contains non-finite values.");
    }
}

void validateTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const char* function_name) {

    validateVectorPair(Xc, eta, function_name);

    const Eigen::Index n = Xc.size() / 9;

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);
        const Matrix3d E = unpackBlock(eta, pose);

        const double tangent_error =
            (R.transpose() * E +
             E.transpose() * R).norm();

        if (tangent_error >
            1e-8 * std::max(1.0, E.norm())) {

            throw std::invalid_argument(
                std::string(function_name) +
                ": eta is not tangent at Xc.");
        }
    }
}

}  // namespace


Eigen::VectorXd projectSparserSE3AmbientToTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& ambient_vector) {

    validateVectorPair(
        Xc, ambient_vector,
        "projectSparserSE3AmbientToTangent");

    const Eigen::Index n = Xc.size() / 9;

    Eigen::VectorXd projected =
        Eigen::VectorXd::Zero(Xc.size());

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);
        const Matrix3d G = unpackBlock(ambient_vector, pose);

        const Matrix3d tangent =
            R * skew(R.transpose() * G);

        setBlock(projected, pose, tangent);
    }

    return projected;
}


Eigen::VectorXd evaluateSparserSE3RiemannianGradient(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    const Eigen::VectorXd euclidean_gradient =
        evaluateSparserSE3ReducedGradient(problem, Xc);

    return projectSparserSE3AmbientToTangent(
        Xc, euclidean_gradient);
}


Eigen::VectorXd applySparserSE3RiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta) {

    // Compatibility path: compute the ambient gradient once here.
    const Eigen::VectorXd euclidean_gradient =
        evaluateSparserSE3ReducedGradient(problem, Xc);

    return applySparserSE3RiemannianHessian(
        problem, Xc, eta, euclidean_gradient);
}


Eigen::VectorXd applySparserSE3RiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const Eigen::VectorXd& euclidean_gradient) {
    return applySparserSE3RiemannianHessian(
        problem, Xc, eta, euclidean_gradient, false);
}

Eigen::VectorXd applySparserSE3RiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const Eigen::VectorXd& euclidean_gradient,
    bool use_row_grouped_operator) {

    validateTangent(
        Xc, eta,
        "applySparserSE3RiemannianHessian");

    validateVectorPair(
        Xc, euclidean_gradient,
        "cached Euclidean gradient");

    const Eigen::VectorXd euclidean_hessian_eta =
        use_row_grouped_operator
            ? applySparserSE3ReducedHessianRowGrouped(problem, eta)
            : applySparserSE3ReducedHessian(problem, eta);

    const Eigen::Index n = Xc.size() / 9;

    Eigen::VectorXd result =
        Eigen::VectorXd::Zero(Xc.size());

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);
        const Matrix3d G = unpackBlock(euclidean_gradient, pose);
        const Matrix3d E = unpackBlock(eta, pose);
        const Matrix3d HE = unpackBlock(
            euclidean_hessian_eta, pose);

        // Embedded-manifold curvature correction.
        const Matrix3d corrected =
            HE - E * sym(R.transpose() * G);

        const Matrix3d tangent =
            R * skew(R.transpose() * corrected);

        setBlock(result, pose, tangent);
    }

    return result;
}


Eigen::VectorXd retractSparserSE3Rotations(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    double step) {

    validateTangent(
        Xc, eta,
        "retractSparserSE3Rotations");

    if (!std::isfinite(step)) {
        throw std::invalid_argument(
            "SO3 retraction: step must be finite.");
    }

    const Eigen::Index n = Xc.size() / 9;

    Eigen::VectorXd result = Xc;

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);
        const Matrix3d E = unpackBlock(eta, pose);

        // E = R * Omega, with Omega skew-symmetric.
        const Matrix3d Omega =
            step * skew(R.transpose() * E);

        const Matrix3d updated =
            R * so3Exponential(Omega);

        setBlock(result, pose, updated);
    }

    return result;
}


Eigen::VectorXd transportSparserSE3Tangent(
    const Eigen::VectorXd& X_from,
    const Eigen::VectorXd& X_to,
    const Eigen::VectorXd& eta_from) {

    validateTangent(
        X_from, eta_from,
        "transportSparserSE3Tangent");

    validateVectorPair(
        X_to, eta_from,
        "transportSparserSE3Tangent");

    return projectSparserSE3AmbientToTangent(
        X_to, eta_from);
}


double sparserSE3TangentInnerProduct(
    const Eigen::VectorXd& eta_a,
    const Eigen::VectorXd& eta_b) {

    if (eta_a.size() != eta_b.size()) {
        throw std::invalid_argument(
            "SO3 tangent inner product: dimension mismatch.");
    }

    if (!eta_a.allFinite() || !eta_b.allFinite()) {
        throw std::invalid_argument(
            "SO3 tangent inner product: non-finite values.");
    }

    return eta_a.dot(eta_b);
}


double sparserSE3TangentNorm(
    const Eigen::VectorXd& eta) {

    if (eta.size() == 0 ||
        eta.size() % 9 != 0 ||
        !eta.allFinite()) {

        throw std::invalid_argument(
            "SO3 tangent norm: invalid tangent vector.");
    }

    return eta.norm();
}

}  // namespace cora_symforce
