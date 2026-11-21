#include <Eigen/LU>
#include "cora_symforce/sparser_varpro_se2_manifold.hpp"

#include <cmath>
#include <stdexcept>

namespace cora_symforce {
namespace {

using Matrix2d = Eigen::Matrix2d;

Matrix2d unpackRotation(
    const Eigen::VectorXd& Xc,
    Eigen::Index pose) {

    const Eigen::Index offset = 4 * pose;

    Eigen::Map<const Matrix2d> mapped(Xc.data() + offset);

    return mapped;
}

Matrix2d unpackBlock(
    const Eigen::VectorXd& vector,
    Eigen::Index pose) {

    const Eigen::Index offset = 4 * pose;

    Eigen::Map<const Matrix2d> mapped(vector.data() + offset);

    return mapped;
}

void setBlock(
    Eigen::VectorXd& vector,
    Eigen::Index pose,
    const Matrix2d& value) {

    const Eigen::Index offset = 4 * pose;

    Eigen::Map<Matrix2d> mapped(vector.data() + offset);

    mapped = value;
}

Matrix2d skew(const Matrix2d& A) {
    return 0.5 * (A - A.transpose());
}

Matrix2d sym(const Matrix2d& A) {
    return 0.5 * (A + A.transpose());
}

Matrix2d planarGenerator() {
    Matrix2d J;
    J << 0.0, -1.0,
         1.0,  0.0;
    return J;
}

void validateVectorPair(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& vector,
    const char* function_name) {

    if (Xc.size() == 0 || Xc.size() % 4 != 0) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": Xc must contain four entries per pose.");
    }

    if (vector.size() != Xc.size()) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": vector dimension does not match Xc.");
    }

    if (!Xc.allFinite() || !vector.allFinite()) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": non-finite vector input.");
    }
}

void validateRotationVector(
    const Eigen::VectorXd& Xc,
    const char* function_name) {

    if (Xc.size() == 0 || Xc.size() % 4 != 0) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": Xc must contain four entries per pose.");
    }

    if (!Xc.allFinite()) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": Xc contains non-finite values.");
    }

    const Eigen::Index n = Xc.size() / 4;

    for (Eigen::Index pose = 0; pose < n; ++pose) {
        const Matrix2d R = unpackRotation(Xc, pose);

        const double orthogonality_error =
            (R.transpose() * R - Matrix2d::Identity()).norm();

        const double determinant_error =
            std::abs(R.determinant() - 1.0);

        if (orthogonality_error > 1e-8 ||
            determinant_error > 1e-8) {
            throw std::invalid_argument(
                std::string(function_name) +
                ": Xc contains a block that is not a valid SO(2) rotation.");
        }
    }
}

void validateTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const char* function_name) {

    validateVectorPair(Xc, eta, function_name);
    validateRotationVector(Xc, function_name);

    const Eigen::Index n = Xc.size() / 4;

    for (Eigen::Index pose = 0; pose < n; ++pose) {
        const Matrix2d R = unpackRotation(Xc, pose);
        const Matrix2d E = unpackBlock(eta, pose);

        const double tangent_error =
            (R.transpose() * E + E.transpose() * R).norm();

        if (tangent_error > 1e-8 * std::max(1.0, E.norm())) {
            throw std::invalid_argument(
                std::string(function_name) +
                ": eta is not tangent at Xc.");
        }
    }
}

}  // namespace

Eigen::VectorXd projectSparserSE2AmbientToTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& ambient_vector) {

    validateVectorPair(
        Xc, ambient_vector,
        "projectSparserSE2AmbientToTangent");

    validateRotationVector(
        Xc, "projectSparserSE2AmbientToTangent");

    const Eigen::Index n = Xc.size() / 4;

    Eigen::VectorXd projected(Xc.size());

    for (Eigen::Index pose = 0; pose < n; ++pose) {
        const Matrix2d R = unpackRotation(Xc, pose);
        const Matrix2d G = unpackBlock(ambient_vector, pose);

        // Orthogonal projection:
        //
        // Pi_R(G) = R * skew(R^T * G)
        const Matrix2d tangent =
            R * skew(R.transpose() * G);

        setBlock(projected, pose, tangent);
    }

    return projected;
}

Eigen::VectorXd evaluateSparserSE2RiemannianGradient(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    // Euclidean gradient from the already-validated reduced operator.
    const Eigen::VectorXd euclidean_gradient =
        evaluateSparserSE2ReducedGradient(problem, Xc);

    return projectSparserSE2AmbientToTangent(
        Xc, euclidean_gradient);
}

Eigen::VectorXd applySparserSE2RiemannianHessian(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta) {

    validateTangent(
        Xc, eta,
        "applySparserSE2RiemannianHessian");

    // Ambient Euclidean gradient and Hessian-vector product.
    const Eigen::VectorXd euclidean_gradient =
        evaluateSparserSE2ReducedGradient(problem, Xc);

    const Eigen::VectorXd euclidean_hessian_eta =
        applySparserSE2ReducedHessian(problem, eta);

    const Eigen::Index n = Xc.size() / 4;

    Eigen::VectorXd result(Xc.size());

    for (Eigen::Index pose = 0; pose < n; ++pose) {
        const Matrix2d R = unpackRotation(Xc, pose);
        const Matrix2d G = unpackBlock(euclidean_gradient, pose);
        const Matrix2d E = unpackBlock(eta, pose);
        const Matrix2d HE = unpackBlock(euclidean_hessian_eta, pose);

        // Embedded-manifold curvature correction:
        //
        // HE - E * sym(R^T * G)
        const Matrix2d correction =
            HE - E * sym(R.transpose() * G);

        // Project the corrected result back onto T_R SO(2).
        const Matrix2d tangent =
            R * skew(R.transpose() * correction);

        setBlock(result, pose, tangent);
    }

    return result;
}

Eigen::VectorXd retractSparserSE2Rotations(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    double step) {

    validateTangent(
        Xc, eta,
        "retractSparserSE2Rotations");

    if (!std::isfinite(step)) {
        throw std::invalid_argument(
            "Retraction: step must be finite.");
    }

    const Eigen::Index n = Xc.size() / 4;

    Eigen::VectorXd result = Xc;

    const Matrix2d J = planarGenerator();

    for (Eigen::Index pose = 0; pose < n; ++pose) {
        const Matrix2d R = unpackRotation(Xc, pose);
        const Matrix2d E = unpackBlock(eta, pose);

        // E = R * Omega.
        const Matrix2d Omega =
            skew(R.transpose() * E);

        // In SO(2), Omega = omega * J.
        const double omega = Omega(1, 0);

        const double angle = step * omega;
        const double c = std::cos(angle);
        const double s = std::sin(angle);

        Matrix2d exp_Omega;
        exp_Omega << c, -s,
                     s,  c;

        // Exact exponential-map update for SO(2).
        const Matrix2d updated = R * exp_Omega;

        (void)J;

        setBlock(result, pose, updated);
    }

    return result;
}

Eigen::VectorXd transportSparserSE2Tangent(
    const Eigen::VectorXd& X_from,
    const Eigen::VectorXd& X_to,
    const Eigen::VectorXd& eta_from) {

    validateTangent(
        X_from, eta_from,
        "transportSparserSE2Tangent");

    validateVectorPair(
        X_to, eta_from,
        "transportSparserSE2Tangent");

    validateRotationVector(
        X_to, "transportSparserSE2Tangent");

    // Projection vector transport.
    return projectSparserSE2AmbientToTangent(
        X_to, eta_from);
}

double sparserSE2TangentInnerProduct(
    const Eigen::VectorXd& eta_a,
    const Eigen::VectorXd& eta_b) {

    if (eta_a.size() != eta_b.size()) {
        throw std::invalid_argument(
            "Tangent inner product: dimension mismatch.");
    }

    if (!eta_a.allFinite() || !eta_b.allFinite()) {
        throw std::invalid_argument(
            "Tangent inner product: non-finite values.");
    }

    // Product Frobenius metric.
    return eta_a.dot(eta_b);
}

double sparserSE2TangentNorm(
    const Eigen::VectorXd& eta) {

    if (!eta.allFinite()) {
        throw std::invalid_argument(
            "Tangent norm: non-finite values.");
    }

    return eta.norm();
}

}  // namespace cora_symforce
