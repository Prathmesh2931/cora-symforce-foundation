#pragma once

#include <Eigen/Core>

#include "cora_symforce/sparser_varpro_se2_reduced.hpp"

namespace cora_symforce {

/**
 * Product manifold:
 *
 *     M = SO(2) x SO(2) x ... x SO(2)
 *
 * Ambient representation:
 *
 *     Xc = [vec(R0), vec(R1), ..., vec(Rn-1)]
 *
 * Each rotation is represented by four column-major entries.
 *
 * Tangent vectors use the same ambient storage, but every 2x2
 * tangent block must satisfy:
 *
 *     R^T * eta + eta^T * R = 0.
 *
 * The metric is the Euclidean/Frobenius metric inherited from
 * the ambient matrix space.
 */

/**
 * Orthogonally project an ambient vector onto the tangent space:
 *
 *     T_R SO(2) = { R * Omega : Omega^T = -Omega }
 *
 * For each pose:
 *
 *     Pi_R(G) = R * skew(R^T * G)
 */
Eigen::VectorXd projectSparserSE2AmbientToTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& ambient_vector);

/**
 * Riemannian gradient:
 *
 *     grad f(Xc) = Pi_Xc(grad_Euclidean f(Xc)).
 */
Eigen::VectorXd evaluateSparserSE2RiemannianGradient(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

/**
 * Riemannian Hessian-vector product on the embedded product SO(2):
 *
 *     Hess f(X)[eta]
 *       = Pi_X(
 *           Hess_E f(X)[eta]
 *           - eta * sym(X^T * grad_E f(X))
 *         )
 *
 * The projection and symmetric correction are applied separately
 * to each 2x2 rotation block.
 *
 * eta must be tangent at Xc.
 */
Eigen::VectorXd applySparserSE2RiemannianHessian(
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta);

/**
 * Exact SO(2) exponential-map retraction:
 *
 *     R_new = R * exp(step * Omega)
 *
 * where eta = R * Omega and Omega is skew-symmetric.
 *
 * The returned rotations remain in SO(2), up to floating-point error.
 */
Eigen::VectorXd retractSparserSE2Rotations(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    double step = 1.0);

/**
 * Projection vector transport:
 *
 *     eta_new = Pi_{X_to}(eta_old)
 *
 * This is a valid tangent vector transport for use in the upcoming
 * iterative optimizer. It is not claimed to be exact parallel transport.
 */
Eigen::VectorXd transportSparserSE2Tangent(
    const Eigen::VectorXd& X_from,
    const Eigen::VectorXd& X_to,
    const Eigen::VectorXd& eta_from);

/**
 * Frobenius inner product on the product manifold tangent space.
 */
double sparserSE2TangentInnerProduct(
    const Eigen::VectorXd& eta_a,
    const Eigen::VectorXd& eta_b);

/**
 * Tangent-space norm induced by the Frobenius metric.
 */
double sparserSE2TangentNorm(
    const Eigen::VectorXd& eta);

}  // namespace cora_symforce
