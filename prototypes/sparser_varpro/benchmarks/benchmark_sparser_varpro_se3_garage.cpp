#include "cora_symforce/sparser_varpro_se3_g2o_dataset.hpp"
#include "cora_symforce/sparser_varpro_se3_graph.hpp"
#include "cora_symforce/sparser_varpro_se3_translation.hpp"

#include <Eigen/SparseCholesky>
#include <Eigen/SparseQR>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

using Cholesky = Eigen::SimplicialLLT<
    cora_symforce::SparserSE3SparseMatrix,
    Eigen::Lower,
    Eigen::AMDOrdering<int>>;

using SparseQR = Eigen::SparseQR<
    cora_symforce::SparserSE3SparseMatrix,
    Eigen::COLAMDOrdering<int>>;

template <typename Function>
double medianMilliseconds(Function&& function, int repetitions) {
    std::vector<double> timings;
    timings.reserve(repetitions);

    for (int i = 0; i < repetitions; ++i) {
        const auto start = Clock::now();
        function();
        const auto stop = Clock::now();

        timings.push_back(
            std::chrono::duration<double, std::milli>(
                stop - start).count());
    }

    std::sort(timings.begin(), timings.end());
    return timings[timings.size() / 2];
}

double relativeError(double numerator, double denominator) {
    return numerator / std::max(1.0, denominator);
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error(
                "Usage: benchmark_sparser_varpro_se3_garage <garage.g2o>");
        }

        using namespace cora_symforce;

        // ------------------------------------------------------------
        // 1. Load dataset and prepare measurements.
        // ------------------------------------------------------------

        const SparserSE3G2oDataset dataset =
            loadSparserSE3G2oDataset(argv[1]);

        std::vector<RelativePoseMeasurement3> measurements;
        measurements.reserve(dataset.edges.size());

        for (const auto& edge : dataset.edges) {
            measurements.push_back(edge.measurement);
        }

        std::cout << "\n========== SPARSER SE3 GARAGE BENCHMARK ==========\n";
        std::cout << "Dataset: " << argv[1] << '\n';
        std::cout << "Poses: " << dataset.poses.size() << '\n';
        std::cout << "Edges: " << measurements.size() << '\n';

        // ------------------------------------------------------------
        // 2. Assemble global coefficient matrices.
        // ------------------------------------------------------------

        const auto assembly_start = Clock::now();

        const SparserSE3GraphAssembly assembly =
            assembleSparserSE3Graph(dataset.poses, measurements);

        const auto assembly_stop = Clock::now();

        const double assembly_ms =
            std::chrono::duration<double, std::milli>(
                assembly_stop - assembly_start).count();

        const Eigen::VectorXd Xc =
            packSparserSE3GraphRotations(dataset.poses);

        const Eigen::VectorXd b = assembly.Ac * Xc;

        require(b.allFinite(), "Non-finite rotation-dependent RHS.");

        // The experiment uses kappa = 0. Therefore the first nine
        // rows of each 12-row edge residual must be zero.
        double maximum_rotation_rhs = 0.0;

        for (std::size_t edge = 0; edge < measurements.size(); ++edge) {
            maximum_rotation_rhs = std::max(
                maximum_rotation_rhs,
                b.segment<9>(
                    12 * static_cast<Eigen::Index>(edge))
                    .cwiseAbs().maxCoeff());
        }

        require(
            maximum_rotation_rhs < 1e-12,
            "Unexpected rotational residual rows in translation experiment.");

        // ------------------------------------------------------------
        // 3. Build the translation variable-projection factorization.
        // ------------------------------------------------------------

        const auto factor_start = Clock::now();

        const SparserSE3TranslationFactorization factorization =
            factorizeSparserSE3Translations(assembly, measurements);

        const auto factor_stop = Clock::now();

        const double factorization_setup_ms =
            std::chrono::duration<double, std::milli>(
                factor_stop - factor_start).count();

        const auto& C = factorization.C;
        // Benchmark-only V1 full-coordinate reference Gram.
        // The V1.1 production solver factors G_scalar instead.
        const SparserSE3SparseMatrix G = C.transpose() * C;

        require(C.cols() > 0, "No free translation variables.");
        require(C.rows() == b.size(), "C and RHS dimensions do not match.");

        // ------------------------------------------------------------
        // 4. Remove structurally zero rotational rows for QR.
        //
        // Each edge has 12 residual rows. Only rows 9, 10, 11
        // contain translation residuals in this experiment.
        //
        // This leaves the least-squares problem unchanged.
        // ------------------------------------------------------------

        const int num_active_rows =
            3 * static_cast<int>(measurements.size());

        SparserSE3SparseMatrix C_active(
            num_active_rows, static_cast<int>(C.cols()));

        std::vector<Eigen::Triplet<double, int>> active_triplets;
        active_triplets.reserve(
            static_cast<std::size_t>(C.nonZeros()));

        for (int col = 0; col < C.outerSize(); ++col) {
            for (SparserSE3SparseMatrix::InnerIterator it(C, col);
                 it; ++it) {

                const int source_row = static_cast<int>(it.row());
                const int row_in_edge = source_row % 12;

                if (row_in_edge < 9) {
                    require(
                        std::abs(it.value()) < 1e-14,
                        "Unexpected nonzero rotational row in C.");
                    continue;
                }

                if (it.value() != 0.0) {
                    const int edge = source_row / 12;
                    const int active_row =
                        3 * edge + (row_in_edge - 9);

                    active_triplets.emplace_back(
                        active_row, col, it.value());
                }
            }
        }

        C_active.setFromTriplets(
            active_triplets.begin(), active_triplets.end());

        C_active.makeCompressed();

        Eigen::VectorXd b_active(num_active_rows);

        for (std::size_t edge = 0; edge < measurements.size(); ++edge) {
            b_active.segment<3>(
                3 * static_cast<Eigen::Index>(edge)) =
                b.segment<3>(
                    12 * static_cast<Eigen::Index>(edge) + 9);
        }

        // Confirm that row compression preserves the Gram matrix.
        const SparserSE3SparseMatrix G_active =
            C_active.transpose() * C_active;

        const SparserSE3SparseMatrix gram_error =
            G_active - G;

        const double gram_relative_error = relativeError(
            gram_error.norm(), G.norm());

        require(
            gram_relative_error < 1e-10,
            "Active-row compression changed C^T C.");

        // Confirm that the RHS was compressed consistently.
        const Eigen::VectorXd rhs =
            C_active.transpose() * b_active;

        const Eigen::VectorXd rhs_full =
            C.transpose() * b;

        const double rhs_relative_error = relativeError(
            (rhs - rhs_full).norm(), rhs_full.norm());

        require(
            rhs_relative_error < 1e-10,
            "Active-row compression changed C^T b.");

        // Independently verify Af = C R.
        const SparserSE3SparseMatrix reconstructed_Af =
            factorization.C * factorization.R;

        const SparserSE3SparseMatrix affine_error =
            assembly.Af - reconstructed_Af;

        const double affine_relative_error = relativeError(
            affine_error.norm(), assembly.Af.norm());

        // ------------------------------------------------------------
        // 5. Factorization timing: Cholesky versus direct sparse QR.
        //
        // Both use the same already-assembled translation basis.
        // These timings compare numerical factorization, not parsing
        // or graph assembly.
        // ------------------------------------------------------------

        Cholesky chol;
        SparseQR qr;

        constexpr int factor_repetitions = 3;

        const double chol_factor_ms = medianMilliseconds([&]() {
            chol.compute(G);

            require(
                chol.info() == Eigen::Success,
                "Sparse Cholesky factorization failed.");
        }, factor_repetitions);

        const double qr_factor_ms = medianMilliseconds([&]() {
            qr.compute(C_active);

            require(
                qr.info() == Eigen::Success,
                "Sparse QR factorization failed.");
        }, factor_repetitions);

        require(
            qr.rank() == C_active.cols(),
            "Sparse QR reports rank-deficient translation basis.");

        // ------------------------------------------------------------
        // 6. Solve the same fixed-rotation translation problem.
        // ------------------------------------------------------------

        const Eigen::VectorXd q_chol =
            -chol.solve(rhs);

        const Eigen::VectorXd q_qr =
            qr.solve(-b_active);

        require(q_chol.allFinite(), "Cholesky solution is non-finite.");
        require(q_qr.allFinite(), "QR solution is non-finite.");

        const Eigen::VectorXd residual_chol =
            b_active + C_active * q_chol;

        const Eigen::VectorXd residual_qr =
            b_active + C_active * q_qr;

        const double cost_chol =
            residual_chol.squaredNorm();

        const double cost_qr =
            residual_qr.squaredNorm();

        const double solution_relative_difference =
            relativeError(
                (q_chol - q_qr).norm(), q_qr.norm());

        const double cost_relative_difference =
            relativeError(
                std::abs(cost_chol - cost_qr), cost_qr);

        const double gradient_chol =
            (C_active.transpose() * residual_chol).norm();

        const double gradient_qr =
            (C_active.transpose() * residual_qr).norm();

        const double gradient_scale =
            std::max(
                1.0,
                (C_active.transpose() * b_active).norm());

        // ------------------------------------------------------------
        // 7. Repeated RHS solve benchmark.
        //
        // Eight deterministic RHS vectors are used. Each is generated
        // as b_k = b + C * delta_k, so its exact solution is q - delta_k.
        // ------------------------------------------------------------

        constexpr int batch_size = 8;
        constexpr int solve_repetitions = 5;

        std::vector<Eigen::VectorXd> rhs_batch;
        std::vector<Eigen::VectorXd> b_batch;

        rhs_batch.reserve(batch_size);
        b_batch.reserve(batch_size);

        for (int sample = 0; sample < batch_size; ++sample) {
            Eigen::VectorXd delta(C_active.cols());

            for (Eigen::Index i = 0; i < delta.size(); ++i) {
                delta(i) =
                    1e-3 * std::sin(
                        0.001 * static_cast<double>((i + 1) * (sample + 1)));
            }

            Eigen::VectorXd b_sample =
                b_active + C_active * delta;

            Eigen::VectorXd rhs_sample =
                C_active.transpose() * b_sample;

            b_batch.push_back(std::move(b_sample));
            rhs_batch.push_back(std::move(rhs_sample));
        }

        double chol_checksum = 0.0;
        double qr_checksum = 0.0;

        const double chol_solve_ms = medianMilliseconds([&]() {
            for (std::size_t k = 0; k < rhs_batch.size(); ++k) {
                const Eigen::VectorXd q =
                    -chol.solve(rhs_batch[k]);

                require(q.allFinite(), "Non-finite repeated Cholesky solve.");
                chol_checksum += q(0);
            }
        }, solve_repetitions);

        const double qr_solve_ms = medianMilliseconds([&]() {
            for (std::size_t k = 0; k < b_batch.size(); ++k) {
                const Eigen::VectorXd q =
                    qr.solve(-b_batch[k]);

                require(q.allFinite(), "Non-finite repeated QR solve.");
                qr_checksum += q(0);
            }
        }, solve_repetitions);

        // ------------------------------------------------------------
        // 8. Report.
        // ------------------------------------------------------------

        std::cout << std::fixed << std::setprecision(6);

        std::cout << "\n--- Matrix dimensions ---\n";
        std::cout << "Ac: " << assembly.Ac.rows()
                  << " x " << assembly.Ac.cols() << '\n';
        std::cout << "Af: " << assembly.Af.rows()
                  << " x " << assembly.Af.cols() << '\n';
        std::cout << "C:  " << C.rows()
                  << " x " << C.cols() << '\n';
        std::cout << "C active: " << C_active.rows()
                  << " x " << C_active.cols() << '\n';
        std::cout << "C nonzeros: " << C.nonZeros() << '\n';
        std::cout << "G nonzeros: " << G.nonZeros() << '\n';
        std::cout << "Free translation poses: "
                  << factorization.num_free_translation_poses << '\n';
        std::cout << "Translation components: "
                  << factorization.num_components << '\n';

        std::cout << "\n--- Algebraic validation ---\n";
        std::cout << "Relative error ||Af - CR||: "
                  << affine_relative_error << '\n';
        std::cout << "Relative Gram compression error: "
                  << gram_relative_error << '\n';
        std::cout << "Relative RHS compression error: "
                  << rhs_relative_error << '\n';
        std::cout << "Maximum rotational RHS magnitude: "
                  << maximum_rotation_rhs << '\n';

        std::cout << "\n--- Setup timings ---\n";
        std::cout << "Graph assembly: "
                  << assembly_ms << " ms\n";
        std::cout << "Translation factorization setup: "
                  << factorization_setup_ms << " ms\n";

        std::cout << "\n--- Numerical factorization timings (median of 3) ---\n";
        std::cout << "Cholesky on G = C^T C: "
                  << chol_factor_ms << " ms\n";
        std::cout << "Sparse QR on C:          "
                  << qr_factor_ms << " ms\n";
        std::cout << "QR / Cholesky factorization ratio: "
                  << qr_factor_ms / std::max(chol_factor_ms, 1e-12)
                  << " x\n";

        std::cout << "\n--- Solution comparison ---\n";
        std::cout << "Cholesky squared cost: "
                  << cost_chol << '\n';
        std::cout << "Sparse QR squared cost: "
                  << cost_qr << '\n';
        std::cout << "Scaled solution difference: "
                  << solution_relative_difference << '\n';
        std::cout << "Scaled cost difference: "
                  << cost_relative_difference << '\n';
        std::cout << "Normalized Cholesky stationarity: "
                  << gradient_chol / gradient_scale << '\n';
        std::cout << "Normalized QR stationarity: "
                  << gradient_qr / gradient_scale << '\n';

        std::cout << "\n--- Repeated solve timings (median of 5 batches) ---\n";
        std::cout << "RHS vectors per batch: " << batch_size << '\n';
        std::cout << "Cholesky total: " << chol_solve_ms << " ms\n";
        std::cout << "Sparse QR total: " << qr_solve_ms << " ms\n";
        std::cout << "Cholesky per RHS: "
                  << chol_solve_ms / batch_size << " ms\n";
        std::cout << "Sparse QR per RHS: "
                  << qr_solve_ms / batch_size << " ms\n";
        std::cout << "QR / Cholesky solve ratio: "
                  << qr_solve_ms / std::max(chol_solve_ms, 1e-12)
                  << " x\n";

        std::cout << "\nChecksums: "
                  << chol_checksum << ", " << qr_checksum << '\n';

        std::cout << "\nBenchmark completed successfully.\n";
        std::cout << "=================================================\n";

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "\nBENCHMARK FAILED: " << error.what() << '\n';
        return 1;
    }
}
