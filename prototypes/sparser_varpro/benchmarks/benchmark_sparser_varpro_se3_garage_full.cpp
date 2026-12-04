#include "cora_symforce/sparser_varpro_se3_g2o_dataset.hpp"
#include "cora_symforce/sparser_varpro_se3_rtr.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cora_symforce;
using Clock = std::chrono::steady_clock;

struct DisjointSet {
    std::vector<int> parent;
    std::vector<int> rank;

    explicit DisjointSet(int n)
        : parent(static_cast<std::size_t>(n)),
          rank(static_cast<std::size_t>(n), 0) {
        for (int i = 0; i < n; ++i) {
            parent[static_cast<std::size_t>(i)] = i;
        }
    }

    int find(int x) {
        if (parent[static_cast<std::size_t>(x)] != x) {
            parent[static_cast<std::size_t>(x)] =
                find(parent[static_cast<std::size_t>(x)]);
        }
        return parent[static_cast<std::size_t>(x)];
    }

    void unite(int a, int b) {
        a = find(a);
        b = find(b);

        if (a == b) return;

        if (rank[static_cast<std::size_t>(a)] <
            rank[static_cast<std::size_t>(b)]) {
            std::swap(a, b);
        }

        parent[static_cast<std::size_t>(b)] = a;

        if (rank[static_cast<std::size_t>(a)] ==
            rank[static_cast<std::size_t>(b)]) {
            ++rank[static_cast<std::size_t>(a)];
        }
    }
};

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double milliseconds(
    Clock::time_point start,
    Clock::time_point stop) {
    return std::chrono::duration<double, std::milli>(
        stop - start).count();
}

/**
 * Select one rotational gauge anchor per active pose-graph component.
 *
 * Active connectivity is induced by either a positive rotational
 * or a positive translational edge weight.
 *
 * Explicit FIX records are respected. Components without a FIX
 * record receive their smallest-index pose as the gauge anchor.
 */
std::vector<int> selectRotationAnchors(
    const SparserSE3G2oDataset& dataset,
    const std::vector<RelativePoseMeasurement3>& measurements) {

    const int n = static_cast<int>(dataset.poses.size());

    DisjointSet sets(n);

    for (const auto& m : measurements) {
        if (m.kappa > 0.0 || m.tau > 0.0) {
            sets.unite(
                static_cast<int>(m.i),
                static_cast<int>(m.j));
        }
    }

    std::map<int, std::vector<int>> components;

    for (int i = 0; i < n; ++i) {
        components[sets.find(i)].push_back(i);
    }

    std::vector<int> anchors;

    for (const auto& component : components) {
        const auto& members = component.second;

        bool has_explicit_fixed_pose = false;

        for (const int pose : members) {
            const auto original_id =
                dataset.vertex_ids[static_cast<std::size_t>(pose)];

            if (std::find(
                    dataset.fixed_vertex_ids.begin(),
                    dataset.fixed_vertex_ids.end(),
                    original_id) != dataset.fixed_vertex_ids.end()) {

                anchors.push_back(pose);
                has_explicit_fixed_pose = true;
            }
        }

        if (!has_explicit_fixed_pose) {
            anchors.push_back(members.front());
        }
    }

    std::sort(anchors.begin(), anchors.end());
    anchors.erase(
        std::unique(anchors.begin(), anchors.end()),
        anchors.end());

    return anchors;
}

Eigen::VectorXd optimalReducedResidual(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    const Eigen::VectorXd q =
        -solveSparserSE3TranslationMetric(
            problem.translation,
            problem.B.transpose() * Xc);

    return problem.Ac * Xc +
           problem.translation.C * q;
}

void writePoseCsv(
    const std::string& filepath,
    const SparserSE3G2oDataset& dataset,
    const Eigen::VectorXd& rotations,
    const Eigen::VectorXd& translations) {

    std::ofstream output(filepath);

    require(
        output.is_open(),
        "Unable to open pose CSV output: " + filepath);

    output << std::setprecision(17);
    output << "vertex_id,tx,ty,tz,qx,qy,qz,qw\n";

    for (std::size_t i = 0; i < dataset.poses.size(); ++i) {

        Eigen::Map<const Eigen::Matrix3d> R(
            rotations.data() + 9 * static_cast<Eigen::Index>(i));

        const Eigen::Quaterniond q(R);

        const Eigen::Vector3d t =
            translations.segment<3>(
                3 * static_cast<Eigen::Index>(i));

        output
            << dataset.vertex_ids[i] << ','
            << t.x() << ','
            << t.y() << ','
            << t.z() << ','
            << q.x() << ','
            << q.y() << ','
            << q.z() << ','
            << q.w() << '\n';
    }

    require(output.good(), "Failed while writing optimized pose CSV.");
}

void writeWeightCsv(
    const std::string& filepath,
    const SparserSE3G2oDataset& dataset,
    const std::vector<RelativePoseMeasurement3>& measurements) {

    std::ofstream output(filepath);

    require(
        output.is_open(),
        "Unable to open weight CSV output: " + filepath);

    output << std::setprecision(17);
    output << "vertex_i,vertex_j,kappa,tau,rotation_trace,"
              "rotation_lambda_min,rotation_lambda_max\n";

    for (std::size_t e = 0; e < dataset.edges.size(); ++e) {

        const auto& edge = dataset.edges[e];

        const Eigen::Matrix3d Wr =
            edge.information.block<3, 3>(3, 3);

        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(Wr);

        output
            << edge.source_vertex_i << ','
            << edge.source_vertex_j << ','
            << measurements[e].kappa << ','
            << measurements[e].tau << ','
            << Wr.trace() << ','
            << eig.eigenvalues().minCoeff() << ','
            << eig.eigenvalues().maxCoeff() << '\n';
    }

    require(output.good(), "Failed while writing edge weight CSV.");
}

}  // namespace


int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 4) {
            throw std::runtime_error(
                "Usage: benchmark_sparser_varpro_se3_garage_full "
                "<input.g2o> <output_poses.csv> [--preconditioned]");
        }

        const std::string input_path = argv[1];
        const std::string output_path = argv[2];

        bool use_preconditioner = false;
        bool use_v12_op = false;
        bool use_v12_precond = false;
        bool use_v13_forcing = false;
        double forcing_max_tol = 0.5;
        double cond_target = 1e6;

        if (argc == 4) {
            const std::string mode = argv[3];

            if (mode == "--preconditioned") {
                use_preconditioner = true;
            } else if (mode == "--identity") {
                use_preconditioner = false;
            } else if (mode == "--v12-op") {
                use_preconditioner = true;
                use_v12_op = true;
            } else if (mode == "--v12-precond") {
                use_preconditioner = true;
                use_v12_precond = true;
            } else if (mode == "--v12") {
                use_preconditioner = true;
                use_v12_op = true;
                use_v12_precond = true;
            } else if (mode == "--v13-forcing-02") {
                use_preconditioner = true;
                use_v12_op = true;
                use_v12_precond = true;
                use_v13_forcing = true;
                forcing_max_tol = 0.2;
            } else if (mode == "--v13-forcing") {
                use_preconditioner = true;
                use_v12_op = true;
                use_v12_precond = true;
                use_v13_forcing = true;
                forcing_max_tol = 0.5;
            } else if (mode == "--v13-mu-1e5") {
                use_preconditioner = true;
                use_v12_op = true;
                use_v12_precond = true;
                use_v13_forcing = true;
                forcing_max_tol = 0.5;
                cond_target = 1e5;
            } else if (mode == "--v13-mu-1e4") {
                use_preconditioner = true;
                use_v12_op = true;
                use_v12_precond = true;
                use_v13_forcing = true;
                forcing_max_tol = 0.5;
                cond_target = 1e4;
            } else if (mode == "--v13-mu-1e7") {
                use_preconditioner = true;
                use_v12_op = true;
                use_v12_precond = true;
                use_v13_forcing = true;
                forcing_max_tol = 0.5;
                cond_target = 1e7;
            } else if (mode == "--v13-mu-1e8") {
                use_preconditioner = true;
                use_v12_op = true;
                use_v12_precond = true;
                use_v13_forcing = true;
                forcing_max_tol = 0.5;
                cond_target = 1e8;
            } else {
                throw std::invalid_argument(
                    "Unknown option. Use --preconditioned, --v12-op, --v12-precond, or --v12.");
            }
        }

        const auto total_start = Clock::now();

        std::cout
            << "\n========== FULL SE3 GARAGE EXPERIMENT ==========\n"
            << "Input: " << input_path << '\n'
            << "Mode: "
            << (use_preconditioner
                ? "regularized Cholesky preconditioned RTR"
                : "identity-preconditioned RTR")
            << '\n';

        // --------------------------------------------------------
        // 1. Load the complete Garage graph.
        // --------------------------------------------------------

        const auto load_start = Clock::now();

        const SparserSE3G2oDataset dataset =
            loadSparserSE3G2oDataset(input_path);

        const auto load_stop = Clock::now();

        const std::size_t n = dataset.poses.size();
        const std::size_t m = dataset.edges.size();

        require(n > 0 && m > 0, "Empty Garage graph.");

        // --------------------------------------------------------
        // 2. Convert rotational information to scalar kappa.
        //
        // Preserve the existing chordal residual:
        //
        // sqrt(kappa) * vec(Rj - Ri * Rmeasurement)
        //
        // For small angular errors:
        //
        // ||R_error - I||_F^2 ~= 2 * ||omega||^2
        //
        // Therefore an isotropic average precision
        // trace(Omega_R)/3 is represented by:
        //
        // kappa = trace(Omega_R)/6.
        //
        // This is a documented scalar approximation. It does not
        // retain the original anisotropic rotational likelihood.
        // --------------------------------------------------------

        std::vector<RelativePoseMeasurement3> measurements;
        measurements.reserve(m);

        double min_kappa = std::numeric_limits<double>::infinity();
        double max_kappa = 0.0;
        double min_rotation_eigenvalue =
            std::numeric_limits<double>::infinity();
        double max_rotation_eigenvalue = 0.0;

        std::size_t zero_rotation_weights = 0;

        for (const auto& edge : dataset.edges) {

            RelativePoseMeasurement3 measurement =
                edge.measurement;

            const Eigen::Matrix3d Wr =
                edge.information.block<3, 3>(3, 3);

            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(Wr);

            require(
                eig.info() == Eigen::Success,
                "Rotational information eigendecomposition failed.");

            const double lambda_min =
                eig.eigenvalues().minCoeff();

            const double lambda_max =
                eig.eigenvalues().maxCoeff();

            require(
                lambda_min >= -1e-8,
                "Rotational information block is not positive semidefinite.");

            const double kappa = Wr.trace() / 6.0;

            require(
                std::isfinite(kappa) && kappa >= 0.0,
                "Invalid scalarized rotational weight.");

            measurement.kappa = kappa;

            min_kappa = std::min(min_kappa, kappa);
            max_kappa = std::max(max_kappa, kappa);

            min_rotation_eigenvalue =
                std::min(min_rotation_eigenvalue, lambda_min);

            max_rotation_eigenvalue =
                std::max(max_rotation_eigenvalue, lambda_max);

            if (kappa == 0.0) {
                ++zero_rotation_weights;
            }

            measurements.push_back(measurement);
        }

        // --------------------------------------------------------
        // 3. Assemble the complete weighted SE3 graph.
        // --------------------------------------------------------

        const auto assembly_start = Clock::now();

        const SparserSE3GraphAssembly assembly =
            assembleSparserSE3Graph(
                dataset.poses, measurements);

        const auto assembly_stop = Clock::now();

        // --------------------------------------------------------
        // 4. Translation variable-projection factorization.
        // --------------------------------------------------------

        const auto translation_start = Clock::now();

        const SparserSE3TranslationFactorization translation =
            factorizeSparserSE3Translations(
                assembly, measurements);

        const auto translation_stop = Clock::now();

        // --------------------------------------------------------
        // 5. Construct the reduced problem.
        // --------------------------------------------------------

        const auto reduced_start = Clock::now();

        const SparserSE3ReducedProblem problem =
            buildSparserSE3ReducedProblem(
                assembly, translation);

        const auto reduced_stop = Clock::now();

        // --------------------------------------------------------
        // 6. Initial graph and projected objective.
        // --------------------------------------------------------

        const Eigen::VectorXd X_initial =
            packSparserSE3GraphRotations(dataset.poses);

        const Eigen::VectorXd initial_input_residual =
            evaluateSparserSE3AmbientGraph(
                assembly, dataset.poses);

        const double initial_input_cost =
            initial_input_residual.squaredNorm();

        const double initial_projected_cost =
            evaluateSparserSE3ReducedSquaredCost(
                problem, X_initial);

        // --------------------------------------------------------
        // 7. Select rotational gauge anchors.
        // --------------------------------------------------------

        const std::vector<int> anchors =
            selectRotationAnchors(dataset, measurements);

        require(!anchors.empty(), "No rotational gauge anchors selected.");

        // --------------------------------------------------------
        // 8. Full nonlinear reduced RTR.
        // --------------------------------------------------------

        SparserSE3RTROptions options;

        options.max_iterations = 100;
        options.gradient_tolerance = 1e-7;

        options.initial_radius = 0.5;
        options.maximum_radius = 5.0;
        options.minimum_radius = 1e-12;

        options.fixed_rotation_poses = anchors;

        options.ptcg_options.max_iterations = 150;
        options.ptcg_options.relative_tolerance = 1e-4;
        options.ptcg_options.absolute_tolerance = 1e-10;

        options.use_regularized_cholesky_preconditioner =
            use_preconditioner;
        options.use_row_grouped_operator = use_v12_op;
        options.use_row_grouped_preconditioner = use_v12_precond;
        options.use_adaptive_ptcg_forcing = use_v13_forcing;
        options.forcing_max_tolerance = forcing_max_tol;

        options.preconditioner_max_condition_number = cond_target;

        cora_symforce::SparserSE3ProfileStats prof_stats{};
        cora_symforce::setActiveSparserSE3ProfileStats(&prof_stats);

        const auto optimize_start = Clock::now();

        const SparserSE3RTRResult result =
            optimizeSparserSE3RotationsRTR(
                problem, X_initial, options);

        const auto optimize_stop = Clock::now();
        cora_symforce::setActiveSparserSE3ProfileStats(nullptr);

        // --------------------------------------------------------
        // 9. Recover optimal translations.
        // --------------------------------------------------------

        const Eigen::VectorXd final_translations =
            recoverSparserSE3AnchorFixedTranslations(
                problem, result.rotations);

        // Construct final complete pose states.
        std::vector<Pose3State> final_poses = dataset.poses;

        for (std::size_t i = 0; i < n; ++i) {

            Eigen::Map<const Eigen::Matrix3d> R(
                result.rotations.data() +
                9 * static_cast<Eigen::Index>(i));

            final_poses[i].R = R;

            final_poses[i].t =
                final_translations.segment<3>(
                    3 * static_cast<Eigen::Index>(i));
        }

        // --------------------------------------------------------
        // 10. Independently evaluate final complete graph residual.
        // --------------------------------------------------------

        const Eigen::VectorXd final_full_residual =
            evaluateSparserSE3AmbientGraph(
                assembly, final_poses);

        const double final_full_cost =
            final_full_residual.squaredNorm();

        const double final_reduced_cost =
            evaluateSparserSE3ReducedSquaredCost(
                problem, result.rotations);

        const double reduced_full_cost_error =
            std::abs(final_full_cost - final_reduced_cost) /
            std::max(1.0, final_reduced_cost);

        require(
            reduced_full_cost_error < 1e-9,
            "Recovered translations do not reproduce the reduced objective.");

        double final_rotation_cost = 0.0;
        double final_translation_cost = 0.0;
        double max_orthogonality_error = 0.0;
        double max_determinant_error = 0.0;

        for (std::size_t e = 0; e < m; ++e) {

            const Eigen::Index offset =
                12 * static_cast<Eigen::Index>(e);

            final_rotation_cost +=
                final_full_residual.segment<9>(offset).squaredNorm();

            final_translation_cost +=
                final_full_residual.segment<3>(offset + 9).squaredNorm();
        }

        for (std::size_t i = 0; i < n; ++i) {

            const Eigen::Matrix3d& R = final_poses[i].R;

            max_orthogonality_error = std::max(
                max_orthogonality_error,
                (R.transpose() * R -
                 Eigen::Matrix3d::Identity()).norm());

            max_determinant_error = std::max(
                max_determinant_error,
                std::abs(R.determinant() - 1.0));
        }

        // --------------------------------------------------------
        // 11. Save optimized poses and weighting audit.
        // --------------------------------------------------------

        writePoseCsv(
            output_path, dataset,
            result.rotations, final_translations);

        writeWeightCsv(
            output_path + ".weights.csv",
            dataset, measurements);

        const double load_ms =
            milliseconds(load_start, load_stop);

        const double assembly_ms =
            milliseconds(assembly_start, assembly_stop);

        const double translation_ms =
            milliseconds(translation_start, translation_stop);

        const double reduced_ms =
            milliseconds(reduced_start, reduced_stop);

        const double optimization_ms =
            milliseconds(optimize_start, optimize_stop);

        const double total_ms =
            milliseconds(total_start, Clock::now());

        const double post_and_misc_ms = std::max(
            0.0,
            total_ms - (load_ms + assembly_ms + translation_ms +
                        reduced_ms + optimization_ms));

        double peak_rss_mb = 0.0;
        {
            std::ifstream status_in("/proc/self/status");
            std::string key;
            while (status_in >> key) {
                if (key == "VmHWM:") {
                    double kb = 0.0;
                    if (status_in >> kb) {
                        peak_rss_mb = kb / 1024.0;
                    }
                    break;
                }
            }
        }

        // --------------------------------------------------------
        // 12. Save summary.
        // --------------------------------------------------------

        const std::string summary_path =
            output_path + ".summary.txt";

        std::ofstream summary(summary_path);

        require(
            summary.is_open(),
            "Could not open experiment summary output.");

        summary << std::setprecision(17);

        summary
            << "FULL SE3 PARKING GARAGE EXPERIMENT\n\n"
            << "Dataset: " << input_path << '\n'
            << "Poses: " << n << '\n'
            << "Edges: " << m << '\n'
            << "Translation components: "
            << translation.num_components << '\n'
            << "Rotational gauge anchors: ";

        for (const int anchor : anchors) {
            summary << dataset.vertex_ids[
                static_cast<std::size_t>(anchor)] << ' ';
        }

        summary
            << "\n\nROTATIONAL WEIGHTING\n"
            << "Residual: sqrt(kappa) * vec(Rj - Ri * Rmeasurement)\n"
            << "Scalarization: kappa = trace(Omega_R) / 6\n"
            << "Exact original anisotropic rotational objective: NO\n"
            << "Minimum kappa: " << min_kappa << '\n'
            << "Maximum kappa: " << max_kappa << '\n'
            << "Zero rotational weights: " << zero_rotation_weights << '\n'
            << "Minimum rotational information eigenvalue: "
            << min_rotation_eigenvalue << '\n'
            << "Maximum rotational information eigenvalue: "
            << max_rotation_eigenvalue << '\n'

            << "\nOPTIMIZATION\n"
            << "Mode: "
            << (use_preconditioner ? "Cholesky preconditioned" : "identity")
            << '\n'
            << "Converged: " << result.converged << '\n'
            << "Status: " << result.status << '\n'
            << "RTR iterations: " << result.iterations << '\n'
            << "PTCG iterations: " << result.total_ptcg_iterations << '\n'
            << "Accepted steps: " << result.accepted_steps << '\n'
            << "Rejected steps: " << result.rejected_steps << '\n'
            << "Negative-curvature steps: " << result.negative_curvature_steps << '\n'
            << "Initial input-pose cost: " << initial_input_cost << '\n'
            << "Initial translation-projected cost: "
            << initial_projected_cost << '\n'
            << "Final reduced cost: " << final_reduced_cost << '\n'
            << "Final full residual cost: " << final_full_cost << '\n'
            << "Final rotational cost: " << final_rotation_cost << '\n'
            << "Final translational cost: " << final_translation_cost << '\n'
            << "Final Riemannian gradient norm: "
            << result.gradient_norm << '\n'
            << "Reduced/full cost relative error: "
            << reduced_full_cost_error << '\n'
            << "Maximum rotation orthogonality error: "
            << max_orthogonality_error << '\n'
            << "Maximum determinant error: "
            << max_determinant_error << '\n'

            << "\nTIMINGS (ms)\n"
            << "Dataset loading: " << load_ms << '\n'
            << "Graph assembly: " << assembly_ms << '\n'
            << "Translation factorization: " << translation_ms << '\n'
            << "Reduced problem construction: " << reduced_ms << '\n'
            << "Preconditioner setup: " << result.preconditioner_setup_ms << '\n'
            << "RTR loop: " << result.rtr_loop_ms << '\n'
            << "RTR optimization (total): " << optimization_ms << '\n'
            << "Recovery, validation & I/O: " << post_and_misc_ms << '\n'
            << "Total: " << total_ms << '\n'
            << "Peak RSS (MB): " << peak_rss_mb << '\n';

        if (use_preconditioner) {
            summary
                << "Preconditioner regularization: "
                << result.preconditioner_regularization << '\n'
                << "Preconditioner condition upper bound: "
                << result.preconditioner_condition_number_upper_bound
                << '\n';
        }

        summary.close();

        // --------------------------------------------------------
        // 13. Terminal report.
        // --------------------------------------------------------

        std::cout << std::scientific << std::setprecision(8);

        std::cout
            << "\n--- Dataset ---\n"
            << "Poses: " << n << '\n'
            << "Edges: " << m << '\n'
            << "Translation components: "
            << translation.num_components << '\n'
            << "Rotational anchors: " << anchors.size() << '\n'

            << "\n--- Scalarized rotational weights ---\n"
            << "kappa = trace(Omega_R)/6\n"
            << "Minimum: " << min_kappa << '\n'
            << "Maximum: " << max_kappa << '\n'
            << "Zero weights: " << zero_rotation_weights << '\n'

            << "\n--- Objective ---\n"
            << "Initial input-pose cost: "
            << initial_input_cost << '\n'
            << "Initial projected cost: "
            << initial_projected_cost << '\n'
            << "Final reduced cost: "
            << final_reduced_cost << '\n'
            << "Final full residual cost: "
            << final_full_cost << '\n'
            << "Final rotational cost: "
            << final_rotation_cost << '\n'
            << "Final translational cost: "
            << final_translation_cost << '\n'

            << "\n--- RTR ---\n"
            << "Converged: " << result.converged << '\n'
            << "Status: " << result.status << '\n'
            << "RTR iterations: " << result.iterations << '\n'
            << "PTCG iterations: " << result.total_ptcg_iterations << '\n'
            << "Accepted steps: " << result.accepted_steps << '\n'
            << "Rejected steps: " << result.rejected_steps << '\n'
            << "Negative-curvature steps: " << result.negative_curvature_steps << '\n'
            << "Final gradient norm: "
            << result.gradient_norm << '\n'

            << "\n--- Numerical validation ---\n"
            << "Reduced/full objective error: "
            << reduced_full_cost_error << '\n'
            << "Maximum orthogonality error: "
            << max_orthogonality_error << '\n'
            << "Maximum determinant error: "
            << max_determinant_error << '\n'

            << "\n--- Timings ---\n"
            << "Loading: " << load_ms << " ms\n"
            << "Assembly: " << assembly_ms << " ms\n"
            << "Translation factorization: " << translation_ms << " ms\n"
            << "Reduced construction: " << reduced_ms << " ms\n"
            << "Preconditioner setup: " << result.preconditioner_setup_ms << " ms\n"
            << "RTR loop: " << result.rtr_loop_ms << " ms\n"
            << "RTR optimization (total): " << optimization_ms << " ms\n"
            << "Recovery, validation & I/O: " << post_and_misc_ms << " ms\n"
            << "Total: " << total_ms << " ms\n"
            << "Peak RSS: " << peak_rss_mb << " MB\n"

            << "\n--- V1.1 Granular Profile ---\n"
            << "Qc * v            : " << prof_stats.qcv_calls << " calls | " << (prof_stats.qcv_us / 1000.0) << " ms ("
            << (prof_stats.qcv_calls ? prof_stats.qcv_us / prof_stats.qcv_calls : 0.0) << " us/call)\n"
            << "B^T * v           : " << prof_stats.btv_calls << " calls | " << (prof_stats.btv_us / 1000.0) << " ms ("
            << (prof_stats.btv_calls ? prof_stats.btv_us / prof_stats.btv_calls : 0.0) << " us/call)\n"
            << "L_scalar solve    : " << prof_stats.trans_solve_calls << " calls | " << (prof_stats.trans_solve_us / 1000.0) << " ms ("
            << (prof_stats.trans_solve_calls ? prof_stats.trans_solve_us / prof_stats.trans_solve_calls : 0.0) << " us/call)\n"
            << "B * z             : " << prof_stats.bz_calls << " calls | " << (prof_stats.bz_us / 1000.0) << " ms ("
            << (prof_stats.bz_calls ? prof_stats.bz_us / prof_stats.bz_calls : 0.0) << " us/call)\n"
            << "Reduced Op Sum    : " << ((prof_stats.qcv_us + prof_stats.btv_us + prof_stats.trans_solve_us + prof_stats.bz_us) / 1000.0) << " ms\n"
            << "Riemannian HVP    : " << prof_stats.hessian_op_calls << " calls | " << (prof_stats.hessian_op_total_us / 1000.0) << " ms ("
            << (prof_stats.hessian_op_calls ? prof_stats.hessian_op_total_us / prof_stats.hessian_op_calls : 0.0) << " us/call)\n"
            << "Precond Solve     : " << prof_stats.precond_apply_calls << " calls | " << (prof_stats.precond_solve_us / 1000.0) << " ms ("
            << (prof_stats.precond_apply_calls ? prof_stats.precond_solve_us / prof_stats.precond_apply_calls : 0.0) << " us/call)\n"
            << "Precond TangProj  : " << prof_stats.precond_apply_calls << " calls | " << (prof_stats.precond_proj_us / 1000.0) << " ms ("
            << (prof_stats.precond_apply_calls ? prof_stats.precond_proj_us / prof_stats.precond_apply_calls : 0.0) << " us/call)\n"
            << "pTCG Subproblems  : " << prof_stats.ptcg_subproblems << " (total iters=" << prof_stats.ptcg_total_iters << ")\n"
            << "pTCG Exits        : converged=" << prof_stats.ptcg_exit_converged
            << ", tr_boundary=" << prof_stats.ptcg_exit_tr_boundary
            << ", neg_curv=" << prof_stats.ptcg_exit_neg_curv
            << ", max_iters=" << prof_stats.ptcg_exit_max_iters
            << ", other=" << prof_stats.ptcg_exit_other << "\n"

            << "\n--- Output files ---\n"
            << output_path << '\n'
            << output_path << ".weights.csv\n"
            << summary_path << '\n'
            << "\nFull Garage experiment completed.\n"
            << "=================================================\n";

        // A finite completed run is useful even if the iteration
        // limit is reached. Convergence status is reported explicitly.
        return 0;

    } catch (const std::exception& error) {
        std::cerr << "\nGARAGE EXPERIMENT FAILED: "
                  << error.what() << '\n';
        return 1;
    }
}
