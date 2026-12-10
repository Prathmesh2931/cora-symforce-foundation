#include "cora_symforce/sparser_varpro_se3_g2o_dataset.hpp"
#include "cora_symforce/sparser_varpro_se3_graph.hpp"
#include "cora_symforce/sparser_varpro_se3_manifold.hpp"
#include "cora_symforce/sparser_varpro_se3_reduced.hpp"
#include "cora_symforce/sparser_varpro_se3_rtr.hpp"
#include "cora_symforce/sparser_varpro_se3_translation.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <filesystem>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cora_symforce;

struct BenchmarkRow {
    std::string dataset;
    int num_poses = 0;
    int num_edges = 0;
    unsigned int seed = 0;
    int rank = 3;
    bool converged = false;
    double lifted_cost = 0.0;
    double schur_so3_cost = 0.0;
    double rounded_so3_cost = 0.0;
    double ambient_gap = 0.0;
    double rel_ambient_gap = 0.0;
    double grad_norm = 0.0;
    int outer_iters = 0;
    int ptcg_iters = 0;
    long long nnz_l_bar = 0;
    double dataset_setup_ms = 0.0;
    double rtr_ms = 0.0;
    double lifted_to_1pct_ms = -1.0;
    double rounded_to_1pct_ms = -1.0;
    double tol_1e3_ms = -1.0;
    double tol_1e3_so3 = -1.0;
    double tol_1e5_ms = -1.0;
    double tol_1e5_so3 = -1.0;
    double tol_1e7_ms = -1.0;
    double tol_1e7_so3 = -1.0;
    double tol_1e9_ms = -1.0;
    double tol_1e9_so3 = -1.0;
    double total_ms = 0.0;
    std::vector<double> cost_history;
    std::vector<double> rounded_cost_history;
    std::vector<double> iteration_elapsed_ms;
    std::vector<double> post_step_gradient_norm_history;
};

double computeMedian(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2;
    if (values.size() % 2 == 1) {
        return values[mid];
    }
    return 0.5 * (values[mid - 1] + values[mid]);
}

std::string basenameNoExt(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    std::string name = (slash == std::string::npos) ? path : path.substr(slash + 1);
    if (name.size() > 4 && name.substr(name.size() - 4) == ".g2o") {
        name = name.substr(0, name.size() - 4);
    }
    return name;
}

std::vector<int> parseRanks(const std::string& spec) {
    std::vector<int> ranks;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            const int r = std::stoi(item);
            if (r < 3 || r > 5) {
                throw std::invalid_argument("Ranks must be in {3, 4, 5}.");
            }
            ranks.push_back(r);
        }
    }
    if (ranks.empty()) {
        throw std::invalid_argument("At least one rank must be specified.");
    }
    return ranks;
}

Eigen::VectorXd recoverFullGlobalTranslations(
    const SparserSE3GraphAssembly& assembly,
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc_so3) {
    const Eigen::VectorXd rhs = problem.B.transpose() * Xc_so3;
    const Eigen::VectorXd q =
        -solveSparserSE3TranslationMetric(problem.translation, rhs);
    const int n = problem.translation.num_poses;
    Eigen::VectorXd Xf = Eigen::VectorXd::Zero(3 * n);

    int max_rc = -1;
    for (int rc : problem.translation.reduced_col_by_pose) {
        max_rc = std::max(max_rc, rc);
    }
    const int stride = (max_rc >= 0 && max_rc == q.size() - 3) ? 1 : 3;

    for (int p = 0; p < n; ++p) {
        const int rc =
            problem.translation.reduced_col_by_pose[static_cast<std::size_t>(p)];
        if (rc >= 0) {
            Xf.segment<3>(3 * p) = q.segment<3>(stride * rc);
        }
    }

    const double err = (assembly.Af * Xf - problem.translation.C * q).norm();
    if (err > 1e-8) {
        throw std::runtime_error(
            "Global translation reconstruction mismatch: " + std::to_string(err));
    }
    return Xf;
}

void exportTrajectoryAndEdges(
    const std::string& export_dir,
    const std::string& ds_name,
    unsigned int seed,
    int rank,
    const Eigen::VectorXd& Xc_so3,
    const Eigen::VectorXd& Xf,
    const std::vector<RelativePoseMeasurement3>& measurements) {
    namespace fs = std::filesystem;
    fs::create_directories(export_dir);

    const std::string pose_file =
        export_dir + "/" + ds_name + "_seed" + std::to_string(seed) +
        "_rank" + std::to_string(rank) + "_poses.csv";
    std::ofstream pout(pose_file);
    pout << "pose_id,tx,ty,tz,qw,qx,qy,qz\n";
    const int n = static_cast<int>(Xf.size() / 3);
    for (int i = 0; i < n; ++i) {
        Eigen::Map<const Eigen::Matrix3d> R(Xc_so3.data() + 9 * i);
        const Eigen::Quaterniond quat(R);
        pout << i << ","
             << std::setprecision(10) << Xf[3 * i + 0] << ","
             << std::setprecision(10) << Xf[3 * i + 1] << ","
             << std::setprecision(10) << Xf[3 * i + 2] << ","
             << std::setprecision(10) << quat.w() << ","
             << std::setprecision(10) << quat.x() << ","
             << std::setprecision(10) << quat.y() << ","
             << std::setprecision(10) << quat.z() << "\n";
    }

    const std::string edge_file = export_dir + "/" + ds_name + "_edges.csv";
    if (!fs::exists(edge_file)) {
        std::ofstream eout(edge_file);
        eout << "i,j,is_loop\n";
        for (const auto& m : measurements) {
            const int is_loop =
                (std::abs(static_cast<long>(m.j) - static_cast<long>(m.i)) > 1) ? 1 : 0;
            eout << m.i << "," << m.j << "," << is_loop << "\n";
        }
    }
}

double computeFullAmbientSE3Cost(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc_so3) {
    const Eigen::VectorXd rhs = problem.B.transpose() * Xc_so3;
    const Eigen::VectorXd q =
        -solveSparserSE3TranslationMetric(problem.translation, rhs);
    const Eigen::VectorXd residual =
        problem.Ac * Xc_so3 + problem.translation.C * q;
    return residual.squaredNorm();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int num_seeds = 1;
        unsigned int start_seed = 42;
        std::vector<int> ranks = {3, 4, 5};
        std::string csv_path;
        std::string export_dir;
        std::vector<std::string> datasets;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--seeds" && i + 1 < argc) {
                num_seeds = std::stoi(argv[++i]);
            } else if (arg == "--ranks" && i + 1 < argc) {
                ranks = parseRanks(argv[++i]);
            } else if (arg == "--start-seed" && i + 1 < argc) {
                start_seed = static_cast<unsigned int>(std::stoul(argv[++i]));
            } else if (arg == "--csv" && i + 1 < argc) {
                csv_path = argv[++i];
            } else if (arg == "--export-dir" && i + 1 < argc) {
                export_dir = argv[++i];
            } else {
                datasets.push_back(arg);
            }
        }

        if (datasets.empty()) {
            const std::vector<std::string> defaults = {
                "data/se3/parking-garage.g2o",
                "data/se3/sphere2500.g2o",
                "data/se3/torus3D.g2o",
                "data/se3/cubicle.g2o",
                "data/se3/rim.g2o",
                "data/se3/grid3D.g2o"
            };
            for (const auto& path : defaults) {
                std::ifstream f(path);
                if (f.is_open()) {
                    datasets.push_back(path);
                }
            }
        }

        if (datasets.empty()) {
            throw std::runtime_error("No .g2o datasets found.");
        }

        std::cout << "\n==============================================================================================================================================================\n";
        std::cout << std::left
                  << std::setw(16) << "Dataset"
                  << std::right
                  << std::setw(6) << "N"
                  << std::setw(7) << "M"
                  << std::setw(6) << "Seed"
                  << std::setw(5) << "Rank"
                  << std::setw(6) << "Conv"
                  << std::setw(14) << "LiftedCost"
                  << std::setw(14) << "RoundedSO3"
                  << std::setw(12) << "AmbientGap"
                  << std::setw(11) << "GradNorm"
                  << std::setw(7) << "OutIt"
                  << std::setw(8) << "PTCG"
                  << std::setw(11) << "RTR(ms)"
                  << std::setw(11) << "1%Gap(ms)"
                  << std::setw(11) << "Total(ms)"
                  << "\n";
        std::cout << "--------------------------------------------------------------------------------------------------------------------------------------------------------------\n";

        std::vector<BenchmarkRow> all_rows;
        std::map<std::string, double> best_cost_by_dataset;

        for (const auto& path : datasets) {
            SparserSE3G2oLoadOptions load_opts;
            load_opts.allow_trace_projected_weights = true;
            const SparserSE3G2oDataset dataset =
                loadSparserSE3G2oDataset(path, load_opts);

            std::vector<RelativePoseMeasurement3> measurements;
            measurements.reserve(dataset.edges.size());
            for (const auto& edge : dataset.edges) {
                measurements.push_back(edge.measurement);
            }

            const auto setup_start = std::chrono::steady_clock::now();
            const SparserSE3GraphAssembly assembly =
                assembleSparserSE3Graph(dataset.poses, measurements);
            const SparserSE3TranslationFactorization translation =
                factorizeSparserSE3Translations(assembly, measurements);
            const SparserSE3ReducedProblem problem =
                buildSparserSE3ReducedProblem(assembly, translation);
            const char* cholmod_env = std::getenv("CORA_USE_CHOLMOD");
            const bool use_cholmod = (cholmod_env != nullptr && std::string(cholmod_env) == "1");
            const SparserSE3RowGroupedCholeskyPreconditioner row_grouped_preconditioner =
                buildSparserSE3RowGroupedCholeskyPreconditioner(problem, 1e8, use_cholmod);
            const auto setup_stop = std::chrono::steady_clock::now();

            const double dataset_setup_ms =
                std::chrono::duration<double, std::milli>(setup_stop - setup_start).count();
            const long long nnz_l_bar = row_grouped_preconditioner.factorNonZeros();

            const int n = problem.translation.num_poses;
            const int m = problem.translation.num_edges;
            const std::string ds_name = basenameNoExt(path);

            std::cout << "[SETUP] " << ds_name
                      << " | One-time Setup (Assemble+Lt+KKT_LLT): "
                      << std::fixed << std::setprecision(1) << dataset_setup_ms << " ms"
                      << " | nnz(L_bar): " << nnz_l_bar << "\n";

            for (int s = 0; s < num_seeds; ++s) {
                const unsigned int seed = static_cast<unsigned int>(start_seed + s);

                for (const int D : ranks) {
                    const Eigen::VectorXd Y0_stiefel =
                        sampleRandomSparserSE3Stiefel(n, D, seed, true);
                    const Eigen::VectorXd X0 =
                        (D == 3) ? roundSparserSE3StiefelToSO3(Y0_stiefel, 3)
                                 : Y0_stiefel;

                    SparserSE3RTROptions opts;
                    opts.stiefel_rank = D;
                    opts.max_iterations = (n <= 5500) ? 350 : 250;
                    opts.gradient_tolerance = 2e-9 * std::sqrt(static_cast<double>(n));
                    opts.relative_gradient_tolerance = 1e-9;
                    opts.initial_radius = 1.0;
                    opts.maximum_radius = 100.0;
                    opts.preconditioner_max_condition_number = 1e8;
                    opts.use_row_grouped_operator = true;
                    opts.use_regularized_cholesky_preconditioner = true;
                    opts.use_row_grouped_preconditioner = true;
                    opts.use_cholmod_preconditioner = use_cholmod;
                    opts.prebuilt_row_grouped_preconditioner = &row_grouped_preconditioner;
                    opts.use_adaptive_ptcg_forcing = true;
                    opts.forcing_max_tolerance = 0.35;
                    opts.record_rounded_rotations_history = true;

                    const auto t_start = std::chrono::steady_clock::now();
                    const SparserSE3RTRResult res =
                        optimizeSparserSE3RotationsRTR(problem, X0, opts);
                    const auto t_stop = std::chrono::steady_clock::now();

                    const double wall_ms =
                        std::chrono::duration<double, std::milli>(t_stop - t_start).count();

                    const Eigen::VectorXd rounded_so3 =
                        (D == 3) ? res.rotations
                                 : roundSparserSE3StiefelToSO3(res.rotations, D);

                    const double schur_cost =
                        evaluateSparserSE3ReducedSquaredCostRankD(problem, rounded_so3, 3);
                    const double ambient_cost =
                        computeFullAmbientSE3Cost(problem, rounded_so3);
                    const double ambient_gap =
                        std::abs(ambient_cost - schur_cost);
                    const double rel_ambient_gap =
                        ambient_gap / std::max(1e-12, ambient_cost);

                    if (!export_dir.empty()) {
                        const Eigen::VectorXd Xf =
                            recoverFullGlobalTranslations(assembly, problem, rounded_so3);
                        exportTrajectoryAndEdges(
                            export_dir, ds_name, seed, D, rounded_so3, Xf, measurements);
                    }

                    BenchmarkRow row;
                    row.dataset = ds_name;
                    row.num_poses = n;
                    row.num_edges = m;
                    row.seed = seed;
                    row.rank = D;
                    row.converged = res.converged;
                    row.lifted_cost = res.final_cost;
                    row.schur_so3_cost = schur_cost;
                    row.rounded_so3_cost = ambient_cost;
                    row.ambient_gap = ambient_gap;
                    row.rel_ambient_gap = rel_ambient_gap;
                    row.grad_norm = res.gradient_norm;
                    row.outer_iters = res.iterations;
                    row.ptcg_iters = res.total_ptcg_iterations;
                    row.nnz_l_bar = nnz_l_bar;
                    row.dataset_setup_ms = dataset_setup_ms;
                    row.rtr_ms = res.rtr_loop_ms;
                    row.total_ms = wall_ms;
                    row.cost_history = res.cost_history;
                    for (const auto& r_so3 : res.rounded_rotations_history) row.rounded_cost_history.push_back(computeFullAmbientSE3Cost(problem, r_so3));
                    row.iteration_elapsed_ms = res.iteration_elapsed_ms;
                    row.post_step_gradient_norm_history = res.post_step_gradient_norm_history;

                    const std::size_t hlen = std::min({
                        row.post_step_gradient_norm_history.size(),
                        row.iteration_elapsed_ms.size(),
                        row.rounded_cost_history.size()
                    });
                    for (std::size_t k = 0; k < hlen; ++k) {
                        const double g = row.post_step_gradient_norm_history[k];
                        const double t_ms = row.iteration_elapsed_ms[k];
                        const double c_so3 = row.rounded_cost_history[k];
                        if (row.tol_1e3_ms < 0.0 && g <= 1e-3) { row.tol_1e3_ms = t_ms; row.tol_1e3_so3 = c_so3; }
                        if (row.tol_1e5_ms < 0.0 && g <= 1e-5) { row.tol_1e5_ms = t_ms; row.tol_1e5_so3 = c_so3; }
                        if (row.tol_1e7_ms < 0.0 && g <= 1e-7) { row.tol_1e7_ms = t_ms; row.tol_1e7_so3 = c_so3; }
                        if (row.tol_1e9_ms < 0.0 && g <= 1e-9) { row.tol_1e9_ms = t_ms; row.tol_1e9_so3 = c_so3; }
                    }
                    all_rows.push_back(row);

                    auto it = best_cost_by_dataset.find(ds_name);
                    if (it == best_cost_by_dataset.end()) {
                        best_cost_by_dataset[ds_name] = ambient_cost;
                    } else {
                        it->second = std::min(it->second, ambient_cost);
                    }

                    std::cout << std::left
                              << std::setw(16) << row.dataset
                              << std::right
                              << std::setw(6) << row.num_poses
                              << std::setw(7) << row.num_edges
                              << std::setw(6) << row.seed
                              << std::setw(5) << row.rank
                              << std::setw(6) << (row.converged ? "Y" : "N")
                              << std::setw(14) << std::fixed << std::setprecision(5) << row.lifted_cost
                              << std::setw(14) << std::fixed << std::setprecision(5) << row.rounded_so3_cost
                              << std::setw(12) << std::scientific << std::setprecision(2) << row.rel_ambient_gap
                              << std::setw(11) << std::scientific << std::setprecision(2) << row.grad_norm
                              << std::setw(7) << row.outer_iters
                              << std::setw(8) << row.ptcg_iters
                              << std::setw(11) << std::fixed << std::setprecision(1) << row.rtr_ms
                              << std::setw(11) << std::fixed << std::setprecision(1) << row.total_ms
                              << "\n";
                }
            }
        }

        for (auto& r : all_rows) {
            const double target_1pct = 1.01 * best_cost_by_dataset[r.dataset];
            const std::size_t llen = std::min(r.cost_history.size(), r.iteration_elapsed_ms.size());
            for (std::size_t k = 0; k < llen; ++k) {
                if (r.cost_history[k] <= target_1pct) {
                    r.lifted_to_1pct_ms = r.iteration_elapsed_ms[k];
                    break;
                }
            }
            const std::size_t rlen = std::min(r.rounded_cost_history.size(), r.iteration_elapsed_ms.size());
            for (std::size_t k = 0; k < rlen; ++k) {
                if (r.rounded_cost_history[k] <= target_1pct) {
                    r.rounded_to_1pct_ms = r.iteration_elapsed_ms[k];
                    break;
                }
            }
        }

        std::cout << "\n======================================================================================================================================================\n";
        std::cout << "AGGREGATED MEDIAN SUMMARY BY DATASET & STIEFEL RANK (GLOBAL-BEST ANCHORED)\n";
        std::cout << "======================================================================================================================================================\n";
        std::cout << std::left
                  << std::setw(16) << "Dataset"
                  << std::right
                  << std::setw(5) << "Rank"
                  << std::setw(9) << "GlobOpt"
                  << std::setw(14) << "MedSO3Cost"
                  << std::setw(12) << "MaxRelGap"
                  << std::setw(11) << "Setup(ms)"
                  << std::setw(9) << "MedOutIt"
                  << std::setw(9) << "MedPTCG"
                  << std::setw(11) << "MedRTRms"
                  << std::setw(12) << "MedLift1%"
                  << std::setw(12) << "MedRnd1%"
                  << "\n";
        std::cout << "------------------------------------------------------------------------------------------------------------------------------------------------------\n";

        for (const auto& path : datasets) {
            const std::string ds_name = basenameNoExt(path);
            const double best_ref = best_cost_by_dataset[ds_name];
            for (const int D : ranks) {
                int count = 0;
                int glob_hits = 0;
                double setup_ms = 0.0;
                double max_rel_gap = 0.0;
                std::vector<double> so3_vals, out_vals, ptcg_vals, rtr_vals, lift1_vals, rnd1_vals;

                for (const auto& r : all_rows) {
                    if (r.dataset == ds_name && r.rank == D) {
                        ++count;
                        setup_ms = r.dataset_setup_ms;
                        max_rel_gap = std::max(max_rel_gap, r.rel_ambient_gap);
                        so3_vals.push_back(r.rounded_so3_cost);
                        out_vals.push_back(static_cast<double>(r.outer_iters));
                        ptcg_vals.push_back(static_cast<double>(r.ptcg_iters));
                        rtr_vals.push_back(r.rtr_ms);
                        if (r.lifted_to_1pct_ms >= 0.0) lift1_vals.push_back(r.lifted_to_1pct_ms);
                        if (r.rounded_to_1pct_ms >= 0.0) rnd1_vals.push_back(r.rounded_to_1pct_ms);
                        if (r.rounded_so3_cost <= best_ref * (1.0 + 1e-4) + 1e-6) {
                            ++glob_hits;
                        }
                    }
                }
                if (count == 0) continue;

                std::cout << std::left
                          << std::setw(16) << ds_name
                          << std::right
                          << std::setw(5) << D
                          << std::setw(6) << glob_hits << "/" << count
                          << std::setw(14) << std::fixed << std::setprecision(5) << computeMedian(so3_vals)
                          << std::setw(12) << std::scientific << std::setprecision(2) << max_rel_gap
                          << std::setw(11) << std::fixed << std::setprecision(1) << setup_ms
                          << std::setw(9) << std::fixed << std::setprecision(1) << computeMedian(out_vals)
                          << std::setw(9) << std::fixed << std::setprecision(1) << computeMedian(ptcg_vals)
                          << std::setw(11) << std::fixed << std::setprecision(1) << computeMedian(rtr_vals);
                if (static_cast<int>(lift1_vals.size()) == count) {
                    std::cout << std::setw(12) << std::fixed << std::setprecision(1) << computeMedian(lift1_vals);
                } else {
                    std::cout << std::setw(12) << "N/A";
                }
                if (static_cast<int>(rnd1_vals.size()) == count) {
                    std::cout << std::setw(12) << std::fixed << std::setprecision(1) << computeMedian(rnd1_vals);
                } else {
                    std::cout << std::setw(12) << "N/A";
                }
                std::cout << "\n";
            }
        }

        std::cout << "\n==================================================================================================================================\n";
        std::cout << "GRADIENT TOLERANCE SWEEP AT D=5 (MEDIAN ELAPSED RTR ms & MEDIAN ROUNDED SO(3) COST)\n";
        std::cout << "==================================================================================================================================\n";
        std::cout << std::left
                  << std::setw(16) << "Dataset"
                  << std::right
                  << std::setw(11) << "1e-3(ms)"
                  << std::setw(14) << "1e-3(SO3)"
                  << std::setw(11) << "1e-5(ms)"
                  << std::setw(14) << "1e-5(SO3)"
                  << std::setw(11) << "1e-7(ms)"
                  << std::setw(14) << "1e-7(SO3)"
                  << std::setw(11) << "Final(ms)"
                  << std::setw(14) << "Final(SO3)"
                  << "\n";
        std::cout << "----------------------------------------------------------------------------------------------------------------------------------\n";

        for (const auto& path : datasets) {
            const std::string ds_name = basenameNoExt(path);
            std::vector<double> t3, c3, t5, c5, t7, c7, tf, cf;
            for (const auto& r : all_rows) {
                if (r.dataset == ds_name && r.rank == 5) {
                    if (r.tol_1e3_ms >= 0.0) { t3.push_back(r.tol_1e3_ms); c3.push_back(r.tol_1e3_so3); }
                    if (r.tol_1e5_ms >= 0.0) { t5.push_back(r.tol_1e5_ms); c5.push_back(r.tol_1e5_so3); }
                    if (r.tol_1e7_ms >= 0.0) { t7.push_back(r.tol_1e7_ms); c7.push_back(r.tol_1e7_so3); }
                    tf.push_back(r.rtr_ms);
                    cf.push_back(r.rounded_so3_cost);
                }
            }
            if (tf.empty()) continue;
            std::cout << std::left << std::setw(16) << ds_name << std::right
                      << std::setw(11) << std::fixed << std::setprecision(1) << (t3.empty() ? -1.0 : computeMedian(t3))
                      << std::setw(14) << std::fixed << std::setprecision(5) << (c3.empty() ? -1.0 : computeMedian(c3))
                      << std::setw(11) << std::fixed << std::setprecision(1) << (t5.empty() ? -1.0 : computeMedian(t5))
                      << std::setw(14) << std::fixed << std::setprecision(5) << (c5.empty() ? -1.0 : computeMedian(c5))
                      << std::setw(11) << std::fixed << std::setprecision(1) << (t7.empty() ? -1.0 : computeMedian(t7))
                      << std::setw(14) << std::fixed << std::setprecision(5) << (c7.empty() ? -1.0 : computeMedian(c7))
                      << std::setw(11) << std::fixed << std::setprecision(1) << computeMedian(tf)
                      << std::setw(14) << std::fixed << std::setprecision(5) << computeMedian(cf)
                      << "\n";
        }

        if (!csv_path.empty()) {
            std::ofstream out(csv_path);
            if (!out.is_open()) {
                throw std::runtime_error("Failed to open CSV output: " + csv_path);
            }
            out << "dataset,num_poses,num_edges,seed,rank,converged,lifted_cost,schur_so3_cost,rounded_so3_cost,ambient_gap,rel_ambient_gap,grad_norm,outer_iters,ptcg_iters,nnz_l_bar,dataset_setup_ms,rtr_ms,lifted_to_1pct_ms,rounded_to_1pct_ms,tol_1e3_ms,tol_1e3_so3,tol_1e5_ms,tol_1e5_so3,tol_1e7_ms,tol_1e7_so3,tol_1e9_ms,tol_1e9_so3,total_ms\n";
            for (const auto& r : all_rows) {
                out << r.dataset << ","
                    << r.num_poses << ","
                    << r.num_edges << ","
                    << r.seed << ","
                    << r.rank << ","
                    << (r.converged ? 1 : 0) << ","
                    << std::setprecision(12) << r.lifted_cost << ","
                    << std::setprecision(12) << r.schur_so3_cost << ","
                    << std::setprecision(12) << r.rounded_so3_cost << ","
                    << std::setprecision(12) << r.ambient_gap << ","
                    << std::setprecision(12) << r.rel_ambient_gap << ","
                    << std::setprecision(12) << r.grad_norm << ","
                    << r.outer_iters << ","
                    << r.ptcg_iters << ","
                    << r.nnz_l_bar << ","
                    << std::setprecision(6) << r.dataset_setup_ms << ","
                    << std::setprecision(6) << r.rtr_ms << ","
                    << std::setprecision(6) << r.lifted_to_1pct_ms << ","
                    << std::setprecision(6) << r.rounded_to_1pct_ms << ","
                    << std::setprecision(6) << r.tol_1e3_ms << ","
                    << std::setprecision(12) << r.tol_1e3_so3 << ","
                    << std::setprecision(6) << r.tol_1e5_ms << ","
                    << std::setprecision(12) << r.tol_1e5_so3 << ","
                    << std::setprecision(6) << r.tol_1e7_ms << ","
                    << std::setprecision(12) << r.tol_1e7_so3 << ","
                    << std::setprecision(6) << r.tol_1e9_ms << ","
                    << std::setprecision(12) << r.tol_1e9_so3 << ","
                    << std::setprecision(6) << r.total_ms << "\n";
            }
            std::cout << "\n[OK] Wrote CSV results to: " << csv_path << "\n";
        }

        return 0;
    } catch (const std::exception& err) {
        std::cerr << "BENCHMARK ERROR: " << err.what() << "\n";
        return 1;
    }
}
