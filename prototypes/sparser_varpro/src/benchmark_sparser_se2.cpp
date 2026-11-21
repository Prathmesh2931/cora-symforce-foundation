#include "cora_symforce/sparser_varpro_g2o_dataset.hpp"

#include "cora_symforce/sparser_varpro_se2_graph.hpp"
#include "cora_symforce/sparser_varpro_se2_translation.hpp"
#include "cora_symforce/sparser_varpro_se2_reduced.hpp"
#include "cora_symforce/sparser_varpro_rtr.hpp"

#include <Eigen/Core>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cora_symforce;

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMilliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - start).count();
}

Eigen::VectorXd packRotations(
    const std::vector<Pose2State>& poses) {

    Eigen::VectorXd Xc(
        4 * static_cast<Eigen::Index>(poses.size()));

    for (std::size_t i = 0; i < poses.size(); ++i) {
        Eigen::Map<Eigen::Matrix2d>(
            Xc.data() + 4 * static_cast<Eigen::Index>(i)) =
                poses[i].R;
    }

    return Xc;
}

std::string csvQuote(const std::string& value) {
    std::string escaped;

    for (char c : value) {
        if (c == '"') {
            escaped += "\"\"";
        } else {
            escaped += c;
        }
    }

    return "\"" + escaped + "\"";
}

std::string datasetName(const std::string& path) {
    const std::size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

void appendCsv(
    const std::string& path,
    const std::string& dataset,
    const std::string& mode,
    const SparserSE2G2ODataset& input,
    const SparserSE2RTRResult& result,
    double load_ms,
    double preprocess_ms,
    double optimize_ms,
    double recovery_ms,
    double residual_consistency_error) {

    std::ifstream existing(path);
    const bool write_header = !existing.good() || existing.peek() == EOF;
    existing.close();

    std::ofstream output(path, std::ios::app);
    if (!output) {
        throw std::runtime_error("Could not open CSV output: " + path);
    }

    if (write_header) {
        output
            << "dataset,mode,poses,edges,"
            << "initial_cost,final_cost,gradient_norm,"
            << "rtr_iterations,accepted_steps,rejected_steps,"
            << "total_ptcg_iterations,converged,status,"
            << "load_ms,preprocess_ms,optimize_ms,recovery_ms,total_ms,"
            << "residual_consistency_relative_error\n";
    }

    const double total_ms =
        load_ms + preprocess_ms + optimize_ms + recovery_ms;

    output << std::setprecision(17)
           << csvQuote(dataset) << ","
           << mode << ","
           << input.initial_poses.size() << ","
           << input.measurements.size() << ","
           << result.initial_cost << ","
           << result.final_cost << ","
           << result.gradient_norm << ","
           << result.iterations << ","
           << result.accepted_steps << ","
           << result.rejected_steps << ","
           << result.total_ptcg_iterations << ","
           << (result.converged ? 1 : 0) << ","
           << csvQuote(result.status) << ","
           << load_ms << ","
           << preprocess_ms << ","
           << optimize_ms << ","
           << recovery_ms << ","
           << total_ms << ","
           << residual_consistency_error << "\n";
}

void runConfiguration(
    const SparserSE2G2ODataset& input,
    const SparserSE2GraphAssembly& graph,
    const SparserSE2ReducedProblem& problem,
    const Eigen::VectorXd& initial_rotations,
    const std::string& mode,
    const std::string& csv_path,
    double load_ms,
    double preprocess_ms) {

    SparserSE2RTROptions options;
    options.max_iterations = 200;
    options.gradient_tolerance = 1e-7;
    options.initial_radius = 0.5;
    options.maximum_radius = 100.0;
    options.ptcg_options.max_iterations = 100;
    options.ptcg_options.relative_tolerance = 1e-5;

    options.use_regularized_cholesky_preconditioner =
        (mode == "cholesky");

    const auto optimize_start = Clock::now();

    const SparserSE2RTRResult result =
        optimizeSparserSE2RotationsRTR(
            problem, initial_rotations, options);

    const double optimize_ms =
        elapsedMilliseconds(optimize_start);

    const auto recovery_start = Clock::now();

    const Eigen::VectorXd recovered_translations =
        recoverSparserSE2AnchorFixedTranslations(
            problem, result.rotations);

    const Eigen::VectorXd ambient_residual =
        graph.Ac * result.rotations +
        graph.Af * recovered_translations;

    const double recovered_full_cost =
        ambient_residual.squaredNorm();

    const double reduced_cost =
        evaluateSparserSE2ReducedSquaredCost(
            problem, result.rotations);

    const double consistency_error =
        std::abs(recovered_full_cost - reduced_cost) /
        std::max(1.0, std::abs(reduced_cost));

    const double recovery_ms =
        elapsedMilliseconds(recovery_start);

    appendCsv(
        csv_path,
        datasetName(input.source_path),
        mode,
        input,
        result,
        load_ms,
        preprocess_ms,
        optimize_ms,
        recovery_ms,
        consistency_error);

    const double total_ms =
        load_ms + preprocess_ms + optimize_ms + recovery_ms;

    std::cout << "\n[" << mode << "] "
              << datasetName(input.source_path) << "\n"
              << "  Poses / edges:      "
              << input.initial_poses.size() << " / "
              << input.measurements.size() << "\n"
              << "  Initial cost:       "
              << result.initial_cost << "\n"
              << "  Final cost:         "
              << result.final_cost << "\n"
              << "  Gradient norm:      "
              << result.gradient_norm << "\n"
              << "  RTR iterations:     "
              << result.iterations << "\n"
              << "  Accepted/rejected:  "
              << result.accepted_steps << " / "
              << result.rejected_steps << "\n"
              << "  Total pTCG iters:   "
              << result.total_ptcg_iterations << "\n"
              << "  Status:             "
              << result.status << "\n"
              << "  Load:               "
              << load_ms << " ms\n"
              << "  Preprocess:         "
              << preprocess_ms << " ms\n"
              << "  Optimize:           "
              << optimize_ms << " ms\n"
              << "  Translation/recheck:"
              << recovery_ms << " ms\n"
              << "  Total:              "
              << total_ms << " ms\n"
              << "  Residual parity:    "
              << consistency_error << "\n";

    if (consistency_error > 1e-8) {
        throw std::runtime_error(
            "Recovered full residual disagrees with reduced objective");
    }

    if (!result.converged) {
        std::cerr << "  WARNING: optimizer did not meet gradient tolerance.\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr
            << "Usage: " << argv[0]
            << " <dataset.g2o> <identity|cholesky|both> [output.csv]\n";
        return 2;
    }

    const std::string dataset_path = argv[1];
    const std::string mode = argv[2];
    const std::string csv_path =
        argc == 4 ? argv[3] : "sparser_se2_benchmark.csv";

    if (mode != "identity" &&
        mode != "cholesky" &&
        mode != "both") {
        std::cerr << "Mode must be identity, cholesky, or both.\n";
        return 2;
    }

    try {
        const auto load_start = Clock::now();

        const SparserSE2G2ODataset input =
            loadSparserSE2G2ODataset(dataset_path);

        const double load_ms =
            elapsedMilliseconds(load_start);

        const auto preprocess_start = Clock::now();

        const SparserSE2GraphAssembly graph =
            assembleSparserSE2Graph(
                input.initial_poses, input.measurements);

        const SparserSE2TranslationFactorization translation =
            factorizeSparserSE2Translations(
                graph, input.measurements);

        const SparserSE2ReducedProblem problem =
            buildSparserSE2ReducedProblem(graph, translation);

        const Eigen::VectorXd initial_rotations =
            packRotations(input.initial_poses);

        const double preprocess_ms =
            elapsedMilliseconds(preprocess_start);

        std::cout << std::setprecision(8)
                  << "Dataset loaded: " << datasetName(dataset_path) << "\n"
                  << "Poses: " << input.initial_poses.size()
                  << ", edges: " << input.measurements.size() << "\n"
                  << "Ac: " << graph.Ac.rows() << " x "
                  << graph.Ac.cols() << "\n"
                  << "Af: " << graph.Af.rows() << " x "
                  << graph.Af.cols() << "\n"
                  << "CSV: " << csv_path << "\n";

        if (mode == "identity" || mode == "both") {
            runConfiguration(
                input, graph, problem, initial_rotations,
                "identity", csv_path, load_ms, preprocess_ms);
        }

        if (mode == "cholesky" || mode == "both") {
            runConfiguration(
                input, graph, problem, initial_rotations,
                "cholesky", csv_path, load_ms, preprocess_ms);
        }

        std::cout << "\nBenchmark rows appended to " << csv_path << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[BENCHMARK ERROR] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
