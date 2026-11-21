#include "cora_symforce/sparser_varpro_g2o_dataset.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cora_symforce {
namespace {

struct RawEdge {
    int from = 0;
    int to = 0;

    double dx = 0.0;
    double dy = 0.0;
    double dtheta = 0.0;

    double i11 = 0.0;
    double i12 = 0.0;
    double i13 = 0.0;
    double i22 = 0.0;
    double i23 = 0.0;
    double i33 = 0.0;

    std::size_t line = 0;
};

Eigen::Matrix2d rotation(double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);

    Eigen::Matrix2d R;
    R << c, -s,
         s,  c;
    return R;
}

[[noreturn]] void parseError(
    std::size_t line,
    const std::string& message) {

    throw std::runtime_error(
        "g2o line " + std::to_string(line) + ": " + message);
}

void checkInformationMatrix(
    const RawEdge& e,
    double tolerance) {

    const double scale = std::max({
        1.0,
        std::abs(e.i11),
        std::abs(e.i22),
        std::abs(e.i33)
    });

    const double tol = tolerance * scale;

    if (std::abs(e.i12) > tol ||
        std::abs(e.i13) > tol ||
        std::abs(e.i23) > tol) {
        parseError(
            e.line,
            "correlated information matrices are unsupported "
            "by the current scalar-weight SE(2) model");
    }

    if (std::abs(e.i11 - e.i22) > tol) {
        parseError(
            e.line,
            "anisotropic translation information is unsupported "
            "(I11 must match I22)");
    }

    if (e.i11 < 0.0 || e.i22 < 0.0 || e.i33 < 0.0) {
        parseError(e.line, "negative information weight");
    }

    if (!std::isfinite(e.i11) ||
        !std::isfinite(e.i22) ||
        !std::isfinite(e.i33)) {
        parseError(e.line, "non-finite information weight");
    }
}

}  // namespace

SparserSE2G2ODataset loadSparserSE2G2ODataset(
    const std::string& path,
    double information_tolerance) {

    if (!(information_tolerance >= 0.0) ||
        !std::isfinite(information_tolerance)) {
        throw std::invalid_argument(
            "g2o information tolerance must be finite and nonnegative");
    }

    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Could not open g2o file: " + path);
    }

    // Ordered map gives stable, deterministic vertex indexing.
    std::map<int, Pose2State> vertices;
    std::vector<RawEdge> raw_edges;

    std::string line_text;
    std::size_t line_number = 0;

    while (std::getline(input, line_text)) {
        ++line_number;

        std::istringstream stream(line_text);
        std::string tag;

        if (!(stream >> tag) || tag.empty() || tag[0] == '#') {
            continue;
        }

        if (tag == "VERTEX_SE2") {
            int id = 0;
            double x = 0.0;
            double y = 0.0;
            double theta = 0.0;

            if (!(stream >> id >> x >> y >> theta)) {
                parseError(line_number, "malformed VERTEX_SE2 record");
            }

            if (!std::isfinite(x) ||
                !std::isfinite(y) ||
                !std::isfinite(theta)) {
                parseError(line_number, "non-finite vertex estimate");
            }

            Pose2State pose;
            pose.R = rotation(theta);
            pose.t << x, y;

            if (!vertices.emplace(id, pose).second) {
                parseError(line_number, "duplicate vertex ID");
            }
        } else if (tag == "EDGE_SE2") {
            RawEdge e;
            e.line = line_number;

            if (!(stream
                >> e.from >> e.to
                >> e.dx >> e.dy >> e.dtheta
                >> e.i11 >> e.i12 >> e.i13
                >> e.i22 >> e.i23 >> e.i33)) {
                parseError(line_number, "malformed EDGE_SE2 record");
            }

            const double values[] = {
                e.dx, e.dy, e.dtheta,
                e.i11, e.i12, e.i13,
                e.i22, e.i23, e.i33
            };

            for (double value : values) {
                if (!std::isfinite(value)) {
                    parseError(line_number, "non-finite edge value");
                }
            }

            checkInformationMatrix(e, information_tolerance);
            raw_edges.push_back(e);
        } else if (tag == "FIX") {
            // Gauge-fixing records do not modify relative measurements.
            // Translation recovery uses its own anchor convention.
            continue;
        } else {
            parseError(
                line_number,
                "unsupported record type '" + tag + "'");
        }
    }

    if (!input.eof() && input.fail()) {
        throw std::runtime_error("Error while reading g2o file: " + path);
    }

    if (vertices.empty()) {
        throw std::runtime_error("g2o file contains no VERTEX_SE2 records");
    }

    if (raw_edges.empty()) {
        throw std::runtime_error("g2o file contains no EDGE_SE2 records");
    }

    SparserSE2G2ODataset dataset;
    dataset.source_path = path;

    std::map<int, std::size_t> index_by_id;

    for (const auto& item : vertices) {
        const std::size_t index = dataset.initial_poses.size();

        index_by_id.emplace(item.first, index);
        dataset.vertex_ids.push_back(item.first);
        dataset.initial_poses.push_back(item.second);
    }

    dataset.measurements.reserve(raw_edges.size());

    for (const RawEdge& e : raw_edges) {
        const auto from = index_by_id.find(e.from);
        const auto to = index_by_id.find(e.to);

        if (from == index_by_id.end() || to == index_by_id.end()) {
            parseError(
                e.line,
                "edge references a vertex ID that does not exist");
        }

        if (from->second == to->second) {
            parseError(e.line, "self-edge is not supported");
        }

        RelativePoseMeasurement measurement;
        measurement.i = from->second;
        measurement.j = to->second;
        measurement.R = rotation(e.dtheta);
        measurement.t << e.dx, e.dy;

        measurement.tau = 0.5 * (e.i11 + e.i22);
        measurement.kappa = 0.5 * e.i33;

        dataset.measurements.push_back(measurement);
    }

    return dataset;
}

}  // namespace cora_symforce
