#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace sparser_v14 {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct EdgeSE3 {
    int i;
    int j;
    Eigen::Matrix3d R_ij;
    Eigen::Vector3d t_ij;
    double kappa;
    double tau;
};

struct PoseGraphSE3 {
    int num_poses = 0;
    std::vector<EdgeSE3> edges;
    std::vector<Eigen::Matrix3d> odom_R;
    std::vector<Eigen::Vector3d> odom_t;
};

PoseGraphSE3 load_g2o_se3(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open g2o file: " + path);
    }

    PoseGraphSE3 pg;
    int max_id = -1;
    std::vector<std::pair<int, std::pair<Eigen::Matrix3d, Eigen::Vector3d>>> verts;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "VERTEX_SE3:QUAT") {
            int id;
            double x, y, z, qx, qy, qz, qw;
            iss >> id >> x >> y >> z >> qx >> qy >> qz >> qw;
            Eigen::Quaterniond q(qw, qx, qy, qz);
            q.normalize();
            verts.push_back({id, {q.toRotationMatrix(), Eigen::Vector3d(x, y, z)}});
            max_id = std::max(max_id, id);
        } else if (tag == "EDGE_SE3:QUAT") {
            int i, j;
            double x, y, z, qx, qy, qz, qw;
            iss >> i >> j >> x >> y >> z >> qx >> qy >> qz >> qw;
            Eigen::Matrix<double, 6, 6> info = Eigen::Matrix<double, 6, 6>::Zero();
            for (int r = 0; r < 6; ++r) {
                for (int c = r; c < 6; ++c) {
                    double v = 0.0;
                    iss >> v;
                    info(r, c) = v;
                    info(c, r) = v;
                }
            }
            Eigen::Quaterniond q(qw, qx, qy, qz);
            q.normalize();

            Eigen::Matrix3d info_t = info.block<3, 3>(0, 0);
            Eigen::Matrix3d info_R = info.block<3, 3>(3, 3);
            double tau = 3.0 / info_t.inverse().trace();
            double kappa = 3.0 / (2.0 * info_R.inverse().trace());

            pg.edges.push_back({i, j, q.toRotationMatrix(), Eigen::Vector3d(x, y, z), kappa, tau});
            max_id = std::max(max_id, std::max(i, j));
        }
    }

    pg.num_poses = max_id + 1;
    pg.odom_R.assign(pg.num_poses, Eigen::Matrix3d::Identity());
    pg.odom_t.assign(pg.num_poses, Eigen::Vector3d::Zero());
    for (const auto& v : verts) {
        if (v.first >= 0 && v.first < pg.num_poses) {
            pg.odom_R[v.first] = v.second.first;
            pg.odom_t[v.first] = v.second.second;
        }
    }
    return pg;
}

struct ChordalSystem {
    int N = 0;
    int Nf = 0;
    Eigen::SparseMatrix<double> Q_full;
    Eigen::SparseMatrix<double> Q_c;
    Eigen::SparseMatrix<double> B;
    Eigen::SparseMatrix<double> G_scalar;
    Eigen::SparseMatrix<double> M_mu;

    using LLTType = Eigen::SimplicialLLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>>;
    LLTType llt_G;
    LLTType llt_M;
    double setup_G_ms = 0.0;
    double setup_M_ms = 0.0;
    double mu_used = 0.0;

    void build(const PoseGraphSE3& pg, double kappa_max = 1e8) {
        N = pg.num_poses;
        Nf = N - 1;

        std::vector<Eigen::Triplet<double>> trip_Qc, trip_B, trip_G, trip_Qfull;
        trip_Qc.reserve(pg.edges.size() * 36);
        trip_B.reserve(pg.edges.size() * 6);
        trip_G.reserve(pg.edges.size() * 4);

        auto add_full = [&](int r, int c, double v) {
            if (r == 3 * N || c == 3 * N) return;
            trip_Qfull.emplace_back(r, c, v);
        };

        for (const auto& e : pg.edges) {
            const int i = e.i;
            const int j = e.j;
            const double k = e.kappa;
            const double tau = e.tau;

            for (int a = 0; a < 3; ++a) {
                trip_Qc.emplace_back(3 * i + a, 3 * i + a, k);
                trip_Qc.emplace_back(3 * j + a, 3 * j + a, k);
                add_full(3 * i + a, 3 * i + a, k);
                add_full(3 * j + a, 3 * j + a, k);
                for (int b = 0; b < 3; ++b) {
                    const double rij_ab = e.R_ij(a, b);
                    if (rij_ab != 0.0) {
                        trip_Qc.emplace_back(3 * i + a, 3 * j + b, -k * rij_ab);
                        trip_Qc.emplace_back(3 * j + b, 3 * i + a, -k * rij_ab);
                        add_full(3 * i + a, 3 * j + b, -k * rij_ab);
                        add_full(3 * j + b, 3 * i + a, -k * rij_ab);
                    }
                }
            }

            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    const double v = tau * e.t_ij(a) * e.t_ij(b);
                    if (v != 0.0) {
                        trip_Qc.emplace_back(3 * i + a, 3 * i + b, v);
                        add_full(3 * i + a, 3 * i + b, v);
                    }
                }
            }

            if (i > 0) {
                trip_G.emplace_back(i - 1, i - 1, tau);
                add_full(3 * N + i, 3 * N + i, tau);
            }
            if (j > 0) {
                trip_G.emplace_back(j - 1, j - 1, tau);
                add_full(3 * N + j, 3 * N + j, tau);
            }
            if (i > 0 && j > 0) {
                trip_G.emplace_back(i - 1, j - 1, -tau);
                trip_G.emplace_back(j - 1, i - 1, -tau);
                add_full(3 * N + i, 3 * N + j, -tau);
                add_full(3 * N + j, 3 * N + i, -tau);
            }

            for (int a = 0; a < 3; ++a) {
                const double ta = e.t_ij(a);
                if (ta == 0.0) continue;
                if (i > 0) {
                    trip_B.emplace_back(3 * i + a, i - 1, tau * ta);
                    add_full(3 * i + a, 3 * N + i, tau * ta);
                    add_full(3 * N + i, 3 * i + a, tau * ta);
                }
                if (j > 0) {
                    trip_B.emplace_back(3 * i + a, j - 1, -tau * ta);
                    add_full(3 * i + a, 3 * N + j, -tau * ta);
                    add_full(3 * N + j, 3 * i + a, -tau * ta);
                }
            }
        }

        trip_Qfull.emplace_back(3 * N, 3 * N, 1.0);

        Q_c.resize(3 * N, 3 * N);
        Q_c.setFromTriplets(trip_Qc.begin(), trip_Qc.end());

        B.resize(3 * N, Nf);
        B.setFromTriplets(trip_B.begin(), trip_B.end());

        G_scalar.resize(Nf, Nf);
        G_scalar.setFromTriplets(trip_G.begin(), trip_G.end());

        Q_full.resize(4 * N, 4 * N);
        Q_full.setFromTriplets(trip_Qfull.begin(), trip_Qfull.end());

        auto tg0 = Clock::now();
        llt_G.compute(G_scalar);
        auto tg1 = Clock::now();
        if (llt_G.info() != Eigen::Success) {
            throw std::runtime_error("Cholesky factorization of G_scalar failed.");
        }
        setup_G_ms = elapsed_ms(tg0, tg1);

        auto tm0 = Clock::now();
        double max_row_sum = 0.0;
        for (int k = 0; k < Q_full.outerSize(); ++k) {
            double s = 0.0;
            for (Eigen::SparseMatrix<double>::InnerIterator it(Q_full, k); it; ++it) {
                s += std::abs(it.value());
            }
            max_row_sum = std::max(max_row_sum, s);
        }
        mu_used = std::max(1e-8, max_row_sum / kappa_max);

        M_mu = Q_full;
        for (int r = 0; r < 4 * N; ++r) {
            M_mu.coeffRef(r, r) += mu_used;
        }
        llt_M.compute(M_mu);
        auto tm1 = Clock::now();
        if (llt_M.info() != Eigen::Success) {
            throw std::runtime_error("Cholesky factorization of M_mu failed.");
        }
        setup_M_ms = elapsed_ms(tm0, tm1);
    }
};

template <int D>
using MatXD = Eigen::Matrix<double, Eigen::Dynamic, D, Eigen::RowMajor>;

template <int D>
void solveLowerRowMajor(
    const Eigen::SparseMatrix<double>& L,
    MatXD<D>& Y) {
    const int n = static_cast<int>(L.rows());
    const int* outer = L.outerIndexPtr();
    const int* inner = L.innerIndexPtr();
    const double* val = L.valuePtr();
    for (int j = 0; j < n; ++j) {
        const int start = outer[j];
        const int end = outer[j + 1];
        const double inv_diag = 1.0 / val[start];
        Y.row(j) *= inv_diag;
        for (int p = start + 1; p < end; ++p) {
            Y.row(inner[p]).noalias() -= val[p] * Y.row(j);
        }
    }
}

template <int D>
void solveUpperFromLowerTransposeRowMajor(
    const Eigen::SparseMatrix<double>& L,
    MatXD<D>& Y) {
    const int n = static_cast<int>(L.rows());
    const int* outer = L.outerIndexPtr();
    const int* inner = L.innerIndexPtr();
    const double* val = L.valuePtr();
    for (int j = n - 1; j >= 0; --j) {
        const int start = outer[j];
        const int end = outer[j + 1];
        for (int p = start + 1; p < end; ++p) {
            Y.row(j).noalias() -= val[p] * Y.row(inner[p]);
        }
        Y.row(j) /= val[start];
    }
}

template <int D>
void applyLLTInverseRowMajor(
    const ChordalSystem::LLTType& llt,
    const MatXD<D>& rhs,
    MatXD<D>& out,
    MatXD<D>& perm_buf) {
    const int n = static_cast<int>(rhs.rows());
    const auto& perm = llt.permutationP().indices();
    for (int i = 0; i < n; ++i) {
        perm_buf.row(perm[i]) = rhs.row(i);
    }
    const Eigen::SparseMatrix<double>& L = llt.matrixL().nestedExpression();
    solveLowerRowMajor<D>(L, perm_buf);
    solveUpperFromLowerTransposeRowMajor<D>(L, perm_buf);
    for (int i = 0; i < n; ++i) {
        out.row(i) = perm_buf.row(perm[i]);
    }
}

template <int D>
void projectTangentStiefel(Eigen::Ref<const MatXD<D>> Xc, Eigen::Ref<const MatXD<D>> G, Eigen::Ref<MatXD<D>> out) {
    const int N = static_cast<int>(Xc.rows()) / 3;
    for (int i = 0; i < N; ++i) {
        Eigen::Matrix<double, 3, D> Yi = Xc.template block<3, D>(3 * i, 0);
        Eigen::Matrix<double, 3, D> Gi = G.template block<3, D>(3 * i, 0);
        Eigen::Matrix3d M = Gi * Yi.transpose();
        Eigen::Matrix3d symM = 0.5 * (M + M.transpose());
        out.template block<3, D>(3 * i, 0) = Gi - symM * Yi;
    }
}

template <int D>
void retractPolarStiefel(Eigen::Ref<const MatXD<D>> Xc, Eigen::Ref<const MatXD<D>> eta, Eigen::Ref<MatXD<D>> out) {
    const int N = static_cast<int>(Xc.rows()) / 3;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig;
    for (int i = 0; i < N; ++i) {
        Eigen::Matrix<double, 3, D> Wi = Xc.template block<3, D>(3 * i, 0) + eta.template block<3, D>(3 * i, 0);
        Eigen::Matrix3d S = Wi * Wi.transpose();
        eig.computeDirect(S);
        Eigen::Vector3d inv_sqrt_vals = eig.eigenvalues().cwiseMax(1e-14).cwiseInverse().cwiseSqrt();
        Eigen::Matrix3d S_inv_sqrt = eig.eigenvectors() * inv_sqrt_vals.asDiagonal() * eig.eigenvectors().transpose();
        out.template block<3, D>(3 * i, 0) = S_inv_sqrt * Wi;
    }
}

template <int D>
MatXD<D> sampleRandomStiefel(int N, unsigned int seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    MatXD<D> Xc(3 * N, D);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig;
    for (int i = 0; i < N; ++i) {
        Eigen::Matrix<double, 3, D> W;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < D; ++c) {
                W(r, c) = dist(rng);
            }
        }
        Eigen::Matrix3d S = W * W.transpose();
        eig.computeDirect(S);
        Eigen::Vector3d inv_sqrt_vals = eig.eigenvalues().cwiseMax(1e-14).cwiseInverse().cwiseSqrt();
        Eigen::Matrix3d S_inv_sqrt = eig.eigenvectors() * inv_sqrt_vals.asDiagonal() * eig.eigenvectors().transpose();
        Eigen::Matrix<double, 3, D> Y = S_inv_sqrt * W;
        if (D == 3 && Y.determinant() < 0.0) {
            Y.row(0) *= -1.0;
        }
        Xc.template block<3, D>(3 * i, 0) = Y;
    }
    return Xc;
}

template <int D>
double evaluateRoundedSO3Cost(const ChordalSystem& sys, Eigen::Ref<const MatXD<D>> Xc) {
    const int N = sys.N;
    MatXD<3> R_so3(3 * N, 3);

    Eigen::Matrix<double, 3, D> Y0 = Xc.template block<3, D>(0, 0);
    Eigen::JacobiSVD<Eigen::Matrix<double, 3, D>> svd0(Y0, Eigen::ComputeFullU | Eigen::ComputeThinV);
    Eigen::Matrix<double, D, 3> V_gauge = svd0.matrixV().template leftCols<3>() * svd0.matrixU().transpose();

    for (int i = 0; i < N; ++i) {
        Eigen::Matrix<double, 3, D> Yi = Xc.template block<3, D>(3 * i, 0);
        Eigen::Matrix3d Mi = Yi * V_gauge;
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(Mi, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d U = svd.matrixU();
        Eigen::Matrix3d V = svd.matrixV();
        Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
        if ((U * V.transpose()).determinant() < 0.0) {
            S(2, 2) = -1.0;
        }
        R_so3.template block<3, 3>(3 * i, 0) = U * S * V.transpose();
    }

    MatXD<3> QcR = sys.Q_c * R_so3;
    MatXD<3> BtR = sys.B.transpose() * R_so3;
    MatXD<3> GinvBtR(sys.Nf, 3), perm_G(sys.Nf, 3);
    applyLLTInverseRowMajor<3>(sys.llt_G, BtR, GinvBtR, perm_G);
    MatXD<3> QsR = QcR - sys.B * GinvBtR;
    return (R_so3.array() * QsR.array()).sum();
}

struct SolveStats {
    std::string dataset;
    unsigned int seed = 0;
    std::string solver_name;
    int rank_D = 3;
    bool converged = false;
    double lifted_cost = 0.0;
    double rounded_so3_cost = 0.0;
    double grad_norm = 0.0;
    int outer_iters = 0;
    int accepted_steps = 0;
    int rejected_steps = 0;
    int inner_work = 0;
    double setup_ms = 0.0;
    double solve_ms = 0.0;
    double total_ms = 0.0;
};

template <int D>
SolveStats solve_sparser_v13(
    const std::string& ds_name,
    unsigned int seed,
    const ChordalSystem& sys,
    const MatXD<D>& Xc_init,
    int max_outer_iters = 300,
    double grad_tol = 1e-8,
    double eta_max = 0.35,
    bool use_kronecker_precond = true) {
    auto t0 = Clock::now();
    const int N = sys.N;
    const int Nf = sys.Nf;

    MatXD<D> Xc = Xc_init;
    MatXD<D> X_cand(3 * N, D), grad(3 * N, D), egrad(3 * N, D);
    MatXD<D> step(3 * N, D), r(3 * N, D), z(3 * N, D), p(3 * N, D), Hp(3 * N, D);

    MatXD<D> BtV(Nf, D), GinvBtV(Nf, D), perm_G(Nf, D);
    MatXD<D> pad_in(4 * N, D), pad_out(4 * N, D), perm_M(4 * N, D);

    auto apply_Qs = [&](const MatXD<D>& V, MatXD<D>& out) {
        out.noalias() = sys.Q_c * V;
        BtV.noalias() = sys.B.transpose() * V;
        applyLLTInverseRowMajor<D>(sys.llt_G, BtV, GinvBtV, perm_G);
        out.noalias() -= sys.B * GinvBtV;
    };

    auto apply_precond = [&](const MatXD<D>& rhs_tan, MatXD<D>& z_tan) {
        if (use_kronecker_precond) {
            pad_in.setZero();
            pad_in.topRows(3 * N) = rhs_tan;
            applyLLTInverseRowMajor<D>(sys.llt_M, pad_in, pad_out, perm_M);
            projectTangentStiefel<D>(Xc, pad_out.topRows(3 * N), z_tan);
        } else {
            z_tan = rhs_tan;
        }
    };

    MatXD<D> QsX(3 * N, D);
    apply_Qs(Xc, QsX);
    double cost = (Xc.array() * QsX.array()).sum();
    egrad = 2.0 * QsX;
    projectTangentStiefel<D>(Xc, egrad, grad);
    double gnorm = grad.norm();
    const double gnorm0 = std::max(gnorm, 1.0);

    double delta = 1.0 * std::sqrt(static_cast<double>(N));
    const double delta_max = 10.0 * std::sqrt(static_cast<double>(N));
    const double delta_min = 1e-11;

    SolveStats st;
    st.dataset = ds_name;
    st.seed = seed;
    st.solver_name = use_kronecker_precond ? "SPARSER_V13" : "Original_VarPro";
    st.rank_D = D;
    st.setup_ms = use_kronecker_precond ? (sys.setup_G_ms + sys.setup_M_ms) : sys.setup_G_ms;

    for (int iter = 0; iter < max_outer_iters; ++iter) {
        if (gnorm <= grad_tol) {
            st.converged = true;
            break;
        }
        st.outer_iters = iter + 1;

        double eta_k = std::max(1e-4, std::min(eta_max, std::sqrt(gnorm / gnorm0)));
        int min_cg = (gnorm > 1.0) ? 5 : 1;
        int max_cg = std::min(500, 3 * N);

        step.setZero();
        r = grad;
        apply_precond(r, z);
        p = -z;
        double rz = (r.array() * z.array()).sum();
        double rz0 = std::max(rz, 1e-30);
        double stop_rz = eta_k * eta_k * rz0;

        for (int cg = 0; cg < max_cg; ++cg) {
            st.inner_work++;

            apply_Qs(p, Hp);
            Hp *= 2.0;
            for (int i = 0; i < N; ++i) {
                Eigen::Matrix<double, 3, D> Yi = Xc.template block<3, D>(3 * i, 0);
                Eigen::Matrix<double, 3, D> EGi = egrad.template block<3, D>(3 * i, 0);
                Eigen::Matrix<double, 3, D> Pi = p.template block<3, D>(3 * i, 0);
                Eigen::Matrix3d M = EGi * Yi.transpose();
                Eigen::Matrix3d symM = 0.5 * (M + M.transpose());
                Hp.template block<3, D>(3 * i, 0).noalias() -= symM * Pi;
            }
            projectTangentStiefel<D>(Xc, Hp, Hp);

            double pHp = (p.array() * Hp.array()).sum();
            if (pHp <= 1e-14 * (p.array() * p.array()).sum()) {
                double ss = (step.array() * step.array()).sum();
                double sp = (step.array() * p.array()).sum();
                double pp = (p.array() * p.array()).sum();
                double disc = std::max(0.0, sp * sp + pp * (delta * delta - ss));
                double tau_step = (-sp + std::sqrt(disc)) / std::max(pp, 1e-30);
                step += tau_step * p;
                break;
            }

            double alpha = rz / pHp;
            MatXD<D> step_next = step + alpha * p;
            if (step_next.norm() >= delta) {
                double ss = (step.array() * step.array()).sum();
                double sp = (step.array() * p.array()).sum();
                double pp = (p.array() * p.array()).sum();
                double disc = std::max(0.0, sp * sp + pp * (delta * delta - ss));
                double tau_step = (-sp + std::sqrt(disc)) / std::max(pp, 1e-30);
                step += tau_step * p;
                break;
            }

            step = step_next;
            r += alpha * Hp;
            apply_precond(r, z);
            double rz_next = (r.array() * z.array()).sum();
            if (cg + 1 >= min_cg && rz_next <= stop_rz) {
                break;
            }
            double beta = rz_next / std::max(rz, 1e-30);
            p = -z + beta * p;
            rz = rz_next;
        }

        MatXD<D> Hstep(3 * N, D);
        apply_Qs(step, Hstep);
        Hstep *= 2.0;
        for (int i = 0; i < N; ++i) {
            Eigen::Matrix<double, 3, D> Yi = Xc.template block<3, D>(3 * i, 0);
            Eigen::Matrix<double, 3, D> EGi = egrad.template block<3, D>(3 * i, 0);
            Eigen::Matrix<double, 3, D> Si = step.template block<3, D>(3 * i, 0);
            Eigen::Matrix3d M = EGi * Yi.transpose();
            Eigen::Matrix3d symM = 0.5 * (M + M.transpose());
            Hstep.template block<3, D>(3 * i, 0).noalias() -= symM * Si;
        }
        double pred = -(grad.array() * step.array()).sum() - 0.5 * (step.array() * Hstep.array()).sum();

        retractPolarStiefel<D>(Xc, step, X_cand);
        MatXD<D> QsX_cand(3 * N, D);
        apply_Qs(X_cand, QsX_cand);
        double cost_cand = (X_cand.array() * QsX_cand.array()).sum();
        double ared = -((X_cand - Xc).array() * (QsX + QsX_cand).array()).sum();
        double rho = (pred > 1e-16) ? (ared / pred) : -1.0;

        if (rho > 0.1 && ared >= -1e-12 * std::max(1.0, cost)) {
            Xc = X_cand;
            QsX = QsX_cand;
            cost = cost_cand;
            egrad = 2.0 * QsX;
            projectTangentStiefel<D>(Xc, egrad, grad);
            gnorm = grad.norm();
            st.accepted_steps++;
            if (rho > 0.75 && step.norm() > 0.8 * delta) {
                delta = std::min(delta_max, 2.0 * delta);
            }
        } else {
            st.rejected_steps++;
            delta *= 0.25;
            if (delta < delta_min) {
                break;
            }
        }
    }

    auto t1 = Clock::now();
    st.solve_ms = elapsed_ms(t0, t1);
    st.total_ms = st.setup_ms + st.solve_ms;
    st.lifted_cost = cost;
    st.rounded_so3_cost = evaluateRoundedSO3Cost<D>(sys, Xc);
    st.grad_norm = gnorm;
    return st;
}

template <int D>
SolveStats solve_original_explicit(
    const std::string& ds_name,
    unsigned int seed,
    const ChordalSystem& sys,
    const MatXD<D>& Xc_init,
    int max_outer_iters = 300,
    double grad_tol = 1e-8) {
    auto t0 = Clock::now();
    const int N = sys.N;

    MatXD<D> X_full = MatXD<D>::Zero(4 * N, D);
    X_full.topRows(3 * N) = Xc_init;

    MatXD<D> X_cand(4 * N, D), egrad(4 * N, D), grad(4 * N, D);
    MatXD<D> step(4 * N, D), r(4 * N, D), z(4 * N, D), p(4 * N, D), Hp(4 * N, D);
    MatXD<D> perm_M(4 * N, D);

    auto project_full_tangent = [&](const MatXD<D>& X_base, const MatXD<D>& G_in, MatXD<D>& G_out) {
        projectTangentStiefel<D>(X_base.topRows(3 * N), G_in.topRows(3 * N), G_out.topRows(3 * N));
        G_out.bottomRows(N) = G_in.bottomRows(N);
        G_out.row(3 * N).setZero();
    };

    auto apply_precond = [&](const MatXD<D>& rhs_tan, MatXD<D>& z_tan) {
        z_tan = rhs_tan;
    };

    MatXD<D> QX = sys.Q_full * X_full;
    double cost = (X_full.array() * QX.array()).sum();
    egrad = 2.0 * QX;
    project_full_tangent(X_full, egrad, grad);
    double gnorm = grad.norm();
    const double gnorm0 = std::max(gnorm, 1.0);

    double delta = 1.0 * std::sqrt(static_cast<double>(N));
    const double delta_max = 10.0 * std::sqrt(static_cast<double>(N));
    const double delta_min = 1e-11;

    SolveStats st;
    st.dataset = ds_name;
    st.seed = seed;
    st.solver_name = "Original_Explicit";
    st.rank_D = D;
    st.setup_ms = 0.0;

    for (int iter = 0; iter < max_outer_iters; ++iter) {
        if (gnorm <= grad_tol) {
            st.converged = true;
            break;
        }
        st.outer_iters = iter + 1;

        double eta_k = std::max(1e-4, std::min(0.35, std::sqrt(gnorm / gnorm0)));
        int max_cg = std::min(500, 4 * N);

        step.setZero();
        r = grad;
        apply_precond(r, z);
        p = -z;
        double rz = (r.array() * z.array()).sum();
        double stop_rz = eta_k * eta_k * std::max(rz, 1e-30);

        for (int cg = 0; cg < max_cg; ++cg) {
            st.inner_work++;
            Hp.noalias() = 2.0 * (sys.Q_full * p);
            for (int i = 0; i < N; ++i) {
                Eigen::Matrix<double, 3, D> Yi = X_full.template block<3, D>(3 * i, 0);
                Eigen::Matrix<double, 3, D> EGi = egrad.template block<3, D>(3 * i, 0);
                Eigen::Matrix<double, 3, D> Pi = p.template block<3, D>(3 * i, 0);
                Eigen::Matrix3d M = EGi * Yi.transpose();
                Eigen::Matrix3d symM = 0.5 * (M + M.transpose());
                Hp.template block<3, D>(3 * i, 0).noalias() -= symM * Pi;
            }
            project_full_tangent(X_full, Hp, Hp);

            double pHp = (p.array() * Hp.array()).sum();
            if (pHp <= 1e-14 * (p.array() * p.array()).sum()) {
                double ss = (step.array() * step.array()).sum();
                double sp = (step.array() * p.array()).sum();
                double pp = (p.array() * p.array()).sum();
                double disc = std::max(0.0, sp * sp + pp * (delta * delta - ss));
                double tau_step = (-sp + std::sqrt(disc)) / std::max(pp, 1e-30);
                step += tau_step * p;
                break;
            }

            double alpha = rz / pHp;
            MatXD<D> step_next = step + alpha * p;
            if (step_next.norm() >= delta) {
                double ss = (step.array() * step.array()).sum();
                double sp = (step.array() * p.array()).sum();
                double pp = (p.array() * p.array()).sum();
                double disc = std::max(0.0, sp * sp + pp * (delta * delta - ss));
                double tau_step = (-sp + std::sqrt(disc)) / std::max(pp, 1e-30);
                step += tau_step * p;
                break;
            }

            step = step_next;
            r += alpha * Hp;
            apply_precond(r, z);
            double rz_next = (r.array() * z.array()).sum();
            if (cg >= 4 && rz_next <= stop_rz) break;
            double beta = rz_next / std::max(rz, 1e-30);
            p = -z + beta * p;
            rz = rz_next;
        }

        MatXD<D> Hstep = 2.0 * (sys.Q_full * step);
        for (int i = 0; i < N; ++i) {
            Eigen::Matrix<double, 3, D> Yi = X_full.template block<3, D>(3 * i, 0);
            Eigen::Matrix<double, 3, D> EGi = egrad.template block<3, D>(3 * i, 0);
            Eigen::Matrix<double, 3, D> Si = step.template block<3, D>(3 * i, 0);
            Eigen::Matrix3d M = EGi * Yi.transpose();
            Eigen::Matrix3d symM = 0.5 * (M + M.transpose());
            Hstep.template block<3, D>(3 * i, 0).noalias() -= symM * Si;
        }
        double pred = -(grad.array() * step.array()).sum() - 0.5 * (step.array() * Hstep.array()).sum();

        retractPolarStiefel<D>(X_full.topRows(3 * N), step.topRows(3 * N), X_cand.topRows(3 * N));
        X_cand.bottomRows(N) = X_full.bottomRows(N) + step.bottomRows(N);
        X_cand.row(3 * N).setZero();

        MatXD<D> QX_cand = sys.Q_full * X_cand;
        double cost_cand = (X_cand.array() * QX_cand.array()).sum();
        double ared = -((X_cand - X_full).array() * (QX + QX_cand).array()).sum();
        double rho = (pred > 1e-16) ? (ared / pred) : -1.0;

        if (rho > 0.1 && ared >= -1e-12 * std::max(1.0, cost)) {
            X_full = X_cand;
            QX = QX_cand;
            cost = cost_cand;
            egrad = 2.0 * QX;
            project_full_tangent(X_full, egrad, grad);
            gnorm = grad.norm();
            st.accepted_steps++;
            if (rho > 0.75 && step.norm() > 0.8 * delta) delta = std::min(delta_max, 2.0 * delta);
        } else {
            st.rejected_steps++;
            delta *= 0.25;
            if (delta < delta_min) break;
        }
    }

    auto t1 = Clock::now();
    st.solve_ms = elapsed_ms(t0, t1);
    st.total_ms = st.setup_ms + st.solve_ms;
    st.lifted_cost = cost;
    st.rounded_so3_cost = evaluateRoundedSO3Cost<D>(sys, X_full.topRows(3 * N));
    st.grad_norm = gnorm;
    return st;
}

template <int D>
SolveStats solve_riemannian_gd(
    const std::string& ds_name,
    unsigned int seed,
    const ChordalSystem& sys,
    const MatXD<D>& Xc_init,
    int max_iters = 2000,
    double grad_tol = 1e-8) {
    auto t0 = Clock::now();
    const int N = sys.N;
    const int Nf = sys.Nf;

    MatXD<D> Xc = Xc_init;
    MatXD<D> X_cand(3 * N, D), grad(3 * N, D), QsX(3 * N, D);
    MatXD<D> BtV(Nf, D), GinvBtV(Nf, D), perm_G(Nf, D);

    auto eval_cost_and_grad = [&](const MatXD<D>& X, MatXD<D>& g_out) -> double {
        QsX.noalias() = sys.Q_c * X;
        BtV.noalias() = sys.B.transpose() * X;
        applyLLTInverseRowMajor<D>(sys.llt_G, BtV, GinvBtV, perm_G);
        QsX.noalias() -= sys.B * GinvBtV;
        double c = (X.array() * QsX.array()).sum();
        projectTangentStiefel<D>(X, 2.0 * QsX, g_out);
        return c;
    };

    double cost = eval_cost_and_grad(Xc, grad);
    double gnorm = grad.norm();
    double alpha_bb = 1.0 / std::max(gnorm, 1.0);

    SolveStats st;
    st.dataset = ds_name;
    st.seed = seed;
    st.solver_name = "Riemannian_GD";
    st.rank_D = D;
    st.setup_ms = sys.setup_G_ms;

    MatXD<D> grad_next(3 * N, D);
    for (int iter = 0; iter < max_iters; ++iter) {
        if (gnorm <= grad_tol) {
            st.converged = true;
            break;
        }
        st.outer_iters = iter + 1;

        double alpha = std::min(10.0, std::max(1e-8, alpha_bb));
        double g2 = gnorm * gnorm;
        bool accepted = false;
        for (int ls = 0; ls < 30; ++ls) {
            st.inner_work++;
            retractPolarStiefel<D>(Xc, -alpha * grad, X_cand);
            double c_cand = eval_cost_and_grad(X_cand, grad_next);
            if (c_cand <= cost - 1e-4 * alpha * g2) {
                MatXD<D> s = X_cand - Xc;
                MatXD<D> y = grad_next - grad;
                double sy = (s.array() * y.array()).sum();
                double ss = (s.array() * s.array()).sum();
                if (sy > 1e-14) alpha_bb = ss / sy;
                Xc = X_cand;
                grad = grad_next;
                cost = c_cand;
                gnorm = grad.norm();
                st.accepted_steps++;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            st.rejected_steps++;
            break;
        }
    }

    auto t1 = Clock::now();
    st.solve_ms = elapsed_ms(t0, t1);
    st.total_ms = st.setup_ms + st.solve_ms;
    st.lifted_cost = cost;
    st.rounded_so3_cost = evaluateRoundedSO3Cost<D>(sys, Xc);
    st.grad_norm = gnorm;
    return st;
}

template <typename T>
T median_of(std::vector<T> v) {
    if (v.empty()) return T{};
    std::sort(v.begin(), v.end());
    size_t mid = v.size() / 2;
    if (v.size() % 2 == 1) return v[mid];
    return static_cast<T>((v[mid - 1] + v[mid]) / 2);
}

void print_run_row(const SolveStats& s) {
    std::cout << std::left << std::setw(15) << s.dataset
              << std::setw(5) << s.seed
              << std::setw(18) << s.solver_name
              << std::right << std::setw(4) << ("D=" + std::to_string(s.rank_D))
              << std::setw(6) << (s.converged ? "YES" : "NO")
              << std::setw(14) << std::fixed << std::setprecision(4) << s.lifted_cost
              << std::setw(14) << std::fixed << std::setprecision(4) << s.rounded_so3_cost
              << std::setw(11) << std::scientific << std::setprecision(2) << s.grad_norm
              << std::setw(7) << s.outer_iters
              << std::setw(8) << s.inner_work
              << std::setw(11) << std::fixed << std::setprecision(2) << s.total_ms
              << "\n";
}

}  // namespace sparser_v14

int main(int argc, char** argv) {
    using namespace sparser_v14;

    int num_seeds_override = -1;
    std::vector<std::string> datasets;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seeds" && i + 1 < argc) {
            num_seeds_override = std::stoi(argv[++i]);
        } else {
            datasets.push_back(arg);
        }
    }

    if (datasets.empty()) {
        std::vector<std::string> candidates = {
            "data/se3/parking-garage.g2o",
            "data/se3/sphere2500.g2o",
            "data/se3/torus3D.g2o",
            "data/se3/grid3D.g2o",
            "data/se3/cubicle.g2o",
            "data/se3/rim.g2o"
        };
        for (const auto& c : candidates) {
            std::ifstream f(c);
            if (f.is_open()) datasets.push_back(c);
        }
    }

    std::vector<SolveStats> all_runs;
    std::map<std::string, double> best_cost_per_ds;

    std::cout << "\n==========================================================================================================================\n";
    std::cout << std::left << std::setw(15) << "Dataset"
              << std::setw(5) << "Seed"
              << std::setw(18) << "Solver"
              << std::right << std::setw(4) << "Rank"
              << std::setw(6) << "Conv"
              << std::setw(14) << "LiftedCost"
              << std::setw(14) << "RoundedSO3"
              << std::setw(11) << "GradNorm"
              << std::setw(7) << "OutIt"
              << std::setw(8) << "LinWork"
              << std::setw(11) << "Total(ms)"
              << "\n";
    std::cout << "--------------------------------------------------------------------------------------------------------------------------\n";

    for (const auto& path : datasets) {
        PoseGraphSE3 pg = load_g2o_se3(path);
        ChordalSystem sys;
        sys.build(pg, 1e8);

        std::string name = path.substr(path.find_last_of("/\\") + 1);
        if (name.size() > 4 && name.substr(name.size() - 4) == ".g2o") {
            name = name.substr(0, name.size() - 4);
        }

        int n_seeds = (num_seeds_override > 0) ? num_seeds_override : (sys.N <= 5500 ? 5 : 3);
        int max_outer = (sys.N <= 5500) ? 300 : 200;

        for (int s_idx = 0; s_idx < n_seeds; ++s_idx) {
            unsigned int seed = static_cast<unsigned int>(42 + s_idx);
            auto init_D3 = sampleRandomStiefel<3>(sys.N, seed);
            auto init_D4 = sampleRandomStiefel<4>(sys.N, seed);
            auto init_D5 = sampleRandomStiefel<5>(sys.N, seed);

            double scaled_tol = 2e-9 * std::sqrt(static_cast<double>(sys.N));
            std::vector<SolveStats> seed_runs = {
                solve_sparser_v13<3>(name, seed, sys, init_D3, max_outer, scaled_tol, 0.35, true),
                solve_sparser_v13<4>(name, seed, sys, init_D4, max_outer, scaled_tol, 0.35, true),
                solve_sparser_v13<5>(name, seed, sys, init_D5, max_outer, scaled_tol, 0.35, true),
                solve_original_explicit<5>(name, seed, sys, init_D5, max_outer, scaled_tol),
                solve_sparser_v13<5>(name, seed, sys, init_D5, max_outer, scaled_tol, 0.35, false),
                solve_riemannian_gd<5>(name, seed, sys, init_D5, 2000, scaled_tol)
            };

            for (const auto& st : seed_runs) {
                print_run_row(st);
                all_runs.push_back(st);
                if (!best_cost_per_ds.count(name) || st.rounded_so3_cost < best_cost_per_ds[name]) {
                    best_cost_per_ds[name] = st.rounded_so3_cost;
                }
            }
            std::cout << "--------------------------------------------------------------------------------------------------------------------------\n";
        }
    }

    // Export raw CSV and aggregated median summary CSV
    std::filesystem::create_directories("prototypes/sparser_varpro/results");
    {
        std::ofstream raw_out("prototypes/sparser_varpro/results/v14_multiseed_raw.csv");
        raw_out << "dataset,seed,solver,rank_D,converged,lifted_cost,rounded_so3_cost,grad_norm,outer_iters,inner_work,setup_ms,solve_ms,total_ms\n";
        for (const auto& s : all_runs) {
            raw_out << s.dataset << "," << s.seed << "," << s.solver_name << "," << s.rank_D << ","
                    << (s.converged ? 1 : 0) << "," << std::setprecision(10) << s.lifted_cost << ","
                    << s.rounded_so3_cost << "," << s.grad_norm << "," << s.outer_iters << ","
                    << s.inner_work << "," << s.setup_ms << "," << s.solve_ms << "," << s.total_ms << "\n";
        }
    }

    std::cout << "\n=================================== MULTI-SEED MEDIAN SUMMARY (PAPER TABLE 3 FORMAT) =====================================\n";
    std::cout << std::left << std::setw(15) << "Dataset"
              << std::setw(18) << "Solver"
              << std::right << std::setw(5) << "Rank"
              << std::setw(7) << "Runs"
              << std::setw(8) << "Conv%"
              << std::setw(8) << "Glob%"
              << std::setw(15) << "MedRoundCost"
              << std::setw(9) << "MedOut"
              << std::setw(10) << "MedLinWk"
              << std::setw(12) << "MedTot(ms)"
              << "\n";
    std::cout << "--------------------------------------------------------------------------------------------------------------------------\n";

    std::ofstream sum_out("prototypes/sparser_varpro/results/v14_multiseed_summary.csv");
    sum_out << "dataset,solver,rank_D,runs,conv_pct,global_pct,med_rounded_cost,med_outer_iters,med_inner_work,med_total_ms\n";

    using Key = std::tuple<std::string, std::string, int>;
    std::vector<Key> ordered_keys;
    std::map<Key, std::vector<SolveStats>> grouped;
    for (const auto& s : all_runs) {
        Key k{s.dataset, s.solver_name, s.rank_D};
        if (!grouped.count(k)) ordered_keys.push_back(k);
        grouped[k].push_back(s);
    }

    std::string prev_ds;
    for (const auto& k : ordered_keys) {
        const auto& vec = grouped[k];
        const std::string& ds = std::get<0>(k);
        if (!prev_ds.empty() && ds != prev_ds) {
            std::cout << "--------------------------------------------------------------------------------------------------------------------------\n";
        }
        prev_ds = ds;

        int conv_cnt = 0;
        int glob_cnt = 0;
        double best_c = best_cost_per_ds[ds];
        std::vector<double> costs, totals;
        std::vector<int> outers, inners;
        for (const auto& s : vec) {
            if (s.converged) conv_cnt++;
            if (std::abs(s.rounded_so3_cost - best_c) <= 1e-3 * std::max(1.0, best_c)) glob_cnt++;
            costs.push_back(s.rounded_so3_cost);
            totals.push_back(s.total_ms);
            outers.push_back(s.outer_iters);
            inners.push_back(s.inner_work);
        }

        double conv_pct = 100.0 * conv_cnt / vec.size();
        double glob_pct = 100.0 * glob_cnt / vec.size();
        double med_cost = median_of(costs);
        int med_out = median_of(outers);
        int med_in = median_of(inners);
        double med_tot = median_of(totals);

        std::cout << std::left << std::setw(15) << ds
                  << std::setw(18) << std::get<1>(k)
                  << std::right << std::setw(5) << ("D=" + std::to_string(std::get<2>(k)))
                  << std::setw(7) << vec.size()
                  << std::setw(7) << std::fixed << std::setprecision(0) << conv_pct << "%"
                  << std::setw(7) << std::fixed << std::setprecision(0) << glob_pct << "%"
                  << std::setw(15) << std::fixed << std::setprecision(4) << med_cost
                  << std::setw(9) << med_out
                  << std::setw(10) << med_in
                  << std::setw(12) << std::fixed << std::setprecision(2) << med_tot
                  << "\n";

        sum_out << ds << "," << std::get<1>(k) << "," << std::get<2>(k) << "," << vec.size() << ","
                << conv_pct << "," << glob_pct << "," << std::setprecision(10) << med_cost << ","
                << med_out << "," << med_in << "," << med_tot << "\n";
    }
    std::cout << "==========================================================================================================================\n";
    std::cout << "Saved CSVs to prototypes/sparser_varpro/results/v14_multiseed_{raw,summary}.csv\n";
    return 0;
}
