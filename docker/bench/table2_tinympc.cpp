// Table II of the paper for TinyMPC: the authors' rocket-landing benchmark
// program (mcu-solver-benchmarks, rocket_landing_mpc.cpp) on the host, with the
// loop, data and settings kept and the results printed. The cache is computed
// here so that the weights can be changed; with the default arguments the
// authors' own table is used (ours differs by less than 0.5 %).
// Usage: table2_tinympc max_iter seed [q r qlin rlin tol]
//   q, r        weights in the cache, without rho (default 100 1)
//   qlin, rlin  weights of the linear terms (authors' Q_data, R_data: 100 2)
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <Eigen/LU>

#include "tinympc/admm.hpp"
#include "problem_data/rocket_landing_params_20hz.hpp"

static long g_allocs = 0;
static bool g_count = false;
extern "C" void *__real_malloc(size_t n);
extern "C" void *__wrap_malloc(size_t n) {
    if (g_count) ++g_allocs;
    return __real_malloc(n);
}

using MatA = Eigen::Matrix<double, NSTATES, NSTATES>;
using MatB = Eigen::Matrix<double, NSTATES, NINPUTS>;
using MatK = Eigen::Matrix<double, NINPUTS, NSTATES>;
using MatR = Eigen::Matrix<double, NINPUTS, NINPUTS>;

int main(int argc, char **argv) {
    const int max_iter = argc > 1 ? std::atoi(argv[1]) : 500;
    const int seed = argc > 2 ? std::atoi(argv[2]) : 1;
    const double q = argc > 3 ? std::atof(argv[3]) : 100.0;
    const double r = argc > 4 ? std::atof(argv[4]) : 1.0;
    const double qlin = argc > 5 ? std::atof(argv[5]) : 100.0;
    const double rlin = argc > 6 ? std::atof(argv[6]) : 2.0;
    const double tol = argc > 7 ? std::atof(argv[7]) : 0.01;

    static TinyBounds bounds;
    static TinySocs socs;
    static TinyWorkspace work;
    static TinyCache cache;
    static TinySettings settings;
    work.bounds = &bounds;
    work.socs = &socs;
    TinySolver solver{&settings, &cache, &work};

    work.Adyn = Eigen::Map<Matrix<tinytype, NSTATES, NSTATES, Eigen::RowMajor>>(Adyn_data);
    work.Bdyn = Eigen::Map<Matrix<tinytype, NSTATES, NINPUTS, Eigen::RowMajor>>(Bdyn_data);
    work.fdyn = Eigen::Map<Matrix<tinytype, NSTATES, 1>>(fdyn_data);
    work.Q.setConstant(qlin);
    work.R.setConstant(rlin);

    // Riccati recursion with Q + rho, R + rho (paper Eq. 13 and 16)
    const MatA A = work.Adyn.cast<double>();
    const MatB B = work.Bdyn.cast<double>();
    const MatA Q1 = (q + rho_value) * MatA::Identity();
    const MatR R1 = (r + rho_value) * MatR::Identity();
    MatA P = MatA::Identity();
    MatK K = MatK::Zero();
    for (int i = 0; i < 5000; ++i) {
        K = (R1 + B.transpose() * P * B).inverse() * B.transpose() * P * A;
        P = Q1 + A.transpose() * P * (A - B * K);
    }
    const MatA AmBKt = (A - B * K).transpose();
    cache.rho = rho_value;
    cache.Kinf = K.cast<tinytype>();
    cache.Pinf = P.cast<tinytype>();
    cache.Quu_inv = MatR((R1 + B.transpose() * P * B).inverse()).cast<tinytype>();
    cache.AmBKt = AmBKt.cast<tinytype>();
    cache.APf = (AmBKt * P * work.fdyn.cast<double>()).cast<tinytype>();
    cache.BPf = (B.transpose() * P * work.fdyn.cast<double>()).cast<tinytype>();
    if (argc <= 3) {
        const Matrix<tinytype, NINPUTS, NSTATES> theirs =
            Eigen::Map<Matrix<tinytype, NINPUTS, NSTATES, Eigen::RowMajor>>(Kinf_data);
        const double diff = (theirs - cache.Kinf).cwiseAbs().maxCoeff();
        std::fprintf(stderr, "largest difference of Kinf to the authors' table: %.2e\n", diff);
        // use their tables exactly
        cache.Kinf = theirs;
        cache.Pinf = Eigen::Map<Matrix<tinytype, NSTATES, NSTATES, Eigen::RowMajor>>(Pinf_data);
        cache.Quu_inv = Eigen::Map<Matrix<tinytype, NINPUTS, NINPUTS, Eigen::RowMajor>>(Quu_inv_data);
        cache.AmBKt = Eigen::Map<Matrix<tinytype, NSTATES, NSTATES, Eigen::RowMajor>>(AmBKt_data);
        cache.APf = Eigen::Map<Matrix<tinytype, NSTATES, 1>>(APf_data);
        cache.BPf = Eigen::Map<Matrix<tinytype, NINPUTS, 1>>(BPf_data);
    }

    bounds.u_min.setConstant(-10.0);
    bounds.u_max.setConstant(105.0);
    bounds.x_min.setConstant(-1e6);  // disabled below, as in the authors' program
    bounds.x_max.setConstant(1e6);
    socs.cu[0] = 0.25;
    socs.cx[0] = 0.6;
    socs.Acu[0] = 0;
    socs.Acx[0] = 0;
    socs.qcu[0] = 3;
    socs.qcx[0] = 3;
    settings.abs_pri_tol = tol;
    settings.abs_dua_tol = tol;
    settings.max_iter = max_iter;
    settings.check_termination = 1;
    settings.en_state_bound = 0;
    settings.en_input_bound = 1;
    settings.en_state_soc = 0;
    settings.en_input_soc = 1;
    reset_problem(&solver);

    tiny_VectorNx xinit, x0;
    xinit << 4, 2, 20, -3, 2, -4.5;
    x0 = xinit * 1.1;
    for (int i = 0; i < NHORIZON - 1; ++i) work.Uref.col(i)(2) = 10;
    for (int i = 0; i < NHORIZON; ++i) work.Xref.col(i) = xinit - xinit * tinytype(i) / NTOTAL;
    work.p.col(NHORIZON - 1) = -cache.Pinf * work.Xref.col(NHORIZON - 1);

    std::srand(seed);
    double viol = 0.0, iters = 0.0;
    int worst = 0;
    for (int k = 0; k < NTOTAL; ++k) {
        work.x.col(0) = x0;
        for (int i = 0; i < NHORIZON; ++i) {
            if (k + i >= NTOTAL) work.Xref.col(i).setZero();
            else work.Xref.col(i) = xinit - xinit * tinytype(i + k) / NTOTAL;
        }
        g_count = true;
        tiny_solve(&solver);
        g_count = false;
        const tiny_VectorNu u = work.u.col(0);
        viol += std::fmax(0.0, std::hypot(u(0), u(1)) - 0.25 * u(2));
        for (int j = 0; j < NINPUTS; ++j)
            viol += std::fmax(0.0, u(j) - 105.0) + std::fmax(0.0, -10.0 - u(j));
        iters += work.iter;
        if (work.iter > worst) worst = work.iter;
        x0 = (work.Adyn * x0 + work.Bdyn * u + work.fdyn).eval();
        if (seed) x0 += tiny_VectorNx::Random() * 0.01;
    }
    std::printf("T2 TinyMPC q=%g r=%g qlin=%g rlin=%g cap=%d seed=%d viol=%.4f err=%.4f iter_mean=%.1f "
                "iter_max=%d mallocs=%ld bytes=%zu\n", q, r, qlin, rlin, max_iter, seed, viol,
                x0.norm(), iters / NTOTAL, worst, g_allocs,
                sizeof(bounds) + sizeof(socs) + sizeof(work) + sizeof(cache) + sizeof(settings));
    return 0;
}
