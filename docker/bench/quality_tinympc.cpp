// Cold-start solves of the rocket-landing problem with the TinyMPC library.
// Usage: quality_tinympc q r rho tol max_iter N [mu] < states
// Each input line: step index and the 6 state values.
// Output: "P" lines with the diagonal and coupling terms of the terminal cost, then
// one line per state: iterations, solved flag, first control u (roll-out),
// znew (box slack), zcnew (cone slack), number of mallocs in tiny_solve.
#include <cstdio>
#include <cstdlib>
#include <iostream>

#include <tinympc/tiny_api.hpp>

static long g_allocs = 0;
static bool g_count = false;
extern "C" void *__real_malloc(size_t n);
extern "C" void *__wrap_malloc(size_t n) {
    if (g_count) ++g_allocs;
    return __real_malloc(n);
}

int main(int argc, char **argv) {
    if (argc < 7) return 2;
    const double q = std::atof(argv[1]), r = std::atof(argv[2]), rho = std::atof(argv[3]);
    const double tol = std::atof(argv[4]);
    const int max_iter = std::atoi(argv[5]);
    const int N = std::atoi(argv[6]);
    const double slope = argc > 7 ? std::atof(argv[7]) : 0.25;
    const int nx = 6, nu = 3, ntotal = 301;
    std::cout.setstate(std::ios::failbit);  // the library prints at every solve

    tinyMatrix A = tinyMatrix::Identity(nx, nx);
    tinyMatrix B = tinyMatrix::Zero(nx, nu);
    for (int i = 0; i < 3; ++i) {
        A(i, i + 3) = 0.05;
        B(i, i) = 0.000125;
        B(i + 3, i) = 0.005;
    }
    tinyVector f = tinyVector::Zero(nx);
    f(2) = -0.0122625;
    f(5) = -0.4905;
    tinyVector xinit(nx);
    xinit << 4, 2, 20, -3, 2, -4.5;

    double x[6];
    int k = 0;
    bool first = true;
    while (std::scanf("%d %lf %lf %lf %lf %lf %lf", &k, x, x + 1, x + 2, x + 3, x + 4, x + 5) == 7) {
        TinySolver *solver = nullptr;
        tiny_setup(&solver, A, B, f, q * tinyMatrix::Identity(nx, nx),
                   r * tinyMatrix::Identity(nu, nu), rho, nx, nu, N, 0);
        tiny_set_bound_constraints(solver, tinyMatrix::Constant(nx, N, -1e6),
                                   tinyMatrix::Constant(nx, N, 1e6),
                                   tinyMatrix::Constant(nu, N - 1, -10.0),
                                   tinyMatrix::Constant(nu, N - 1, 105.0));
        // Input cone, set directly: the declaration and the definition of
        // tiny_set_cone_constraints have different argument orders (7adecb8).
        solver->work->numInputCones = 1;
        solver->work->Acu = VectorXi::Constant(1, 0);
        solver->work->qcu = VectorXi::Constant(1, 3);
        solver->work->cu = tinyVector::Constant(1, slope);
        solver->settings->en_state_bound = 0;
        solver->settings->en_input_soc = 1;
        solver->settings->abs_pri_tol = tol;
        solver->settings->abs_dua_tol = tol;
        solver->settings->max_iter = max_iter;
        tinyMatrix xref = tinyMatrix::Zero(nx, N), uref = tinyMatrix::Zero(nu, N - 1);
        uref.row(2).setConstant(10.0);
        for (int i = 0; i < N; ++i)
            if (k + i < ntotal) xref.col(i) = xinit * (1.0 - double(k + i) / ntotal);
        tiny_set_x_ref(solver, xref);
        tiny_set_u_ref(solver, uref);
        tinyVector x0 = Map<tinyVector>(x, nx);
        tiny_set_x0(solver, x0);

        g_allocs = 0;
        g_count = true;
        tiny_solve(solver);
        g_count = false;
        TinyWorkspace *w = solver->work;
        if (first) {
            std::printf("P %.12g %.12g %.12g\n", solver->cache->Pinf(0, 0), solver->cache->Pinf(0, 3),
                        solver->cache->Pinf(3, 3));
            first = false;
        }
        std::printf("%d %d", w->iter, solver->solution->solved);
        for (int i = 0; i < 3; ++i) std::printf(" %.10g", w->u(i, 0));
        for (int i = 0; i < 3; ++i) std::printf(" %.10g", w->znew(i, 0));
        for (int i = 0; i < 3; ++i) std::printf(" %.10g", w->zcnew(i, 0));
        std::printf(" %ld\n", g_allocs);
        delete solver->solution;
        delete solver->cache;
        delete solver->settings;
        delete solver->work;
        delete solver;
    }
    return 0;
}
