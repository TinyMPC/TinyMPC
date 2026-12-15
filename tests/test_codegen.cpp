#include "problem.hpp"
#include "tinympc/tiny_data.hpp"

static int solve_problem(TinySolver *s)
{
    tinyVector x0(2);
    x0 << 0.2, -0.05;
    tinyMatrix xr = tinyMatrix::Zero(2, horizon);
    xr.row(0).setConstant(0.4);
    return tiny_set_x0(s, x0) || tiny_set_x_ref(s, xr) ||
           tiny_set_u_ref(s, tinyMatrix::Zero(1, horizon - 1)) || tiny_solve(s);
}

int main()
{
    TinySolver *host = nullptr;
    if (setup_problem(&host))
        return 1;
    const auto &w = *tiny_solver.work;
    if (w.x_min(0, 0) != -inf || w.x_max(0, 0) != inf ||
        w.x_max(1, 3) != host->work->x_max(1, 3) ||
        w.Q(0) != 10 || w.Q(1) != 1 || w.R(0) != 0.2) {
        std::cerr << "Bounds or original cost weights changed during generation\n";
        return 1;
    }
    if (solve_problem(host) || solve_problem(&tiny_solver)) {
        std::cerr << "Host or generated solver failed to converge\n";
        return 1;
    }
    // The public precompute function adds one rho to both weights. Only the
    // state has a second penalty here, so start from Q + rho*I and the original R.
    TinyCache expected{};
    tinyMatrix Q = w.Q.asDiagonal();
    Q.diagonal().array() += 1.0;
    if (tiny_precompute_and_set_cache(&expected, w.Adyn, w.Bdyn, w.fdyn, Q,
                                      w.R.asDiagonal(), 2, 1, 1.0, 0) ||
        !tiny_solver.cache->Kinf.isApprox(expected.Kinf, 1e-10) ||
        !tiny_solver.cache->Quu_inv.isApprox(expected.Quu_inv, 1e-10)) {
        std::cerr << "Riccati cache uses incorrect rho weighting\n";
        return 1;
    }
    if (tiny_solver.cache->rho_mult_x != 2 || tiny_solver.cache->rho_mult_u != 1 ||
        !tiny_solver.solution->x.isApprox(host->solution->x, 1e-10) ||
        !tiny_solver.solution->u.isApprox(host->solution->u, 1e-10) ||
        std::abs(tiny_solver.solution->u(0, 0) - 0.75) > 1e-5) {
        std::cerr << "Incorrect penalty counts, trajectory mismatch or inactive input bound\n";
        return 1;
    }
    return 0;
}
