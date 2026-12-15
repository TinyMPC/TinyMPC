#include "problem.hpp"
#include <cmath>
#include <iostream>

// A zero trajectory can reach the first rho update before the convergence check.
static bool zero_residual(int recache)
{
    TinySolver *s = nullptr;
    if (setup_problem(&s)) return false;
    s->settings->adaptive_rho = 1;
    s->settings->adaptive_rho_recache = recache;
    s->settings->adaptive_rho_enable_clipping = 0;
    s->settings->check_termination = 10;
    return tiny_solve(s) == 0 && s->cache->rho == 1.0 &&
           s->work->g.allFinite() && s->work->y.allFinite() &&
           s->solution->x.isZero() && s->solution->u.isZero();
}

static bool small_penalty()
{
    // With B = 0, Quu_inv = 1 / (R + rho). A fixed step of 0.001
    // would sample exactly at the pole for this positive R and rho.
    TinySolver *s = nullptr;
    const tinyMatrix zero = tinyMatrix::Zero(1, 1);
    const tinyMatrix one = tinyMatrix::Ones(1, 1);
    const double rho = 0.0005;
    if (tiny_setup(&s, zero, zero, zero, one, rho * one, rho, 1, 1, 5, 0))
        return false;
    tiny_initialize_sensitivity_matrices(s);
    const double expected = -1 / (4 * rho * rho);
    return std::abs(s->cache->dC1_drho(0, 0) / expected - 1) < 1e-6;
}

static bool supplied_sensitivities()
{
    TinySolver *s = nullptr;
    if (setup_problem(&s)) return false;
    s->settings->en_state_linear = 0;
    s->settings->adaptive_rho = 1;
    s->settings->check_termination = 10;
    // Model an externally supplied cache with zero derivatives. No lazy
    // initialization should be needed to remember the original rho.
    auto *c = s->cache;
    c->dKinf_drho = tinyMatrix::Zero(1, 2);
    c->dPinf_drho = tinyMatrix::Zero(2, 2);
    c->dC1_drho = tinyMatrix::Zero(1, 1);
    c->dC2_drho = tinyMatrix::Zero(2, 2);
    for (int i = 0; i < 3; ++i) {
        if (tiny_solve(s) || c->rho_base != 1.0 || !(c->rho >= 0.7 && c->rho <= 1.2))
            return false;
    }
    return true;
}

// Stop immediately after the first update. Up to this point the two runs
// have identical iterates, so the unscaled input dual must still agree.
static bool first_update(int recache)
{
    TinySolver *fixed = nullptr, *adaptive = nullptr;
    if (setup_problem(&fixed) || setup_problem(&adaptive)) return false;
    const double rho = 0.9;
    adaptive->settings->adaptive_rho = 1;
    adaptive->settings->adaptive_rho_recache = recache;
    adaptive->settings->adaptive_rho_min = adaptive->settings->adaptive_rho_max = rho;
    tinyMatrix xr = tinyMatrix::Zero(2, horizon);
    xr.row(0).setConstant(0.4);
    for (auto *s : {fixed, adaptive}) {
        s->settings->max_iter = 6;
        s->settings->check_termination = 10;
        if (tiny_set_x_ref(s, xr)) return false;
        tiny_solve(s);
        if (s->solution->iter != 6) return false;
    }
    auto *c = adaptive->cache;
    if (c->rho != rho || fixed->work->y.isZero() ||
        !fixed->work->y.isApprox(rho * adaptive->work->y, 1e-10) ||
        !c->C1.isApprox(c->Quu_inv) || !c->C2.isApprox(c->AmBKt))
        return false;
    if (recache) {
        return !tiny_set_cache_rho(fixed, rho) && c->Kinf.isApprox(fixed->cache->Kinf, 1e-10);
    }
    return c->Kinf.isApprox(fixed->cache->Kinf + (rho - 1) * c->dKinf_drho, 1e-10);
}

int main()
{
    if (!first_update(0) || !first_update(1)) {
        std::cerr << "Incorrect cache or dual rescaling on the first rho change\n";
        return 1;
    }
    if (!zero_residual(0) || !zero_residual(1)) {
        std::cerr << "Unclipped zero-residual adaptation corrupted the solver\n";
        return 1;
    }
    if (!small_penalty()) {
        std::cerr << "Sensitivity at small positive rho is incorrect\n";
        return 1;
    }
    if (!supplied_sensitivities()) {
        std::cerr << "The relative clipping band drifted across solves\n";
        return 1;
    }
    return 0;
}
