#pragma once

#include "tinympc/tiny_api.hpp"
#include <limits>

constexpr int horizon = 16;
constexpr double inf = std::numeric_limits<double>::infinity();

inline int setup_problem(TinySolver **out)
{
    tinyMatrix A(2, 2), B(2, 1), Q(2, 2), R(1, 1);
    A << 1, 0.1, 0, 1;
    B << 0.005, 0.1;
    Q << 10, 0, 0, 1;
    R << 0.2;
    if (tiny_setup(out, A, B, tinyVector::Zero(2), Q, R, 1.0, 2, 1, horizon, 0))
        return 1;

    TinySolver *s = *out;
    s->settings->abs_pri_tol = s->settings->abs_dua_tol = 1e-6;
    s->settings->max_iter = 500;
    s->settings->en_state_bound = s->settings->en_input_bound = 1;
    s->settings->en_state_linear = 1;
    tinyMatrix xmax = tinyMatrix::Constant(2, horizon, inf);
    xmax(1, 3) = 0.7123456789012345;
    tinyMatrix umax = tinyMatrix::Constant(1, horizon - 1, 0.75);
    if (tiny_set_bound_constraints(s, -xmax, xmax, -umax, umax))
        return 1;
    // Two state penalties and one input penalty exercise asymmetric cache updates.
    return tiny_set_linear_constraints(s, tinyMatrix::Identity(2, 2),
                                       tinyVector::Ones(2), tinyMatrix(0, 1), tinyVector(0));
}
