#include <cmath>
#include <iostream>

#include "admm.hpp"
#include "rho_benchmark.hpp"
#include "tiny_api.hpp"
#include "tiny_api_constants.hpp"

#define DEBUG_MODULE "TINYALG"

#if defined(__GNUC__) || defined(__clang__)
#define TINY_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define TINY_RESTRICT __restrict
#else
#define TINY_RESTRICT
#endif

namespace {

// Fixed-size column-major y = A * x (A is ROWS x COLS, column-major).
// Accumulating column-by-column keeps y in SIMD registers, reads A with unit
// stride, avoids dynamic GEMV dispatch overhead, and preserves left-to-right
// column summation order.
template <int ROWS, int COLS>
static inline Matrix<tinytype, ROWS, 1> gemv_col_fixed(
    const tinytype *TINY_RESTRICT A,
    const tinytype *TINY_RESTRICT x)
{
    using ColVec = Matrix<tinytype, ROWS, 1>;
    ColVec y = Map<const ColVec>(A) * x[0];
    for (int c = 1; c < COLS; ++c) {
        y.noalias() += Map<const ColVec>(A + c * ROWS) * x[c];
    }
    return y;
}

// Fixed-size transpose column-major y = A^T * x (A is ROWS x COLS, column-major).
template <int ROWS, int COLS>
static inline Matrix<tinytype, COLS, 1> gemv_t_fixed(
    const tinytype *TINY_RESTRICT A,
    const tinytype *TINY_RESTRICT x)
{
    if constexpr (ROWS == 1) {
        return Map<const Matrix<tinytype, COLS, 1>>(A) * x[0];
    } else {
        using ColVec = Matrix<tinytype, ROWS, 1>;
        const Map<const ColVec> xv(x);
        Matrix<tinytype, COLS, 1> y;
        for (int c = 0; c < COLS; ++c) {
            y[c] = Map<const ColVec>(A + c * ROWS).dot(xv);
        }
        return y;
    }
}

// General dynamic-size column-major GEMV:
//   Accumulate == false: y  = A * x
//   Accumulate == true:  y += A * x
// 4-column unrolling cuts memory traffic on y by 4x while keeping inner row
// loops unit-stride for auto-vectorization and zero heap allocations.
template <bool Accumulate>
static inline void gemv_col_dyn(
    int rows, int cols,
    const tinytype *TINY_RESTRICT A,
    const tinytype *TINY_RESTRICT x,
    tinytype *TINY_RESTRICT y)
{
    int c = 0;
    if constexpr (!Accumulate) {
        if (cols >= 4) {
            const tinytype x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
            const tinytype *TINY_RESTRICT a0 = A;
            const tinytype *TINY_RESTRICT a1 = a0 + rows;
            const tinytype *TINY_RESTRICT a2 = a1 + rows;
            const tinytype *TINY_RESTRICT a3 = a2 + rows;
            for (int r = 0; r < rows; ++r) {
                y[r] = ((a0[r] * x0 + a1[r] * x1) + a2[r] * x2) + a3[r] * x3;
            }
            c = 4;
        } else if (cols > 0) {
            const tinytype x0 = x[0];
            for (int r = 0; r < rows; ++r) {
                y[r] = A[r] * x0;
            }
            c = 1;
        } else {
            for (int r = 0; r < rows; ++r) {
                y[r] = tinytype(0);
            }
            return;
        }
    }
    for (; c + 3 < cols; c += 4) {
        const tinytype xc0 = x[c], xc1 = x[c + 1], xc2 = x[c + 2], xc3 = x[c + 3];
        const tinytype *TINY_RESTRICT b0 = A + c * rows;
        const tinytype *TINY_RESTRICT b1 = b0 + rows;
        const tinytype *TINY_RESTRICT b2 = b1 + rows;
        const tinytype *TINY_RESTRICT b3 = b2 + rows;
        for (int r = 0; r < rows; ++r) {
            y[r] = (((y[r] + b0[r] * xc0) + b1[r] * xc1) + b2[r] * xc2) + b3[r] * xc3;
        }
    }
    for (; c < cols; ++c) {
        const tinytype xc = x[c];
        const tinytype *TINY_RESTRICT ac = A + c * rows;
        for (int r = 0; r < rows; ++r) {
            y[r] += ac[r] * xc;
        }
    }
}

static inline tinytype dot_contig(
    int n,
    const tinytype *TINY_RESTRICT a,
    const tinytype *TINY_RESTRICT b)
{
    return Map<const tinyVector>(a, n).dot(Map<const tinyVector>(b, n));
}

template <int NX, int NU>
static inline void backward_pass_grad_fixed(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const TinyCache *cache = solver->cache;
    const int N = work->N;
    if (N < 2) return;

    using VecX = Matrix<tinytype, NX, 1>;
    using VecU = Matrix<tinytype, NU, 1>;

    const tinytype *TINY_RESTRICT q_data = work->q.data();
    const tinytype *TINY_RESTRICT r_data = work->r.data();
    tinytype *TINY_RESTRICT p_data = work->p.data();
    tinytype *TINY_RESTRICT d_data = work->d.data();

    if constexpr (NX == 2 && NU == 1) {
        const tinytype b0 = work->Bdyn.data()[0], b1 = work->Bdyn.data()[1];
        const tinytype k0 = cache->Kinf.data()[0], k1 = cache->Kinf.data()[1];
        const tinytype qi = cache->Quu_inv.data()[0];
        const tinytype *am = cache->AmBKt.data();
        const tinytype a00 = am[0], a10 = am[1], a01 = am[2], a11 = am[3];
        const tinytype apf0 = cache->APf.data()[0], apf1 = cache->APf.data()[1];
        const tinytype bpf0 = cache->BPf.data()[0];

        tinytype p0 = p_data[(N - 1) * 2];
        tinytype p1 = p_data[(N - 1) * 2 + 1];

        for (int i = N - 2; i >= 0; --i) {
            const tinytype ri = r_data[i];
            d_data[i] = qi * (((b0 * p0 + b1 * p1) + ri) + bpf0);

            const tinytype tx0 = a00 * p0 + a01 * p1;
            const tinytype tx1 = a10 * p0 + a11 * p1;
            const int off = i * 2;
            p0 = ((q_data[off] + tx0) - k0 * ri) + apf0;
            p1 = ((q_data[off + 1] + tx1) - k1 * ri) + apf1;
            p_data[off] = p0;
            p_data[off + 1] = p1;
        }
        return;
    }

    if constexpr (NX == 4 && NU == 1) {
        const tinytype *bd = work->Bdyn.data();
        const tinytype b0 = bd[0], b1 = bd[1], b2 = bd[2], b3 = bd[3];
        const VecX k_vec = Map<const VecX>(cache->Kinf.data());
        const tinytype qi = cache->Quu_inv.data()[0];
        const tinytype *am = cache->AmBKt.data();
        const VecX c0 = Map<const VecX>(am);
        const VecX c1 = Map<const VecX>(am + 4);
        const VecX c2 = Map<const VecX>(am + 8);
        const VecX c3 = Map<const VecX>(am + 12);
        const VecX apf = Map<const VecX>(cache->APf.data());
        const tinytype bpf0 = cache->BPf.data()[0];

        tinytype p0 = p_data[(N - 1) * 4];
        tinytype p1 = p_data[(N - 1) * 4 + 1];
        tinytype p2 = p_data[(N - 1) * 4 + 2];
        tinytype p3 = p_data[(N - 1) * 4 + 3];

        for (int i = N - 2; i >= 0; --i) {
            const tinytype ri = r_data[i];
            const tinytype bp = ((b0 * p0 + b1 * p1) + b2 * p2) + b3 * p3;
            d_data[i] = qi * ((bp + ri) + bpf0);

            const VecX ap = ((c0 * p0 + c1 * p1) + c2 * p2) + c3 * p3;
            const Map<const VecX> q_i(q_data + i * 4);
            const VecX p_cur = ((q_i + ap) - k_vec * ri) + apf;
            Map<VecX>(p_data + i * 4) = p_cur;
            p0 = p_cur[0];
            p1 = p_cur[1];
            p2 = p_cur[2];
            p3 = p_cur[3];
        }
        return;
    }

    const tinytype *TINY_RESTRICT Bdyn = work->Bdyn.data();
    const tinytype *TINY_RESTRICT Kinf = cache->Kinf.data();
    const tinytype *TINY_RESTRICT Quu_inv = cache->Quu_inv.data();
    const tinytype *TINY_RESTRICT AmBKt = cache->AmBKt.data();
    const VecX APf = Map<const VecX>(cache->APf.data());
    const VecU BPf = Map<const VecU>(cache->BPf.data());

    for (int i = N - 2; i >= 0; --i) {
        const tinytype *TINY_RESTRICT p_next = p_data + (i + 1) * NX;
        const tinytype *TINY_RESTRICT r_i = r_data + i * NU;
        const Map<const VecU> r_vec(r_i);
        const Map<const VecX> q_i(q_data + i * NX);
        Map<VecU> d_i(d_data + i * NU);
        Map<VecX> p_i(p_data + i * NX);

        const VecU qu = (gemv_t_fixed<NX, NU>(Bdyn, p_next) + r_vec) + BPf;
        d_i.noalias() = gemv_col_fixed<NU, NU>(Quu_inv, qu.data());

        const VecX ap = gemv_col_fixed<NX, NX>(AmBKt, p_next);
        const VecX kr = gemv_t_fixed<NU, NX>(Kinf, r_i);
        p_i = ((q_i + ap) - kr) + APf;
    }
}

template <int NX, int NU>
static inline void forward_pass_fixed(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const TinyCache *cache = solver->cache;
    const int N = work->N;
    if (N < 2) return;

    using VecX = Matrix<tinytype, NX, 1>;
    using VecU = Matrix<tinytype, NU, 1>;

    const tinytype *TINY_RESTRICT d_data = work->d.data();
    tinytype *TINY_RESTRICT x_data = work->x.data();
    tinytype *TINY_RESTRICT u_data = work->u.data();

    if constexpr (NX == 2 && NU == 1) {
        const tinytype *ad = work->Adyn.data();
        const tinytype a00 = ad[0], a10 = ad[1], a01 = ad[2], a11 = ad[3];
        const tinytype b0 = work->Bdyn.data()[0], b1 = work->Bdyn.data()[1];
        const tinytype f0 = work->fdyn.data()[0], f1 = work->fdyn.data()[1];
        const tinytype k0 = cache->Kinf.data()[0], k1 = cache->Kinf.data()[1];

        tinytype x0 = x_data[0];
        tinytype x1 = x_data[1];

        for (int i = 0; i < N - 1; ++i) {
            const tinytype ui = -(k0 * x0 + k1 * x1) - d_data[i];
            u_data[i] = ui;

            const tinytype nx0 = ((a00 * x0 + a01 * x1) + b0 * ui) + f0;
            const tinytype nx1 = ((a10 * x0 + a11 * x1) + b1 * ui) + f1;
            x0 = nx0;
            x1 = nx1;
            const int nxt = (i + 1) * 2;
            x_data[nxt] = x0;
            x_data[nxt + 1] = x1;
        }
        return;
    }

    if constexpr (NX == 4 && NU == 1) {
        const tinytype *ad = work->Adyn.data();
        const VecX a0 = Map<const VecX>(ad);
        const VecX a1 = Map<const VecX>(ad + 4);
        const VecX a2 = Map<const VecX>(ad + 8);
        const VecX a3 = Map<const VecX>(ad + 12);
        const VecX b_vec = Map<const VecX>(work->Bdyn.data());
        const VecX f_vec = Map<const VecX>(work->fdyn.data());
        const tinytype *kd = cache->Kinf.data();
        const tinytype k0 = kd[0], k1 = kd[1], k2 = kd[2], k3 = kd[3];

        tinytype x0 = x_data[0], x1 = x_data[1], x2 = x_data[2], x3 = x_data[3];

        for (int i = 0; i < N - 1; ++i) {
            const tinytype kx = ((k0 * x0 + k1 * x1) + k2 * x2) + k3 * x3;
            const tinytype ui = -kx - d_data[i];
            u_data[i] = ui;

            const VecX ax = ((a0 * x0 + a1 * x1) + a2 * x2) + a3 * x3;
            const VecX xn = (ax + b_vec * ui) + f_vec;
            Map<VecX>(x_data + (i + 1) * 4) = xn;
            x0 = xn[0];
            x1 = xn[1];
            x2 = xn[2];
            x3 = xn[3];
        }
        return;
    }

    const tinytype *TINY_RESTRICT Adyn = work->Adyn.data();
    const tinytype *TINY_RESTRICT Bdyn = work->Bdyn.data();
    const VecX fdyn = Map<const VecX>(work->fdyn.data());
    const tinytype *TINY_RESTRICT Kinf = cache->Kinf.data();

    for (int i = 0; i < N - 1; ++i) {
        const tinytype *TINY_RESTRICT x_cur = x_data + i * NX;
        const Map<const VecU> d_i(d_data + i * NU);
        Map<VecU> u_i(u_data + i * NU);
        Map<VecX> x_next(x_data + (i + 1) * NX);

        const VecU u_cur = -gemv_col_fixed<NU, NX>(Kinf, x_cur) - d_i;
        u_i = u_cur;

        const VecX ax = gemv_col_fixed<NX, NX>(Adyn, x_cur);
        const VecX bu = gemv_col_fixed<NX, NU>(Bdyn, u_cur.data());
        x_next = (ax + bu) + fdyn;
    }
}

static void backward_pass_grad_dynamic(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const TinyCache *cache = solver->cache;
    const int nx = work->nx;
    const int nu = work->nu;
    const int N = work->N;
    if (N < 2) return;
    if (work->Qu.size() != nu) work->Qu.resize(nu);

    const tinytype *TINY_RESTRICT Bdyn = work->Bdyn.data();
    const tinytype *TINY_RESTRICT Kinf = cache->Kinf.data();
    const tinytype *TINY_RESTRICT Quu_inv = cache->Quu_inv.data();
    const tinytype *TINY_RESTRICT AmBKt = cache->AmBKt.data();
    const tinytype *TINY_RESTRICT APf = cache->APf.data();
    const tinytype *TINY_RESTRICT BPf = cache->BPf.data();

    const tinytype *TINY_RESTRICT q_data = work->q.data();
    const tinytype *TINY_RESTRICT r_data = work->r.data();
    tinytype *TINY_RESTRICT p_data = work->p.data();
    tinytype *TINY_RESTRICT d_data = work->d.data();
    tinytype *TINY_RESTRICT qu = work->Qu.data();

    for (int i = N - 2; i >= 0; --i) {
        const tinytype *TINY_RESTRICT p_next = p_data + (i + 1) * nx;
        const tinytype *TINY_RESTRICT r_i = r_data + i * nu;
        const tinytype *TINY_RESTRICT q_i = q_data + i * nx;
        tinytype *TINY_RESTRICT d_i = d_data + i * nu;
        tinytype *TINY_RESTRICT p_i = p_data + i * nx;

        for (int j = 0; j < nu; ++j) {
            qu[j] = (dot_contig(nx, Bdyn + j * nx, p_next) + r_i[j]) + BPf[j];
        }
        gemv_col_dyn<false>(nu, nu, Quu_inv, qu, d_i);

        gemv_col_dyn<false>(nx, nx, AmBKt, p_next, p_i);
        if (nu == 1) {
            const tinytype ri0 = r_i[0];
            for (int j = 0; j < nx; ++j) {
                p_i[j] = ((q_i[j] + p_i[j]) - Kinf[j] * ri0) + APf[j];
            }
        } else {
            for (int j = 0; j < nx; ++j) {
                const tinytype kr = dot_contig(nu, Kinf + j * nu, r_i);
                p_i[j] = ((q_i[j] + p_i[j]) - kr) + APf[j];
            }
        }
    }
}

static void forward_pass_dynamic(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const TinyCache *cache = solver->cache;
    const int nx = work->nx;
    const int nu = work->nu;
    const int N = work->N;
    if (N < 2) return;

    const tinytype *TINY_RESTRICT Adyn = work->Adyn.data();
    const tinytype *TINY_RESTRICT Bdyn = work->Bdyn.data();
    const tinytype *TINY_RESTRICT fdyn = work->fdyn.data();
    const tinytype *TINY_RESTRICT Kinf = cache->Kinf.data();

    const tinytype *TINY_RESTRICT d_data = work->d.data();
    tinytype *TINY_RESTRICT x_data = work->x.data();
    tinytype *TINY_RESTRICT u_data = work->u.data();

    for (int i = 0; i < N - 1; ++i) {
        const tinytype *TINY_RESTRICT x_i = x_data + i * nx;
        const tinytype *TINY_RESTRICT d_i = d_data + i * nu;
        tinytype *TINY_RESTRICT u_i = u_data + i * nu;
        tinytype *TINY_RESTRICT x_next = x_data + (i + 1) * nx;

        gemv_col_dyn<false>(nu, nx, Kinf, x_i, u_i);
        for (int j = 0; j < nu; ++j) {
            u_i[j] = -u_i[j] - d_i[j];
        }

        gemv_col_dyn<false>(nx, nx, Adyn, x_i, x_next);
        gemv_col_dyn<true>(nx, nu, Bdyn, u_i, x_next);
        for (int j = 0; j < nx; ++j) {
            x_next[j] += fdyn[j];
        }
    }
}

template <int NX, int NU>
static void riccati_pass_fixed(TinySolver *solver)
{
    backward_pass_grad_fixed<NX, NU>(solver);
    forward_pass_fixed<NX, NU>(solver);
}

static void riccati_pass_dynamic(TinySolver *solver)
{
    backward_pass_grad_dynamic(solver);
    forward_pass_dynamic(solver);
}

using PassFn = void (*)(TinySolver *);

static inline PassFn select_riccati_pass(int nx, int nu)
{
    if (nx == 2 && nu == 1) return &riccati_pass_fixed<2, 1>;
    if (nx == 4 && nu == 1) return &riccati_pass_fixed<4, 1>;
    if (nx == 6 && nu == 3) return &riccati_pass_fixed<6, 3>;
    if (nx == 12 && nu == 4) return &riccati_pass_fixed<12, 4>;
    return &riccati_pass_dynamic;
}

static inline void project_soc_inplace(Ref<tinyVector> s, float mu)
{
    const Index m = s.rows();
    const tinytype u0 = s(m - 1) * mu;
    const float a = static_cast<float>(s.head(m - 1).norm());

    if (a <= -u0) {
        s.setZero();
    } else if (a <= u0) {
        // Inside cone: unchanged
    } else if (a >= std::abs(u0)) {
        const tinytype scale = tinytype(0.5) * (tinytype(1) + u0 / a);
        s.head(m - 1) *= scale;
        s(m - 1) = scale * (a / mu);
    } else {
        s.setZero();
    }
}

template <typename RowExpr>
static inline void project_hyperplane_inplace(Ref<tinyVector> z, const RowExpr &a, tinytype b)
{
    const tinytype constraint_value = a.dot(z);
    if (constraint_value > b) {
        const tinytype dist = (constraint_value - b) / a.squaredNorm();
        z.noalias() -= dist * a.transpose();
    }
}

template <bool EnBound, bool ComputeRes>
static inline void update_bound_slack_dual_impl(
    Index n,
    const tinytype *TINY_RESTRICT x,
    const tinytype *TINY_RESTRICT lo,
    const tinytype *TINY_RESTRICT hi,
    const tinytype *TINY_RESTRICT v_old,
    tinytype *TINY_RESTRICT vnew,
    tinytype *TINY_RESTRICT g,
    tinytype &pri_max,
    tinytype &dua_max)
{
    tinytype pri = tinytype(0);
    tinytype dua = tinytype(0);
    for (Index k = 0; k < n; ++k) {
        const tinytype xi = x[k];
        const tinytype sum = xi + g[k];
        tinytype vn = sum;
        if constexpr (EnBound) {
            const tinytype l = lo[k];
            const tinytype h = hi[k];
            if (vn < l) vn = l;
            if (vn > h) vn = h;
        }
        vnew[k] = vn;
        g[k] = sum - vn;
        if constexpr (ComputeRes) {
            const tinytype p = std::abs(xi - vn);
            if (p > pri) pri = p;
            const tinytype d = std::abs(v_old[k] - vn);
            if (d > dua) dua = d;
        }
    }
    if constexpr (ComputeRes) {
        pri_max = pri;
        dua_max = dua;
    }
}

static inline void update_bound_slack_dual(
    bool en_bound,
    bool compute_res,
    const tinyMatrix &x,
    const tinyMatrix &lo,
    const tinyMatrix &hi,
    const tinyMatrix &v_old,
    tinyMatrix &vnew,
    tinyMatrix &g,
    tinytype &pri_max,
    tinytype &dua_max)
{
    const Index n = x.size();
    const bool apply_bounds = en_bound && lo.size() == n && hi.size() == n;
    const tinytype *xp = x.data();
    const tinytype *lop = apply_bounds ? lo.data() : nullptr;
    const tinytype *hip = apply_bounds ? hi.data() : nullptr;
    const tinytype *voldp = v_old.data();
    tinytype *vnewp = vnew.data();
    tinytype *gp = g.data();

    if (apply_bounds) {
        if (compute_res)
            update_bound_slack_dual_impl<true, true>(n, xp, lop, hip, voldp, vnewp, gp, pri_max, dua_max);
        else
            update_bound_slack_dual_impl<true, false>(n, xp, lop, hip, voldp, vnewp, gp, pri_max, dua_max);
    } else {
        if (compute_res)
            update_bound_slack_dual_impl<false, true>(n, xp, lop, hip, voldp, vnewp, gp, pri_max, dua_max);
        else
            update_bound_slack_dual_impl<false, false>(n, xp, lop, hip, voldp, vnewp, gp, pri_max, dua_max);
    }
}

template <bool UpdateDual>
static void update_extra_slack_impl(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const TinySettings *settings = solver->settings;
    const int N = work->N;

    if (settings->en_state_soc && work->numStateCones > 0) {
        work->vcnew.noalias() = work->x + work->gc;
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < work->numStateCones; ++k) {
                project_soc_inplace(
                    work->vcnew.block(work->Acx(k), i, work->qcx(k), 1),
                    static_cast<float>(work->cx(k)));
            }
        }
        if constexpr (UpdateDual) work->gc = (work->gc + work->x) - work->vcnew;
    }

    if (settings->en_input_soc && work->numInputCones > 0) {
        work->zcnew.noalias() = work->u + work->yc;
        for (int i = 0; i < N - 1; ++i) {
            for (int k = 0; k < work->numInputCones; ++k) {
                project_soc_inplace(
                    work->zcnew.block(work->Acu(k), i, work->qcu(k), 1),
                    static_cast<float>(work->cu(k)));
            }
        }
        if constexpr (UpdateDual) work->yc = (work->yc + work->u) - work->zcnew;
    }

    if (settings->en_state_linear) {
        work->vlnew.noalias() = work->x + work->gl;
        for (int i = 0; i < N; ++i) {
            auto col = work->vlnew.col(i);
            for (int k = 0; k < work->numStateLinear; ++k) {
                project_hyperplane_inplace(col, work->Alin_x.row(k), work->blin_x(k));
            }
        }
        if constexpr (UpdateDual) work->gl = (work->gl + work->x) - work->vlnew;
    }

    if (settings->en_input_linear) {
        work->zlnew.noalias() = work->u + work->yl;
        for (int i = 0; i < N - 1; ++i) {
            auto col = work->zlnew.col(i);
            for (int k = 0; k < work->numInputLinear; ++k) {
                project_hyperplane_inplace(col, work->Alin_u.row(k), work->blin_u(k));
            }
        }
        if constexpr (UpdateDual) work->yl = (work->yl + work->u) - work->zlnew;
    }

    if (settings->en_tv_state_linear) {
        work->vlnew_tv.noalias() = work->x + work->gl_tv;
        for (int i = 0; i < N; ++i) {
            auto col = work->vlnew_tv.col(i);
            const int row_base = work->numtvStateLinear * i;
            for (int k = 0; k < work->numtvStateLinear; ++k) {
                project_hyperplane_inplace(col, work->tv_Alin_x.row(row_base + k), work->tv_blin_x(k, i));
            }
        }
        if constexpr (UpdateDual) work->gl_tv = (work->gl_tv + work->x) - work->vlnew_tv;
    }

    if (settings->en_tv_input_linear) {
        work->zlnew_tv.noalias() = work->u + work->yl_tv;
        for (int i = 0; i < N - 1; ++i) {
            auto col = work->zlnew_tv.col(i);
            const int row_base = work->numtvInputLinear * i;
            for (int k = 0; k < work->numtvInputLinear; ++k) {
                project_hyperplane_inplace(col, work->tv_Alin_u.row(row_base + k), work->tv_blin_u(k, i));
            }
        }
        if constexpr (UpdateDual) work->yl_tv = (work->yl_tv + work->u) - work->zlnew_tv;
    }
}

static inline void precompute_base_p_term(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const int nx = work->nx;
    const int last = work->N - 1;
    const tinytype *TINY_RESTRICT pinf = solver->cache->Pinf.data();
    const tinytype *TINY_RESTRICT xref_last = work->Xref.data() + last * nx;
    tinytype *TINY_RESTRICT bp = work->base_p_term.data();
    for (int c = 0; c < nx; ++c) {
        const tinytype *TINY_RESTRICT pcol = pinf + c * nx;
        tinytype acc = tinytype(0);
        for (int r = 0; r < nx; ++r) {
            acc += xref_last[r] * pcol[r];
        }
        bp[c] = -acc;
    }
}

static void update_extra_linear_cost(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const TinySettings *settings = solver->settings;
    const tinytype rho = solver->cache->rho;
    const int last = work->N - 1;

    if (settings->en_state_soc && work->numStateCones > 0) {
        work->q.noalias() -= rho * (work->vcnew - work->gc);
        work->p.col(last).noalias() -= rho * (work->vcnew.col(last) - work->gc.col(last));
    }
    if (settings->en_state_linear) {
        work->q.noalias() -= rho * (work->vlnew - work->gl);
        work->p.col(last).noalias() -= rho * (work->vlnew.col(last) - work->gl.col(last));
    }
    if (settings->en_tv_state_linear) {
        work->q.noalias() -= rho * (work->vlnew_tv - work->gl_tv);
        work->p.col(last).noalias() -= rho * (work->vlnew_tv.col(last) - work->gl_tv.col(last));
    }
    if (settings->en_input_soc && work->numInputCones > 0) {
        work->r.noalias() -= rho * (work->zcnew - work->yc);
    }
    if (settings->en_input_linear) {
        work->r.noalias() -= rho * (work->zlnew - work->yl);
    }
    if (settings->en_tv_input_linear) {
        work->r.noalias() -= rho * (work->zlnew_tv - work->yl_tv);
    }
}

static inline void update_linear_cost_from_base(
    TinySolver *solver,
    const tinyMatrix &v_cur,
    const tinyMatrix &z_cur,
    bool has_extra_constraints)
{
    TinyWorkspace *work = solver->work;
    const tinytype rho = solver->cache->rho;
    const int nx = work->nx;
    const int last = work->N - 1;
    const Index n_x = work->q.size();
    const Index n_u = work->r.size();

    {
        const tinytype *TINY_RESTRICT bq = work->base_q.data();
        const tinytype *TINY_RESTRICT vc = v_cur.data();
        const tinytype *TINY_RESTRICT gp = work->g.data();
        tinytype *TINY_RESTRICT qp = work->q.data();
        for (Index k = 0; k < n_x; ++k) {
            qp[k] = bq[k] - rho * (vc[k] - gp[k]);
        }
    }

    {
        const tinytype *TINY_RESTRICT br = work->base_r.data();
        const tinytype *TINY_RESTRICT zc = z_cur.data();
        const tinytype *TINY_RESTRICT yp = work->y.data();
        tinytype *TINY_RESTRICT rp = work->r.data();
        for (Index k = 0; k < n_u; ++k) {
            rp[k] = br[k] - rho * (zc[k] - yp[k]);
        }
    }

    {
        const Index term_off = static_cast<Index>(last) * nx;
        const tinytype *TINY_RESTRICT bp = work->base_p_term.data();
        const tinytype *TINY_RESTRICT vc = v_cur.data() + term_off;
        const tinytype *TINY_RESTRICT gp = work->g.data() + term_off;
        tinytype *TINY_RESTRICT pp = work->p.data() + term_off;
        for (int k = 0; k < nx; ++k) {
            pp[k] = bp[k] - rho * (vc[k] - gp[k]);
        }
    }

    if (has_extra_constraints) {
        update_extra_linear_cost(solver);
    }
}

} // namespace

extern "C" {

/**
 * Update linear terms from Riccati backward pass
*/
void backward_pass_grad(TinySolver *solver)
{
    const int nx = solver->work->nx;
    const int nu = solver->work->nu;
    if (nx == 2 && nu == 1) { backward_pass_grad_fixed<2, 1>(solver); return; }
    if (nx == 4 && nu == 1) { backward_pass_grad_fixed<4, 1>(solver); return; }
    if (nx == 6 && nu == 3) { backward_pass_grad_fixed<6, 3>(solver); return; }
    if (nx == 12 && nu == 4) { backward_pass_grad_fixed<12, 4>(solver); return; }
    backward_pass_grad_dynamic(solver);
}

/**
 * Use LQR feedback policy to roll out trajectory
*/
void forward_pass(TinySolver *solver)
{
    const int nx = solver->work->nx;
    const int nu = solver->work->nu;
    if (nx == 2 && nu == 1) { forward_pass_fixed<2, 1>(solver); return; }
    if (nx == 4 && nu == 1) { forward_pass_fixed<4, 1>(solver); return; }
    if (nx == 6 && nu == 3) { forward_pass_fixed<6, 3>(solver); return; }
    if (nx == 12 && nu == 4) { forward_pass_fixed<12, 4>(solver); return; }
    forward_pass_dynamic(solver);
}

/**
 * Project a vector s onto the second order cone defined by mu
 * @param s, mu
 * @return projection onto cone if s is outside cone. Return s if s is inside cone.
*/
tinyVector project_soc(tinyVector s, float mu) {
    project_soc_inplace(s, mu);
    return s;
}

/**
 * Project a vector z onto a hyperplane defined by a^T z = b
 * Implements equation (21): ΠH(z) = z - (⟨z, a⟩ − b)/||a||² * a
 * @param z Vector to project
 * @param a Normal vector of the hyperplane
 * @param b Offset of the hyperplane
 * @return Projection of z onto the hyperplane
 */
tinyVector project_hyperplane(const tinyVector& z, const tinyVector& a, tinytype b) {
    tinytype dist = (a.dot(z) - b) / a.squaredNorm();
    return z - dist * a;
}

/**
 * Project slack (auxiliary) variables into their feasible domain, defined by
 * projection functions related to each constraint
 * TODO: pass in meta information with each constraint assigning it to a
 * projection function
*/
void update_slack(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const TinySettings *settings = solver->settings;

    // Update bound constraint slack variables for state
    if (settings->en_state_bound) {
        work->vnew.noalias() = work->x_max.cwiseMin(work->x_min.cwiseMax(work->x + work->g));
    } else {
        work->vnew.noalias() = work->x + work->g;
    }

    // Update bound constraint slack variables for input
    if (settings->en_input_bound) {
        work->znew.noalias() = work->u_max.cwiseMin(work->u_min.cwiseMax(work->u + work->y));
    } else {
        work->znew.noalias() = work->u + work->y;
    }

    update_extra_slack_impl<false>(solver);
}

/**
 * Update next iteration of dual variables by performing the augmented
 * lagrangian multiplier update
*/
void update_dual(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const TinySettings *settings = solver->settings;

    work->g = (work->g + work->x) - work->vnew;
    work->y = (work->y + work->u) - work->znew;

    if (settings->en_state_soc && work->numStateCones > 0) {
        work->gc = (work->gc + work->x) - work->vcnew;
    }
    if (settings->en_input_soc && work->numInputCones > 0) {
        work->yc = (work->yc + work->u) - work->zcnew;
    }
    if (settings->en_state_linear) {
        work->gl = (work->gl + work->x) - work->vlnew;
    }
    if (settings->en_input_linear) {
        work->yl = (work->yl + work->u) - work->zlnew;
    }
    if (settings->en_tv_state_linear) {
        work->gl_tv = (work->gl_tv + work->x) - work->vlnew_tv;
    }
    if (settings->en_tv_input_linear) {
        work->yl_tv = (work->yl_tv + work->u) - work->zlnew_tv;
    }
}

/**
 * Update linear control cost terms in the Riccati feedback using the changing
 * slack and dual variables from ADMM
*/
void update_linear_cost(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    const tinytype rho = solver->cache->rho;
    const int last = work->N - 1;

    work->q.noalias() = -(work->Xref.array().colwise() * work->Q.array()).matrix();
    work->q.noalias() -= rho * (work->vnew - work->g);

    work->r.noalias() = -(work->Uref.array().colwise() * work->R.array()).matrix();
    work->r.noalias() -= rho * (work->znew - work->y);

    work->p.col(last).noalias() = -(solver->cache->Pinf.transpose().lazyProduct(work->Xref.col(last)));
    work->p.col(last).noalias() -= rho * (work->vnew.col(last) - work->g.col(last));

    update_extra_linear_cost(solver);
}

/**
 * Check for termination condition by evaluating whether the largest absolute
 * primal and dual residuals for states and inputs are below threhold.
*/
bool termination_condition(TinySolver *solver)
{
    if (solver->settings->check_termination > 0 &&
        solver->work->iter % solver->settings->check_termination == 0)
    {
        solver->work->primal_residual_state = (solver->work->x - solver->work->vnew).cwiseAbs().maxCoeff();
        solver->work->dual_residual_state = ((solver->work->v - solver->work->vnew).cwiseAbs().maxCoeff()) * solver->cache->rho;
        solver->work->primal_residual_input = (solver->work->u - solver->work->znew).cwiseAbs().maxCoeff();
        solver->work->dual_residual_input = ((solver->work->z - solver->work->znew).cwiseAbs().maxCoeff()) * solver->cache->rho;

        if (solver->work->primal_residual_state < solver->settings->abs_pri_tol &&
            solver->work->primal_residual_input < solver->settings->abs_pri_tol &&
            solver->work->dual_residual_state < solver->settings->abs_dua_tol &&
            solver->work->dual_residual_input < solver->settings->abs_dua_tol)
        {
            return true;
        }
    }
    return false;
}

/**
 * Rescale the scaled dual variables after a change of rho
*/
static void rescale_duals(TinySolver *solver, tinytype scale)
{
    solver->work->g *= scale;
    solver->work->y *= scale;
    if (solver->settings->en_state_soc && solver->work->numStateCones > 0) solver->work->gc *= scale;
    if (solver->settings->en_input_soc && solver->work->numInputCones > 0) solver->work->yc *= scale;
    if (solver->settings->en_state_linear) solver->work->gl *= scale;
    if (solver->settings->en_input_linear) solver->work->yl *= scale;
    if (solver->settings->en_tv_state_linear) solver->work->gl_tv *= scale;
    if (solver->settings->en_tv_input_linear) solver->work->yl_tv *= scale;
}

int solve(TinySolver *solver)
{
    TinyWorkspace *work = solver->work;
    TinySettings *settings = solver->settings;
    TinyCache *cache = solver->cache;

    // Initialize variables
    solver->solution->solved = 0;
    solver->solution->iter = 0;
    work->status = 11; // TINY_UNSOLVED
    work->iter = 0;

    if (settings->adaptive_rho &&
        (!std::isfinite(cache->rho) || cache->rho <= 0)) {
        return 1;
    }

    // Setup for adaptive rho
    RhoAdapter adapter;
    adapter.clip = settings->adaptive_rho_enable_clipping;
    RhoBenchmarkResult rho_result;

    // Sensitivities are computed lazily so adaptive_rho can be enabled after tiny_setup
    if (settings->adaptive_rho && cache->dKinf_drho.size() == 0) {
        tiny_initialize_sensitivity_matrices(solver);
    }
    if (settings->adaptive_rho) {
        tinytype base = cache->rho_base > 0 ? cache->rho_base : cache->rho;
        adapter.rho_min = settings->adaptive_rho_min > 0 ? settings->adaptive_rho_min
                                                         : TINY_ADAPTIVE_RHO_MIN_SCALE * base;
        adapter.rho_max = settings->adaptive_rho_max > 0 ? settings->adaptive_rho_max
                                                         : TINY_ADAPTIVE_RHO_MAX_SCALE * base;
    }

    const int nx = work->nx;
    const int nu = work->nu;
    const int N = work->N;
    const int max_iter = settings->max_iter;

    // Initialize extra constraint slack variables if needed
    const bool en_state_soc = (settings->en_state_soc != 0 && work->numStateCones > 0);
    const bool en_input_soc = (settings->en_input_soc != 0 && work->numInputCones > 0);
    const bool has_extra_constraints =
        en_state_soc || en_input_soc ||
        settings->en_state_linear != 0 || settings->en_input_linear != 0 ||
        settings->en_tv_state_linear != 0 || settings->en_tv_input_linear != 0;

    if (en_state_soc) work->vcnew = work->x;
    if (en_input_soc) work->zcnew = work->u;
    if (settings->en_state_linear) work->vlnew = work->x;
    if (settings->en_input_linear) work->zlnew = work->u;
    if (settings->en_tv_state_linear) work->vlnew_tv = work->x;
    if (settings->en_tv_input_linear) work->zlnew_tv = work->u;

    if (max_iter > 0) {
        // Ensure preallocated scratch buffers match workspace dimensions
        if (work->Qu.size() != nu) work->Qu.resize(nu);
        if (work->base_q.rows() != nx || work->base_q.cols() != N) work->base_q.resize(nx, N);
        if (work->base_r.rows() != nu || work->base_r.cols() != N - 1) work->base_r.resize(nu, N - 1);
        if (work->base_p_term.size() != nx) work->base_p_term.resize(nx);

        // Hoist iteration-invariant reference cost terms out of the ADMM loop
        const tinytype *TINY_RESTRICT xref = work->Xref.data();
        const tinytype *TINY_RESTRICT qdiag = work->Q.data();
        tinytype *TINY_RESTRICT bq = work->base_q.data();
        for (int c = 0; c < N; ++c) {
            const int off = c * nx;
            for (int r = 0; r < nx; ++r) {
                bq[off + r] = -(xref[off + r] * qdiag[r]);
            }
        }

        const tinytype *TINY_RESTRICT uref = work->Uref.data();
        const tinytype *TINY_RESTRICT rdiag = work->R.data();
        tinytype *TINY_RESTRICT br = work->base_r.data();
        for (int c = 0; c < N - 1; ++c) {
            const int off = c * nu;
            for (int r = 0; r < nu; ++r) {
                br[off + r] = -(uref[off + r] * rdiag[r]);
            }
        }

        precompute_base_p_term(solver);
    }

    const int check_term = settings->check_termination;
    const tinytype pri_tol = settings->abs_pri_tol;
    const tinytype dua_tol = settings->abs_dua_tol;
    const bool en_state_bound = (settings->en_state_bound != 0);
    const bool en_input_bound = (settings->en_input_bound != 0);
    const PassFn riccati_fn = select_riccati_pass(nx, nu);

    // Track which matrix holds the latest slack for update_linear_cost so we can
    // swap v/vnew and z/znew in O(1) instead of copying them every iteration.
    const tinyMatrix *v_latest = &work->vnew;
    const tinyMatrix *z_latest = &work->znew;

    for (int i = 0; i < max_iter; i++)
    {
        // 1. Update linear control cost terms using hoisted reference terms, duals, and slacks
        update_linear_cost_from_base(solver, *v_latest, *z_latest, has_extra_constraints);

        // 2. Solve linear system with Riccati and roll out to get new trajectory
        riccati_fn(solver);

        work->iter += 1;
        const bool do_check = (check_term > 0 && (work->iter % check_term == 0));

        // 3. Fused bound slack projection, dual update, and unscaled residual reduction
        tinytype pri_x = tinytype(0), dua_x_raw = tinytype(0);
        tinytype pri_u = tinytype(0), dua_u_raw = tinytype(0);
        update_bound_slack_dual(
            en_state_bound, do_check,
            work->x, work->x_min, work->x_max, work->v, work->vnew, work->g,
            pri_x, dua_x_raw);
        update_bound_slack_dual(
            en_input_bound, do_check,
            work->u, work->u_min, work->u_max, work->z, work->znew, work->y,
            pri_u, dua_u_raw);

        if (has_extra_constraints) {
            update_extra_slack_impl<true>(solver);
        }

        // 4. Handle adaptive rho if enabled
        if (settings->adaptive_rho && i > 0 && i % 5 == 0) {
            benchmark_rho_adaptation(
                &adapter,
                work->x,
                work->u,
                work->vnew,
                work->znew,
                work->g,
                work->y,
                cache,
                work,
                N,
                &rho_result
            );

            // Update matrices using Taylor expansion or exact recache, then rescale the scaled
            // dual variables (y = lambda / rho) so lambda is unchanged
            tinytype old_rho = cache->rho;
            if (rho_result.final_rho != old_rho) {
                if (settings->adaptive_rho_recache) {
                    tiny_set_cache_rho(solver, rho_result.final_rho);
                } else {
                    update_matrices_with_derivatives(cache, work, rho_result.final_rho);
                }
                rescale_duals(solver, old_rho / cache->rho);
                precompute_base_p_term(solver);
            }
        }

        // 5. Check for termination using current cache->rho
        if (do_check) {
            const tinytype rho = cache->rho;
            const tinytype dua_x = dua_x_raw * rho;
            const tinytype dua_u = dua_u_raw * rho;
            work->primal_residual_state = pri_x;
            work->dual_residual_state = dua_x;
            work->primal_residual_input = pri_u;
            work->dual_residual_input = dua_u;

            if (pri_x < pri_tol && pri_u < pri_tol &&
                dua_x < dua_tol && dua_u < dua_tol)
            {
                work->status = 1; // TINY_SOLVED

                // Save solution
                solver->solution->iter = work->iter;
                solver->solution->solved = 1;
                solver->solution->x = work->vnew;
                solver->solution->u = work->znew;

                std::cout << "Solver converged in " << work->iter << " iterations" << std::endl;

                return 0;
            }
        }

        // 6. Advance previous slack variables in O(1) via buffer swap between iterations;
        //    on the final non-converged iteration, copy to leave v == vnew and z == znew.
        if (i + 1 < max_iter) {
            work->v.swap(work->vnew);
            work->z.swap(work->znew);
            v_latest = &work->v;
            z_latest = &work->z;
        } else {
            work->v = work->vnew;
            work->z = work->znew;
        }
    }

    solver->solution->iter = work->iter;
    solver->solution->solved = 0;
    solver->solution->x = work->vnew;
    solver->solution->u = work->znew;
    return 1;
}

} /* extern "C" */
