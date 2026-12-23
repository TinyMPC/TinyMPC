"""Which problem does the authors' rocket-landing program solve? (added after the first run)

The program has two consensus terms on the control (box and cone), but its cache
holds R + rho instead of R + 2 rho. The converged solution then belongs to an
input weight of R - rho = 0. Here that problem is solved exactly in closed loop,
without noise, N = 16, and the landing errors are compared with table2_tinympc.
"""
import cvxpy as cp
import numpy as np

from rocket_common import A, B, F, MU, NTOTAL, NU, NX, U_MAX, U_MIN, UREF, X0, riccati, xref

N, RHO = 16, 1.0


def landing_error(q, r, r_lin, cached):
    """q, r: quadratic weights; r_lin: weight in the linear input term; cached: Pinf."""
    x0, ref, last = cp.Parameter(NX), cp.Parameter((NX, N)), cp.Parameter(NX)
    x, u = cp.Variable((NX, N)), cp.Variable((NU, N - 1))
    root = np.linalg.cholesky(cached - RHO * np.eye(NX)).T
    cost = 0.5 * q * cp.sum_squares(x[:, :-1]) - q * cp.sum(cp.multiply(ref[:, :-1], x[:, :-1]))
    cost += 0.5 * r * cp.sum_squares(u) - r_lin * UREF[2] * cp.sum(u[2])
    cost += 0.5 * cp.sum_squares(root @ x[:, -1]) - last @ x[:, -1]
    problem = cp.Problem(cp.Minimize(cost), [
        x[:, 0] == x0, x[:, 1:] == A @ x[:, :-1] + B @ u + F[:, None] @ np.ones((1, N - 1)),
        u <= U_MAX, u >= U_MIN, cp.norm(u[:2], axis=0) <= MU * u[2]])
    state = X0.copy()
    for k in range(NTOTAL):
        now = np.array([xref(k + i) for i in range(N)]).T
        x0.value, ref.value, last.value = state, now, cached @ now[:, -1]
        problem.solve(solver="CLARABEL")
        state = A @ state + B @ u.value[:, 0] + F
    return np.linalg.norm(state)


def main():
    p100, p1000 = riccati(100 + RHO, 1 + RHO), riccati(1000 + RHO, 1 + RHO)
    print(f"EFF Q=100, R=1 as stated:                   landing error {landing_error(100, 1, 1, p100):.4f}")
    p100b = riccati(100 + RHO, 1 + 2 * RHO)  # terminal cost of a cache with R + 2 rho
    print(f"EFF Q=100, R=1, terminal cost with R + 2 rho: landing error {landing_error(100, 1, 1, p100b):.4f}")
    print(f"EFF Q=100, R=0, linear term 2 u_ref:        landing error {landing_error(100, 0, 2, p100):.4f}")
    print(f"EFF Q=1000, R=0, linear term u_ref:         landing error {landing_error(1000, 0, 1, p1000):.4f}")


if __name__ == "__main__":
    main()
