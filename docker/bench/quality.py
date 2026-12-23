"""Do the solvers agree on the same conic problem? (check made for this replication)

Usage: quality.py name=program [name=program ...]
States: noise-free closed loop driven by Clarabel, 301 steps, N=16.
Reference: Clarabel, tolerance 1e-9, with the terminal cost that each TinyMPC
build uses (Pinf - rho I), which is the choice most favourable to it.
"""
import subprocess
import sys

import cvxpy as cp
import numpy as np

from rocket_common import (A, B, F, MU, NTOTAL, NU, NX, U_MAX, U_MIN, UREF, X0,
                           riccati, violation, xref)

N, RHO = 16, 1.0
WEIGHTS = ((100.0, 1.0), (1000.0, 1.0))  # authors' TinyMPC program; their ECOS and SCS programs
TOL, MAX_ITER = 1e-4, 50000


class Reference:
    def __init__(self, qn, q, r, mu=MU):
        self.x0, self.ref = cp.Parameter(NX), cp.Parameter((NX, N))
        x, self.u = cp.Variable((NX, N)), cp.Variable((NU, N - 1))
        self.x = x
        root = np.linalg.cholesky(qn).T
        self.rootref = cp.Parameter(NX)
        self.root = root
        cost = q * cp.sum_squares(x[:, :-1] - self.ref[:, :-1])
        cost += r * cp.sum_squares(self.u - np.tile(UREF[:, None], N - 1))
        cost += cp.sum_squares(root @ x[:, -1] - self.rootref)
        con = [x[:, 0] == self.x0, x[:, 1:] == A @ x[:, :-1] + B @ self.u + F[:, None] @ np.ones((1, N - 1)),
               self.u <= U_MAX, self.u >= U_MIN,
               cp.norm(self.u[:2], axis=0) <= mu * self.u[2]]
        self.prob = cp.Problem(cp.Minimize(0.5 * cost), con)

    def solve(self, x, k, solver="CLARABEL", **opts):
        ref = np.array([xref(k + i) for i in range(N)]).T
        self.x0.value, self.ref.value, self.rootref.value = x, ref, self.root @ ref[:, -1]
        if solver == "CLARABEL":
            opts = dict(tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
        try:
            self.prob.solve(solver=solver, **opts)
        except cp.error.SolverError:
            return np.full(NU, np.nan)
        return np.full(NU, np.nan) if self.u.value is None else self.u.value[:, 0].copy()


def error(u, best):
    return np.linalg.norm(u - best, axis=1) / np.maximum(1.0, np.linalg.norm(best, axis=1))


def report(name, u, best, active, mu, extra=""):
    ok = np.all(np.isfinite(u), axis=1)
    e = error(u[ok], best[ok]) * 100
    act = active[ok]
    parts = [f"{t}: median {np.median(e[m]):.4f} % max {e[m].max():.3f} %"
             for t, m in (("all", np.ones(len(e), bool)), ("cone active", act), ("inactive", ~act)) if m.any()]
    viol = max(violation(v, mu) for v in u[ok])
    print(f"QUAL {name:<24s} error of u0, " + ", ".join(parts)
          + f"; max violation {viol:.4f}; no solution {np.sum(~ok)}; {extra}", flush=True)


def landing_states(ref):
    """Noise-free closed loop of the landing problem, driven by exact solutions."""
    x, states = X0.copy(), []
    for k in range(NTOTAL):
        states.append((k, x.copy()))
        x = A @ x + B @ ref.solve(x, k) + F
    print(f"landing error with exact solutions {np.linalg.norm(x):.4f}")
    return states


def hover_states(_):
    """Our own test: 200 random states near the goal, zero reference (k = NTOTAL).

    The thrust is not saturated here, so the cone alone limits the control.
    """
    rng = np.random.default_rng(1)
    return [(NTOTAL, rng.uniform(-1, 1, NX) * np.r_[2, 2, 2, 1, 1, 1]) for _ in range(200)]


def rising_states(_):
    """Our own test: as hover_states, but above the goal and moving up.

    The thrust is low, so wide cones also limit the control.
    """
    return [(k, s + np.r_[0, 0, 3, 0, 0, 4]) for k, s in hover_states(_)]


def compare(q, r, name, make_states, mu=MU):
    p = riccati(q + RHO, r + RHO) - RHO * np.eye(NX)
    ref = Reference(p, q, r, mu)
    print(f"== {name}, Q={q:g} R={r:g} mu={mu:g}")
    states = make_states(ref)
    best = np.array([ref.solve(s, k) for k, s in states])
    active = np.hypot(best[:, 0], best[:, 1]) > mu * best[:, 2] - 1e-3
    print(f"{len(states)} states, first control on the cone in {active.sum()}")
    for solver, opts in (("ECOS", dict(abstol=TOL, reltol=TOL, feastol=TOL)),
                         ("SCS", dict(eps_abs=TOL, eps_rel=TOL, acceleration_lookback=0, max_iters=100000))):
        u = np.array([ref.solve(s, k, solver, **opts) for k, s in states])
        report(solver + " (control)", u, best, active, mu)
    text = "".join(f"{k} " + " ".join(f"{v:.17g}" for v in s) + "\n" for k, s in states)
    for arg in sys.argv[1:]:
        name, prog = arg.split("=", 1)
        out = subprocess.run([prog, str(q), str(r), str(RHO), str(TOL), str(MAX_ITER), str(N), str(mu)],
                             input=text, capture_output=True, text=True, check=True).stdout.split("\n")
        a, b, c = map(float, out[0].split()[1:])
        qn = np.block([[a * np.eye(3), b * np.eye(3)], [b * np.eye(3), c * np.eye(3)]]) - RHO * np.eye(NX)
        own = Reference(qn, q, r, mu)
        target = np.array([own.solve(s, k) for k, s in states])
        rows = np.array([[float(v) for v in line.split()] for line in out[1:] if line])
        act = np.hypot(target[:, 0], target[:, 1]) > mu * target[:, 2] - 1e-3
        info = (f"iterations median {np.median(rows[:, 0]):.0f} max {rows[:, 0].max():.0f}, "
                f"solved {int(rows[:, 1].sum())}/{len(rows)}, mallocs per iteration {np.sum(rows[:, -1]) / rows[:, 0].sum():.1f}")
        report(name, rows[:, 2:5], target, act, mu, info)
        np.savetxt(sys.stdout, np.c_[target, rows[:, 2:5]][[0, 20, 60]], fmt="%9.4f",
                   header="steps 0, 20, 60: Clarabel u0 | TinyMPC u0")


def main():
    for q, r in WEIGHTS:
        compare(q, r, "rocket landing", landing_states)
    compare(100.0, 1.0, "near hover (our own test)", hover_states)
    for mu in (0.5, 1.0, 2.0):  # the released projection is exact for mu = 1
        compare(100.0, 1.0, "near hover, rising (our own test)", rising_states, mu)


if __name__ == "__main__":
    main()
