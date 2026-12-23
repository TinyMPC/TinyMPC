"""Table II of the paper for ECOS and SCS: rocket landing with capped iterations.

The problem is built with CVXPY as in the authors' gen_rocket.py; the solver
settings are those of their generated Teensy programs. The Python packages of
ECOS and SCS replace the generated C code (same algorithms, newer releases).
Usage: table2_baselines.py [q] [r]    state and input weight (default 1000 1)
"""
import sys
import warnings

import cvxpy as cp
import ecos
import numpy as np
import scs

from rocket_common import (A, B, F, MU, NTOTAL, NU, NX, U_MAX, U_MIN, UREF, X0,
                           violation, xref)

N = 16
BUDGETS = {"ECOS": {1000: 150, 20: 3, 10: 1}, "SCS": {1000: 1650, 20: 33, 10: 16, 2: 3}}


class Rocket:
    """Canonical solver data that depend linearly on x0 and on the linear cost."""

    def __init__(self, solver, q, r):
        nz = N * NX + (N - 1) * NU
        self.q, self.r = q, r
        self.x0 = cp.Parameter(NX, value=np.zeros(NX))
        self.lin = cp.Parameter(nz, value=np.zeros(nz))
        z = cp.Variable(nz)
        weights = np.concatenate([np.tile(np.r_[q * np.ones(NX), r * np.ones(NU)], N - 1),
                                  q * np.ones(NX)])
        xs = [z[k * (NX + NU):k * (NX + NU) + NX] for k in range(N)]
        us = [z[k * (NX + NU) + NX:(k + 1) * (NX + NU)] for k in range(N - 1)]
        con = [A @ xs[k] + B @ us[k] + F == xs[k + 1] for k in range(N - 1)]
        con.append(xs[0] == self.x0)
        con += [cp.norm(u[:2]) <= MU * u[2] for u in us]
        for u in us:
            con += [u <= U_MAX, u >= U_MIN]
        obj = 0.5 * cp.sum_squares(np.diag(np.sqrt(weights)) @ z) + self.lin @ z
        self.prob = cp.Problem(cp.Minimize(obj), con)
        self.solver = solver
        self.z = z
        self.base, _, inv = self.prob.get_problem_data(solver)
        # position of z in the last canonical variable vector (ECOS puts an
        # epigraph variable in front of it)
        offsets = [v.var_offsets[z.id] for v in inv
                   if z.id in getattr(v, "var_offsets", {})]
        self.offset = offsets[-1]
        keys = ("b", "c") if solver == "SCS" else ("b", "c", "h")
        self.maps = {}
        for key in keys:
            cols = []
            for par in (self.x0, self.lin):
                for i in range(par.size):
                    val = np.zeros(par.size)
                    val[i] = 1.0
                    par.value = val
                    cols.append(self.prob.get_problem_data(solver)[0][key] - self.base[key])
                par.value = np.zeros(par.size)
            self.maps[key] = np.array(cols).T

    def data(self, x, k):
        lin = np.concatenate([np.concatenate([-self.q * xref(k + i), -self.r * UREF])
                              for i in range(N)])[:-NU]
        par = np.concatenate([x, lin])
        return {key: self.base[key] + m @ par for key, m in self.maps.items()}

    def control(self, sol):
        return sol[self.offset + NX:self.offset + NX + NU]


def run(rocket, cap, seed, warm):
    rng = np.random.default_rng(seed) if seed else None
    x, total, iters, work = X0.copy(), 0.0, [], None
    for k in range(NTOTAL):
        d = rocket.data(x, k)
        base = rocket.base
        if rocket.solver == "SCS":
            if work is None:
                dims = base["dims"]
                work = scs.SCS({"P": base["P"], "A": base["A"], "b": d["b"], "c": d["c"]},
                               {"z": dims.zero, "l": dims.nonneg, "q": dims.soc},
                               verbose=False, eps_abs=1e-2, eps_rel=1e-3, max_iters=cap,
                               acceleration_lookback=0)
            else:
                work.update(b=d["b"], c=d["c"])
            res = work.solve(warm_start=warm and k > 0)
        else:
            dims = base["dims"]
            res = ecos.solve(d["c"], base["G"], d["h"],
                             {"l": dims.nonneg, "q": dims.soc}, base["A"], d["b"],
                             abstol=1e-2, reltol=1e-3, max_iters=cap, verbose=False)
        iters.append(res["info"]["iter"])
        u = rocket.control(res["x"])
        if not np.all(np.isfinite(u)):
            return float("nan"), float("nan"), iters
        total += violation(u)
        x = A @ x + B @ u + F
        if rng is not None:
            x += rng.uniform(-0.01, 0.01, NX)
    return total, float(np.linalg.norm(x)), iters


def main():
    warnings.simplefilter("ignore", FutureWarning)
    q = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0
    r = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    for solver, budgets in BUDGETS.items():
        rocket = Rocket(solver, q, r)
        print(f"# {solver}: {rocket.base['A'].shape} constraint matrix, u0 at column {rocket.offset + NX}")
        for warm in ((False, True) if solver == "SCS" else (False,)):
            for ms, cap in budgets.items():
                for seed in range(6):
                    viol, err, iters = run(rocket, cap, seed, warm)
                    print(f"T2 {solver} warm={int(warm)} q={q:g} r={r:g} ms={ms} cap={cap} seed={seed} "
                          f"viol={viol:.4f} err={err:.4f} iter_mean={np.mean(iters):.1f} iter_max={max(iters)}",
                          flush=True)


if __name__ == "__main__":
    main()
