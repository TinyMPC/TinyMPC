"""Rocket soft-landing problem of the paper (Sec. V-A.2), shared by the scripts.

Data as in the authors' rocket_landing/gen_rocket.py and rocket_landing_mpc.cpp.
"""
import numpy as np

NX, NU, NTOTAL = 6, 3, 301
DT = 0.05
A = np.eye(NX)
A[:3, 3:] = DT * np.eye(3)
B = np.vstack([0.000125 * np.eye(3), 0.005 * np.eye(3)])
F = np.array([0.0, 0.0, -0.0122625, 0.0, 0.0, -0.4905])
XINIT = np.array([4.0, 2.0, 20.0, -3.0, 2.0, -4.5])
X0 = 1.1 * XINIT
U_MIN, U_MAX, MU = -10.0, 105.0, 0.25
UREF = np.array([0.0, 0.0, 10.0])


def xref(k):
    """Reference of the authors' C programs: straight line to 0 in NTOTAL steps."""
    return XINIT * (1.0 - k / NTOTAL) if k < NTOTAL else np.zeros(NX)


def violation(u, mu=MU):
    """Cone plus box excess of one control vector."""
    cone = max(0.0, np.hypot(u[0], u[1]) - mu * u[2])
    box = np.maximum(0.0, u - U_MAX).sum() + np.maximum(0.0, U_MIN - u).sum()
    return cone + box


def riccati(q, r, tol=1e-10):
    """Infinite-horizon LQR cost-to-go for diagonal weights q and r."""
    p = np.eye(NX)
    gain = np.zeros((NU, NX))
    for _ in range(20000):
        new = np.linalg.solve(r * np.eye(NU) + B.T @ p @ B, B.T @ p @ A)
        p = q * np.eye(NX) + A.T @ p @ (A - B @ new)
        if np.abs(new - gain).max() < tol:
            break
        gain = new
    return p
