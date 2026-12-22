"""How many iterations does each linear solver need for the same Poisson problem?

Solves -laplacian(p) = f on the unit square with p = 0 on the boundary,
n x n interior points, starting from zero, until the residual has dropped by 1e6.
"""
import sys
import time

import numpy as np


def apply_A(p, h):
    q = np.pad(p, 1)
    return (4 * p - q[2:, 1:-1] - q[:-2, 1:-1] - q[1:-1, 2:] - q[1:-1, :-2]) / h**2


def jacobi(f, h, tol=1e-6, omega=1.0, sweeps=None, p=None):
    p = np.zeros_like(f) if p is None else p
    target, k = tol * np.linalg.norm(f), 0
    while True:
        r = f - apply_A(p, h)
        if sweeps is None and np.linalg.norm(r) <= target or k == sweeps:
            return p, k
        p = p + omega * r * h**2 / 4
        k += 1


def conjugate_gradient(f, h, tol=1e-6):
    p, r = np.zeros_like(f), f.copy()
    d, rr, k = r.copy(), (r * r).sum(), 0
    target = tol * np.linalg.norm(f)
    while np.sqrt(rr) > target:
        Ad = apply_A(d, h)
        alpha = rr / (d * Ad).sum()
        p += alpha * d
        r -= alpha * Ad
        rr, old = (r * r).sum(), rr
        d = r + rr / old * d
        k += 1
    return p, k


def restrict(r):
    """Full weighting onto every second point; n must be 2^k - 1."""
    q = np.pad(r, 1)
    c = q[2:-1:2, 2:-1:2] * 4
    c += 2 * (q[1:-2:2, 2:-1:2] + q[3::2, 2:-1:2] + q[2:-1:2, 1:-2:2] + q[2:-1:2, 3::2])
    c += q[1:-2:2, 1:-2:2] + q[3::2, 1:-2:2] + q[1:-2:2, 3::2] + q[3::2, 3::2]
    return c / 16


def prolong(c):
    """Bilinear interpolation back to the fine grid."""
    n = 2 * c.shape[0] + 1
    q = np.zeros((n + 2, n + 2))
    q[2:-1:2, 2:-1:2] = c
    q[1:-1:2, :] = 0.5 * (q[0:-2:2, :] + q[2::2, :])
    q[:, 1:-1:2] = 0.5 * (q[:, 0:-2:2] + q[:, 2::2])
    return q[1:-1, 1:-1]


def v_cycle(p, f, h):
    if f.shape[0] == 1:
        return f * h**2 / 4
    p, _ = jacobi(f, h, omega=0.8, sweeps=2, p=p)
    coarse = restrict(f - apply_A(p, h))
    p = p + prolong(v_cycle(np.zeros_like(coarse), coarse, 2 * h))
    p, _ = jacobi(f, h, omega=0.8, sweeps=2, p=p)
    return p


def multigrid(f, h, tol=1e-6):
    p, k = np.zeros_like(f), 0
    while np.linalg.norm(f - apply_A(p, h)) > tol * np.linalg.norm(f):
        p = v_cycle(p, f, h)
        k += 1
    return p, k


if __name__ == "__main__":
    sizes = list(map(int, sys.argv[1:])) or [31, 63, 127, 255]
    print("     n     Jacobi          CG     multigrid V-cycles")
    for n in sizes:
        h = 1 / (n + 1)
        f = np.random.default_rng(0).standard_normal((n, n))
        cells = []
        for solver in (jacobi, conjugate_gradient, multigrid):
            t0 = time.perf_counter()
            p, k = solver(f, h)
            cells.append(f"{k:6d} ({time.perf_counter()-t0:6.3f}s)")
        print(f"{n:6d} " + " ".join(cells))
