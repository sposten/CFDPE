"""Explicit vs implicit time stepping for 1D diffusion, fixed ends at zero."""
import numpy as np
from scipy.linalg import solve_banded


def decay(n, d, t_end, method, nu=1.0):
    """sin(pi x) should shrink by exp(-pi^2 nu t). Returns (steps, ratio to exact)."""
    dx = 1 / n
    x = np.linspace(0, 1, n + 1)[1:-1]
    u = np.sin(np.pi * x)
    steps = max(1, round(t_end * nu / (d * dx**2)))
    d = t_end * nu / dx**2 / steps
    bands = np.ones((3, n - 1)) * np.array([[-d], [1 + 2 * d], [-d]])
    for _ in range(steps):
        if method == "explicit":
            g = np.pad(u, 1)
            u = u + d * (g[2:] - 2 * u + g[:-2])
        else:                                    # backward Euler: one tridiagonal solve
            u = solve_banded((1, 1), bands, u)
    return steps, np.abs(u).max() / np.exp(-np.pi**2 * nu * t_end)


if __name__ == "__main__":
    for method, d in (("explicit", 0.5), ("explicit", 0.51),
                      ("implicit", 0.5), ("implicit", 10), ("implicit", 100)):
        steps, ratio = decay(100, d, 0.1, method)
        print(f"{method} d={d:<5} steps={steps:5d}  computed/exact = {ratio:.4g}")
