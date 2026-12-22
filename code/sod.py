"""Sod's shock tube: 1D compressible Euler equations with a Rusanov flux."""
import numpy as np
from scipy.optimize import brentq

G = 1.4


def primitive(q):
    rho, m, e = q
    u = m / rho
    return rho, u, (G - 1) * (e - 0.5 * rho * u**2)


def flux(q):
    rho, u, p = primitive(q)
    return np.array([rho * u, rho * u**2 + p, u * (q[2] + p)])


def solve(n=400, t_end=0.2, cfl=0.5):
    x = (np.arange(n) + 0.5) / n
    rho = np.where(x < 0.5, 1.0, 0.125)
    p = np.where(x < 0.5, 1.0, 0.1)
    q = np.array([rho, 0 * x, p / (G - 1)])
    t = 0.0
    while t < t_end:
        g = np.pad(q, ((0, 0), (1, 1)), mode="edge")
        rho, u, p = primitive(g)
        s = np.abs(u) + np.sqrt(G * p / rho)          # fastest wave in each cell
        dt = min(cfl / n / s.max(), t_end - t)
        a = np.maximum(s[:-1], s[1:])
        f = flux(g)
        face = 0.5 * (f[:, :-1] + f[:, 1:]) - 0.5 * a * (g[:, 1:] - g[:, :-1])
        q = q - dt * n * np.diff(face, axis=1)
        t += dt
    return x, primitive(q)


def exact(x, t=0.2):
    """Exact Riemann solution for Sod's states (left rarefaction, right shock)."""
    r1, p1, r5, p5 = 1.0, 1.0, 0.125, 0.1
    c1, c5 = np.sqrt(G * p1 / r1), np.sqrt(G * p5 / r5)
    shock_u = lambda p: (p / p5 - 1) * c5 / G / np.sqrt((G + 1) / (2 * G) * (p / p5 - 1) + 1)
    fan_u = lambda p: 2 * c1 / (G - 1) * (1 - (p / p1) ** ((G - 1) / (2 * G)))
    ps = brentq(lambda p: shock_u(p) - fan_u(p), p5, p1)
    us = fan_u(ps)
    r3 = r1 * (ps / p1) ** (1 / G)
    k = (G - 1) / (G + 1)
    r4 = r5 * (ps / p5 + k) / (k * ps / p5 + 1)
    speed = c5 * np.sqrt((G + 1) / (2 * G) * (ps / p5 - 1) + 1)
    xi = (x - 0.5) / t
    cfan = 2 / (G + 1) * (c1 - 0.5 * (G - 1) * xi)
    rho = np.select([xi < -c1, xi < us - np.sqrt(G * ps / r3), xi < us, xi < speed],
                    [r1, r1 * (cfan / c1) ** (2 / (G - 1)), r3, r4], r5)
    return rho, ps, us, speed


if __name__ == "__main__":
    for n in (100, 400, 1600):
        x, (rho, u, p) = solve(n)
        ref, ps, us, speed = exact(x)
        print(f"n={n:5d}  L1 density error = {np.abs(rho - ref).mean():.5f}")
    print(f"exact: p*={ps:.5f}  u*={us:.5f}  shock speed={speed:.5f}")
