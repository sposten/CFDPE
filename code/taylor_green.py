"""Verify the cavity solver's order of accuracy against an exact solution.

The Taylor-Green vortex fits in a unit box with slip walls:
    u =  sin(pi x) cos(pi y) exp(-2 pi^2 nu t)
    v = -cos(pi x) sin(pi y) exp(-2 pi^2 nu t)
It solves the full Navier-Stokes equations, pressure included.
"""
import numpy as np

from cavity import apply_walls, momentum_rhs, poisson_eigenvalues, project


def error(n, nu=0.05, t_end=0.5):
    h = 1.0 / n
    xf, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    u, v = np.zeros((n + 1, n + 2)), np.zeros((n + 2, n + 1))
    exact_u = np.sin(np.pi * xf)[:, None] * np.cos(np.pi * xc)[None, :]
    exact_v = -np.cos(np.pi * xc)[:, None] * np.sin(np.pi * xf)[None, :]
    u[:, 1:-1], v[1:-1, :] = exact_u, exact_v
    apply_walls(u, v, slip=True)
    steps = int(np.ceil(t_end / (0.2 * h**2 / nu)))   # dt ~ h^2: both errors 2nd order
    dt, lam = t_end / steps, poisson_eigenvalues(n, n, h)
    for _ in range(steps):
        du, dv = momentum_rhs(u, v, h, nu)
        u[1:-1, 1:-1] += dt * du
        v[1:-1, 1:-1] += dt * dv
        project(u, v, h, dt, lam)
        apply_walls(u, v, slip=True)
    return np.abs(u[:, 1:-1] - exact_u * np.exp(-2 * np.pi**2 * nu * t_end)).max()


if __name__ == "__main__":
    previous = None
    for n in (16, 32, 64, 128):
        e = error(n)
        order = f"  order {np.log2(previous / e):.2f}" if previous else ""
        print(f"n={n:4d}  max error in u = {e:.3e}{order}")
        previous = e
