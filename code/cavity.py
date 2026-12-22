"""Lid-driven cavity: a 2D incompressible Navier-Stokes solver in NumPy.

Staggered (MAC) grid, second-order central differences, forward Euler in time,
Chorin's projection method, and a fast cosine-transform Poisson solve.
Unit square, unit lid speed, so the Reynolds number is 1/nu.

Array layout: index [i, j] means x then y. One layer of ghost values sits
outside the walls for the velocity component that runs parallel to them.
"""
import sys
import time

import numpy as np
from scipy.fft import dctn, idctn


def poisson_eigenvalues(nx, ny, h):
    """Eigenvalues of the 5-point Laplacian with zero-gradient walls."""
    kx = 2 * (np.cos(np.pi * np.arange(nx) / nx) - 1) / h**2
    ky = 2 * (np.cos(np.pi * np.arange(ny) / ny) - 1) / h**2
    lam = kx[:, None] + ky[None, :]
    lam[0, 0] = 1.0                      # placeholder; that mode is zeroed below
    return lam


def solve_poisson(rhs, lam):
    """Solve laplacian(p) = rhs exactly (to round-off) on the grid."""
    c = dctn(rhs, type=2)
    c /= lam
    c[0, 0] = 0.0                        # pressure is only known up to a constant
    return idctn(c, type=2)


def apply_walls(u, v, lid=1.0, slip=False):
    """Set wall-normal velocities to zero and fill the ghost layers."""
    u[0, :] = u[-1, :] = 0.0
    v[:, 0] = v[:, -1] = 0.0
    s = 1.0 if slip else -1.0            # slip: mirror; no-slip: average is zero
    u[:, 0] = s * u[:, 1]
    u[:, -1] = s * u[:, -2] + (0.0 if slip else 2 * lid)
    v[0, :] = s * v[1, :]
    v[-1, :] = s * v[-2, :]


def momentum_rhs(u, v, h, nu):
    """Advection + diffusion for the interior u and v faces."""
    uc = 0.5 * (u[1:, 1:-1] + u[:-1, 1:-1])      # u at cell centers
    vc = 0.5 * (v[1:-1, 1:] + v[1:-1, :-1])      # v at cell centers
    uk = 0.5 * (u[:, 1:] + u[:, :-1])            # u at cell corners
    vk = 0.5 * (v[1:, :] + v[:-1, :])            # v at cell corners
    uv = uk * vk

    lap_u = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2]
             - 4 * u[1:-1, 1:-1]) / h**2
    lap_v = (v[2:, 1:-1] + v[:-2, 1:-1] + v[1:-1, 2:] + v[1:-1, :-2]
             - 4 * v[1:-1, 1:-1]) / h**2

    du = -(np.diff(uc**2, axis=0) + np.diff(uv[1:-1, :], axis=1)) / h + nu * lap_u
    dv = -(np.diff(uv[:, 1:-1], axis=0) + np.diff(vc**2, axis=1)) / h + nu * lap_v
    return du, dv


def divergence(u, v, h):
    return (np.diff(u[:, 1:-1], axis=0) + np.diff(v[1:-1, :], axis=1)) / h


def project(u, v, h, dt, lam):
    """Remove the divergence of (u, v) in place; return the pressure."""
    p = solve_poisson(divergence(u, v, h) / dt, lam)
    u[1:-1, 1:-1] -= dt * np.diff(p, axis=0) / h
    v[1:-1, 1:-1] -= dt * np.diff(p, axis=1) / h
    return p


def stable_dt(h, nu, speed=1.0, safety=0.8):
    """Smallest of the diffusion, CFL and Euler+central limits, with a margin."""
    return safety * min(0.25 * h**2 / nu, h / (2 * speed), 2 * nu / (2 * speed**2))


def solve_cavity(n, re, tol=1e-7, max_time=400.0, dt=None, verbose=False):
    """March to steady state. Returns u, v, p, h, steps."""
    h, nu = 1.0 / n, 1.0 / re
    dt = dt or stable_dt(h, nu)
    u = np.zeros((n + 1, n + 2))
    v = np.zeros((n + 2, n + 1))
    lam = poisson_eigenvalues(n, n, h)
    apply_walls(u, v)
    for step in range(1, int(max_time / dt) + 1):
        du, dv = momentum_rhs(u, v, h, nu)
        u[1:-1, 1:-1] += dt * du
        v[1:-1, 1:-1] += dt * dv
        p = project(u, v, h, dt, lam)
        apply_walls(u, v)
        if step % 200 == 0:
            if not np.isfinite(u).all():
                raise FloatingPointError(f"blew up at step {step}, t={step*dt:.3f}")
            if step > 200:
                change = np.abs(u - u_prev).max() / (200 * dt)
                if verbose:
                    print(f"  step {step:6d}  t={step*dt:7.2f}  du/dt={change:.2e}")
                if change < tol:
                    break
            u_prev = u.copy()
    return u, v, p, h, step


def centerlines(u, v):
    """u(y) at x=0.5 and v(x) at y=0.5, wall values included (n must be even)."""
    n = v.shape[1] - 1
    s = np.concatenate(([0.0], (np.arange(n) + 0.5) / n, [1.0]))
    uline = np.concatenate(([0.0], u[n // 2, 1:-1], [1.0]))
    vline = np.concatenate(([0.0], v[1:-1, n // 2], [0.0]))
    return s, uline, vline


def streamfunction(u, h):
    """psi at cell corners, integrated up from the bottom wall (u = dpsi/dy)."""
    psi = np.zeros((u.shape[0], u.shape[1] - 1))
    psi[:, 1:] = np.cumsum(u[:, 1:-1], axis=1) * h
    return psi


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    re = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
    t0 = time.perf_counter()
    u, v, p, h, steps = solve_cavity(n, re)
    psi = streamfunction(u, h)
    i, j = np.unravel_index(psi.argmin(), psi.shape)
    print(f"Re={re:g}  grid={n}x{n}  steps={steps}  dt={stable_dt(h, 1/re):.2e}")
    print(f"max |div u|      = {np.abs(divergence(u, v, h)).max():.1e}")
    print(f"psi min          = {psi.min():.6f} at x={i*h:.4f}, y={j*h:.4f}")
    print(f"min u, centerline= {u[n//2, 1:-1].min():.5f}")
    print(f"wall-clock       = {time.perf_counter()-t0:.1f} s")
