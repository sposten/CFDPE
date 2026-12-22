"""Vortex shedding behind a circular cylinder on a plain Cartesian grid.

Same staggered grid, projection step and Poisson solver as cavity.py, with:
  * inflow on the left, convective outflow on the right, slip walls above/below
  * Adams-Bashforth 2 in time (forward Euler would eat part of the viscosity)
  * the cylinder imposed by direct forcing: velocities in solid cells are set to
    zero every step, blended by how much of each cell is solid

Units: diameter D = 1, inflow speed U = 1, so nu = 1/Re and St = f.
"""
import argparse
import time

import numpy as np

from cavity import divergence, momentum_rhs, poisson_eigenvalues, solve_poisson


def solid_fraction(x, y, xc, yc, h, radius=0.5):
    """0 in fluid, 1 in solid, a linear ramp one cell wide at the surface."""
    r = np.hypot(x[:, None] - xc, y[None, :] - yc)
    return np.clip(0.5 - (r - radius) / h, 0.0, 1.0)


def run(re=100, cells_per_d=20, height=20, length=30, xc=8.0, t_end=200.0,
        cfl=0.4, snapshots=(), verbose=True):
    h, nu = 1.0 / cells_per_d, 1.0 / re
    nx, ny = int(length * cells_per_d), int(height * cells_per_d)
    yc = height / 2
    dt = min(cfl * h / 1.5, 0.2 * h**2 / nu)
    lam = poisson_eigenvalues(nx, ny, h)

    faces_x, faces_y = np.arange(nx + 1) * h, np.arange(ny + 1) * h
    cent_x, cent_y = (np.arange(nx) + 0.5) * h, (np.arange(ny) + 0.5) * h
    chi_u = solid_fraction(faces_x[1:-1], cent_y, xc, yc, h)
    chi_v = solid_fraction(cent_x, faces_y[1:-1], xc, yc, h)

    u = np.ones((nx + 1, ny + 2))
    v = np.zeros((nx + 2, ny + 1))
    # A small one-sided nudge so shedding starts promptly instead of waiting
    # for round-off to break the up-down symmetry.
    X, Y = np.meshgrid(cent_x, faces_y[1:-1], indexing="ij")
    v[1:-1, 1:-1] = 0.2 * np.exp(-((X - xc - 1.5)**2 + (Y - yc)**2))

    def boundaries():
        u[0, :] = 1.0                            # inflow
        v[0, :] = -v[1, :]
        v[:, 0] = v[:, -1] = 0.0                 # slip walls
        u[:, 0], u[:, -1] = u[:, 1], u[:, -2]
        v[-1, :] = v[-2, :]                      # zero gradient at outflow

    boundaries()
    log, frames, old = [], {}, None
    pending = sorted(snapshots)
    t0 = time.perf_counter()
    for step in range(1, int(round(t_end / dt)) + 1):
        du, dv = momentum_rhs(u, v, h, nu)
        if old is None:
            old = du, dv
        out = u[-1, 1:-1] - dt / h * (u[-1, 1:-1] - u[-2, 1:-1])
        u[1:-1, 1:-1] += dt * (1.5 * du - 0.5 * old[0])
        v[1:-1, 1:-1] += dt * (1.5 * dv - 0.5 * old[1])
        old = du, dv

        # Direct forcing. The momentum it removes is the force on the cylinder.
        fx = (chi_u * u[1:-1, 1:-1]).sum() * h**2 / dt
        fy = (chi_v * v[1:-1, 1:-1]).sum() * h**2 / dt
        u[1:-1, 1:-1] *= 1 - chi_u
        v[1:-1, 1:-1] *= 1 - chi_v

        # Outflow: advect out, then rescale so mass in equals mass out.
        u[-1, 1:-1] = out * (ny / out.sum())
        p = solve_poisson(divergence(u, v, h) / dt, lam)
        u[1:-1, 1:-1] -= dt * np.diff(p, axis=0) / h
        v[1:-1, 1:-1] -= dt * np.diff(p, axis=1) / h
        boundaries()

        t = step * dt
        log.append((t, 2 * fx, 2 * fy))          # Cd, Cl with rho = U = D = 1
        if pending and t >= pending[0]:
            frames[pending.pop(0)] = (u.copy(), v.copy())
        if verbose and step % 2000 == 0:
            if not np.isfinite(u).all():
                raise FloatingPointError(f"blew up at t={t:.2f}")
            print(f"  t={t:6.1f}  Cd={2*fx:.3f}  Cl={2*fy:+.3f}"
                  f"  max div={np.abs(divergence(u, v, h)).max():.1e}", flush=True)
    if verbose:
        print(f"  {nx}x{ny} cells, {step} steps, dt={dt:.4f}, "
              f"{time.perf_counter()-t0:.0f} s")
    return np.array(log), frames, h


def analyze(log, t_start):
    """Strouhal number from upward zero crossings of lift, plus force stats."""
    t, cd, cl = log[log[:, 0] >= t_start].T
    cl = cl - cl.mean()
    k = np.where((cl[:-1] < 0) & (cl[1:] >= 0))[0]
    cross = t[k] - cl[k] * (t[k + 1] - t[k]) / (cl[k + 1] - cl[k])
    periods = np.diff(cross)
    whole = (t >= cross[0]) & (t < cross[-1])
    return {"St": 1 / periods.mean(), "cycles": len(periods),
            "period_scatter": periods.std() / periods.mean(),
            "Cd": cd[whole].mean(), "Cl_amp": 0.5 * np.ptp(cl[whole])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=100)
    ap.add_argument("--cells", type=int, default=20, help="cells per diameter")
    ap.add_argument("--height", type=int, default=20)
    ap.add_argument("--length", type=int, default=30)
    ap.add_argument("--xc", type=float, default=8, help="distance from inflow")
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--t-end", type=float, default=200)
    ap.add_argument("--save", help="save the force log to this .npy file")
    a = ap.parse_args()
    log, _, _ = run(a.re, a.cells, a.height, a.length, a.xc, a.t_end, a.cfl)
    if a.save:
        np.save(a.save, log)
    r = analyze(log, 0.6 * a.t_end)
    print(f"Re={a.re:g} cells/D={a.cells} H={a.height}D xc={a.xc:g}D cfl={a.cfl:g}: St={r['St']:.4f} "
          f"({r['cycles']} cycles, scatter {100*r['period_scatter']:.2f}%)  "
          f"Cd={r['Cd']:.3f}  Cl amplitude={r['Cl_amp']:.3f}")
