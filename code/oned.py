"""1D model problems: advection, diffusion and Burgers, on a periodic domain."""
import numpy as np


def advect(u, c, scheme):
    """One step of u_t + a u_x = 0 at Courant number c (a > 0), periodic."""
    left, right = np.roll(u, 1), np.roll(u, -1)
    if scheme == "ftcs":                     # centered space, forward Euler time
        return u - 0.5 * c * (right - left)
    if scheme == "upwind":
        return u - c * (u - left)
    if scheme == "lax-wendroff":
        return u - 0.5 * c * (right - left) + 0.5 * c**2 * (right - 2 * u + left)
    if scheme == "tvd":                      # Lax-Wendroff with a van Leer limiter
        d = right - u
        r = np.roll(d, 1) / np.where(np.abs(d) < 1e-14, 1e-14, d)
        phi = (r + np.abs(r)) / (1 + np.abs(r))
        flux = u + 0.5 * (1 - c) * phi * d   # flux through each right-hand face
        return u - c * (flux - np.roll(flux, 1))
    raise ValueError(scheme)


def initial(x):
    """A smooth bump and a square block, side by side."""
    bump = np.exp(-((x - 0.25) / 0.05) ** 2)
    block = np.where((x > 0.55) & (x < 0.8), 1.0, 0.0)
    return bump + block


def advect_once_around(n=200, c=0.5, scheme="upwind"):
    x = (np.arange(n) + 0.5) / n
    u = initial(x)
    for _ in range(round(n / c)):            # exactly one trip round the domain
        u = advect(u, c, scheme)
    return x, u


def diffuse(u, d):
    """One explicit step of u_t = nu u_xx, with d = nu dt / dx^2."""
    return u + d * (np.roll(u, -1) - 2 * u + np.roll(u, 1))


def burgers(n=200, t_end=0.5, conservative=True):
    """Inviscid Burgers with first-order upwinding, u >= 0. Step from 1 to 0."""
    x = (np.arange(n) + 0.5) / n
    dx, dt = 1 / n, 0.5 / n
    u = np.where(x < 0.25, 1.0, 0.0)
    for _ in range(round(t_end / dt)):
        left = np.concatenate(([1.0], u[:-1]))
        if conservative:
            u = u - dt / dx * (0.5 * u**2 - 0.5 * left**2)
        else:
            u = u - dt / dx * u * (u - left)
    return x, u


if __name__ == "__main__":
    print("One trip round the domain, n=200, Courant number 0.5")
    x = (np.arange(200) + 0.5) / 200
    for s in ("ftcs", "upwind", "lax-wendroff", "tvd"):
        _, u = advect_once_around(scheme=s)
        bump = u[(x > 0.1) & (x < 0.4)].max()
        print(f"  {s:13s} min={u.min():9.3g}  max={u.max():9.3g}  bump peak={bump:9.3g}")

    print("Observed order on the smooth bump alone (L1 error, c=0.5)")
    for s in ("upwind", "lax-wendroff"):
        errs = []
        for n in (400, 800, 1600):
            xx = (np.arange(n) + 0.5) / n
            u0 = np.exp(-((xx - 0.5) / 0.1) ** 2)
            u = u0.copy()
            for _ in range(2 * n):
                u = advect(u, 0.5, s)
            errs.append(np.abs(u - u0).mean())
        orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
        print(f"  {s:13s} errors={errs[0]:.2e} {errs[1]:.2e} {errs[2]:.2e}"
              f"  orders={orders[0]:.2f} {orders[1]:.2f}")

    print("Explicit diffusion of a spike, 60 steps")
    for d in (0.4, 0.5, 0.6):
        u = np.zeros(51)
        u[25] = 1.0
        for _ in range(60):
            u = diffuse(u, d)
        print(f"  d={d}: min={u.min():.3g} max={u.max():.3g}")

    print("Burgers shock position at t=0.5 (exact: 0.25 + 0.5*0.5 = 0.500)")
    for cons in (True, False):
        x, u = burgers(conservative=cons)
        print(f"  conservative={cons!s:5s} shock at x={x[np.argmax(u < 0.5)]:.3f}")
