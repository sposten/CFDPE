"""Grid-convergence study of the lid-driven cavity, with GCI."""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

from cavity import centerlines, solve_cavity, streamfunction
from gci import gci


def quantities(n, re):
    u, v, p, h, steps = solve_cavity(n, re, tol=1e-8)
    s, uline, vline = centerlines(u, v)
    fine = np.linspace(0, 1, 20001)
    cu, cv = CubicSpline(s, uline), CubicSpline(s, vline)
    psi = streamfunction(u, h)
    return {
        "u at center": float(cu(0.5)),
        "v at center": float(cv(0.5)),
        "min u on x=0.5": float(cu(fine).min()),
        "min v on y=0.5": float(cv(fine).min()),
        "psi at center": float(psi[n // 2, n // 2]),
    }, steps


if __name__ == "__main__":
    re = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
    grids = list(map(int, sys.argv[2:])) or [32, 64, 128]
    results = []
    for n in grids:
        q, steps = quantities(n, re)
        results.append(q)
        print(f"n={n:4d} steps={steps:7d} " +
              "  ".join(f"{k}={x:.6f}" for k, x in q.items()), flush=True)
    print(f"\nRe={re:g}, GCI from the finest three grids")
    print(f"{'quantity':16s} {'fine':>10s} {'order p':>8s} {'extrap.':>10s} {'GCI fine':>9s} {'asympt.':>8s}")
    for k in results[0]:
        c, m, f = (r[k] for r in results[-3:])
        try:
            g = gci(f, m, c)
            print(f"{k:16s} {f:10.6f} {g['p']:8.2f} {g['extrapolated']:10.6f} "
                  f"{100*g['gci_fine']:8.3f}% {g['asymptotic']:8.3f}")
        except ValueError as err:
            print(f"{k:16s} {f:10.6f}  {err}")
