"""Run the cavity and print our centerline values next to Ghia et al. (1982)."""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

import ghia
from cavity import centerlines, solve_cavity


def compare(n, re, table=True):
    u, v, *_ = solve_cavity(n, re)
    s, uline, vline = centerlines(u, v)
    ours_u = CubicSpline(s, uline)(ghia.Y)
    ours_v = CubicSpline(s, vline)(ghia.X)
    if table:
        print("     y    u ours    u Ghia    diff  |     x    v ours    v Ghia    diff")
        for row in zip(ghia.Y, ours_u, ghia.U[re], ghia.X, ours_v, ghia.V[re]):
            y, a, b, x, c, d = row
            print(f"{y:.4f} {a:9.5f} {b:9.5f} {a-b:7.4f}  | {x:.4f} {c:9.5f} {d:9.5f} {c-d:7.4f}")
    eu, ev = ours_u - ghia.U[re], ours_v - ghia.V[re]
    print(f"Re={re} n={n}: max|du|={np.abs(eu).max():.4f} rms(du)={np.sqrt((eu**2).mean()):.4f}"
          f"  max|dv|={np.abs(ev).max():.4f} rms(dv)={np.sqrt((ev**2).mean()):.4f}")


if __name__ == "__main__":
    re = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    for k, n in enumerate(map(int, sys.argv[2:] or ["128"])):
        compare(n, re, table=len(sys.argv) <= 3)
