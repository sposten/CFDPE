"""The same cavity by lattice Boltzmann (D2Q9, BGK collision, bounce-back walls)."""
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline

import ghia

C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
W = np.array([4/9] + [1/9] * 4 + [1/36] * 4)
OPPOSITE = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])


def equilibrium(rho, ux, uy):
    cu = 3 * (C[:, 0, None, None] * ux + C[:, 1, None, None] * uy)
    return W[:, None, None] * rho * (1 + cu + 0.5 * cu**2 - 1.5 * (ux**2 + uy**2))


def run(n=128, re=100, lid=0.1, tol=1e-7):
    nu = lid * n / re                            # lattice units: dx = dt = 1
    tau = 3 * nu + 0.5
    f = equilibrium(np.ones((n, n)), np.zeros((n, n)), np.zeros((n, n)))
    old = np.zeros((n, n))
    for step in range(1, 400_001):
        rho = f.sum(axis=0)
        ux = np.tensordot(C[:, 0], f, 1) / rho
        uy = np.tensordot(C[:, 1], f, 1) / rho
        post = f - (f - equilibrium(rho, ux, uy)) / tau           # collide
        for q in range(9):                                        # stream
            f[q] = np.roll(post[q], C[q], axis=(0, 1))
        for q in range(1, 9):                                     # bounce back
            o, (cx, cy) = OPPOSITE[q], C[q]
            if cx == 1:  f[q][0, :] = post[o][0, :]
            if cx == -1: f[q][-1, :] = post[o][-1, :]
        for q in range(1, 9):
            o, (cx, cy) = OPPOSITE[q], C[q]
            if cy == 1:  f[q][:, 0] = post[o][:, 0]
            if cy == -1: f[q][:, -1] = post[o][:, -1] + 6 * W[q] * lid * cx
        if step % 1000 == 0:
            if np.abs(ux - old).max() < tol * lid * 1000:
                break
            old = ux.copy()
    return ux / lid, uy / lid, tau, step


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    t0 = time.perf_counter()
    ux, uy, tau, step = run(n)
    s = np.concatenate(([0], (np.arange(n) + 0.5) / n, [1]))
    mid = 0.5 * (ux[n // 2 - 1] + ux[n // 2])    # x = 0.5 lies between two nodes
    line = CubicSpline(s, np.concatenate(([0], mid, [1])))(ghia.Y)
    err = line - ghia.U[100]
    print(f"LBM {n}x{n}: tau={tau:.3f} steps={step} {time.perf_counter()-t0:.1f} s")
    print(f"max|du| vs Ghia = {np.abs(err).max():.4f}  rms = {np.sqrt((err**2).mean()):.4f}")
    print(f"min u = {mid.min():.5f}   Mach number of the lid = {0.1 * 3**0.5:.3f}")
