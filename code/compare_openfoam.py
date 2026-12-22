"""Compare a sampled OpenFOAM centerline with Ghia et al. (1982), Re = 100.

Give it a file with columns y Ux Uy Uz, or a folder to search for the newest one.
"""
import sys
from pathlib import Path

import numpy as np

import ghia

path = Path(sys.argv[1])
if path.is_dir():
    files = [f for f in path.rglob("*") if f.is_file() and "U" in f.name]
    if not files:
        sys.exit(f"no sampled U file under {path}")
    path = max(files, key=lambda f: float(f.parent.name))   # folders are times
data = np.loadtxt(path)
u = np.interp(ghia.Y, data[:, 0], data[:, 1])
print(path)
for y, a, b in zip(ghia.Y, u, ghia.U[100]):
    print(f"{y:.4f} {a:9.5f} {b:9.5f} {a-b:8.4f}")
print(f"max|du| = {np.abs(u - ghia.U[100])[1:-1].max():.4f}")
