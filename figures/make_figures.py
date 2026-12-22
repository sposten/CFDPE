"""Regenerate every figure in the guide from the code in ../code.

uv run --no-project --with numpy --with scipy --with matplotlib python figures/make_figures.py
Add figure names (fig01 fig07 ...) to rebuild only those. Flow fields are cached in
figures/cache/ (not committed); the cylinder run takes a few minutes the first time.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)

BLUE, ORANGE, INK, GRAY = "#2563eb", "#ea580c", "#0f172a", "#64748b"
plt.rcParams.update({
    "svg.fonttype": "none", "font.family": "Helvetica, Arial, sans-serif",
    "font.sans-serif": ["Helvetica", "Arial"], "font.size": 10.5,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 160,
})
plt.rcParams["font.family"] = "sans-serif"


def save(fig, name):
    fig.savefig(HERE / f"{name}.svg", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(name)


def cavity_field(n, re):
    from cavity import solve_cavity
    f = CACHE / f"cavity_{n}_{re}.npz"
    if not f.exists():
        u, v, p, h, _ = solve_cavity(n, re)
        np.savez(f, u=u, v=v, p=p)
    d = np.load(f)
    return d["u"], d["v"], d["p"]


def cylinder_field():
    from cylinder import run
    f = CACHE / "cylinder.npz"
    if not f.exists():
        log, frames, h = run(100, 20, 20, 30, t_end=200, snapshots=(199.0,))
        (u, v), = frames.values()
        np.savez(f, log=log, u=u, v=v)
    d = np.load(f)
    return d["log"], d["u"], d["v"]


def fig01():
    """Law of the wall: sublayer, log law, and Spalding's blended curve."""
    k, B = 0.41, 5.0
    up = np.linspace(0.05, 24, 800)
    e = np.exp(k * up)
    yp = up + np.exp(-k * B) * (e - 1 - k*up - (k*up)**2/2 - (k*up)**3/6)
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.semilogx(yp, up, color=INK, lw=2.4)
    y1, y2 = np.geomspace(0.5, 13, 80), np.geomspace(8, 1500, 80)
    ax.semilogx(y1, y1, color=BLUE, ls="--", lw=1.8)
    ax.semilogx(y2, np.log(y2)/k + B, color=ORANGE, ls="-.", lw=1.8)
    for x in (5, 30):
        ax.axvline(x, color=GRAY, lw=0.8, ls=":")
    ax.text(1.6, 22.5, "viscous sublayer", ha="center", color=GRAY)
    ax.text(12.2, 22.5, "buffer", ha="center", color=GRAY)
    ax.text(190, 22.5, "log layer", ha="center", color=GRAY)
    ax.annotate("$u^+ = y^+$", (3.2, 3.2), (0.75, 7), color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE))
    ax.annotate("$u^+ = \\ln(y^+)/0.41 + 5$", (150, np.log(150)/k + B), (90, 10.5),
                color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE))
    ax.text(38, 7.2, "solid: blended profile (Spalding)", color=INK)
    ax.set(xlim=(0.5, 1500), ylim=(0, 24.5), xlabel="wall distance $y^+$", ylabel="velocity $u^+$")
    save(fig, "fig01_law_of_the_wall")


def fig02():
    from oned import advect_once_around, initial
    x, _ = advect_once_around()
    exact = initial(x)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for ax, s, t in zip(axes, ("upwind", "lax-wendroff", "tvd"),
                        ("First-order upwind:\nsmeared", "Lax-Wendroff:\nwiggles",
                         "Limited (TVD):\nsharp, no wiggles")):
        _, u = advect_once_around(scheme=s)
        ax.plot(x, exact, color=GRAY, lw=1.6, ls="--")
        ax.plot(x, u, color=BLUE, lw=1.8)
        ax.set_title(t, fontsize=10.5)
        ax.set(xlabel="x", ylim=(-0.35, 1.35), xticks=[0, 0.5, 1])
    axes[0].set_ylabel("u after one lap")
    fig.text(0.5, -0.05, "dashed gray: exact answer  ·  solid blue: computed", ha="center")
    fig.tight_layout()
    save(fig, "fig02_advection_schemes")


def fig03():
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    for i in range(4):
        ax.plot([i, i], [0, 2], color=GRAY, lw=1)
    for j in range(3):
        ax.plot([0, 3], [j, j], color=GRAY, lw=1)
    ax.add_patch(Rectangle((1, 0), 1, 1, fill=False, ec=INK, lw=2.4))
    for i in range(3):
        for j in range(2):
            ax.plot(i + .5, j + .5, "o", ms=8, color=INK)
    for i in range(4):
        for j in range(2):
            ax.annotate("", (i + .2, j + .5), (i - .2, j + .5),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
    for i in range(3):
        for j in range(3):
            ax.annotate("", (i + .5, j + .2), (i + .5, j - .2),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2, ls="-"))
    ax.text(3.45, 1.62, "● p at cell centers", color=INK)
    ax.text(3.45, 1.12, "→ u on vertical faces", color=BLUE)
    ax.text(3.45, 0.62, "↑ v on horizontal faces", color=ORANGE)
    ax.text(3.45, 0.12, "thick box: one cell", color=INK)
    ax.set(xlim=(-0.35, 5.6), ylim=(-0.35, 2.35), aspect="equal")
    ax.axis("off")
    save(fig, "fig03_staggered_grid")


def fig04():
    """Schematic energy spectrum with what DNS, LES and RANS resolve."""
    k = np.geomspace(1, 3e4, 400)
    E = k**4 / (1 + (k / 6)**2) ** (17/6) * np.exp(-5.2 * k / 6e3) / 60
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.loglog(k, E, color=INK, lw=2.4)
    ks = np.array([60, 900])
    ax.loglog(ks, 9 * E[np.searchsorted(k, 60)] * (ks / 60) ** (-5/3), color=ORANGE, ls="--", lw=1.8)
    ax.text(260, 3.2 * E[np.searchsorted(k, 60)], "slope −5/3", color=ORANGE)
    top = E.max()
    ax.text(1.3, top * 2.6, "big eddies:\nenergy goes in", va="bottom")
    ax.text(5.5e3, top * 2e-3, "small eddies:\nviscosity turns\nit into heat")
    for y, x0, x1, c, t in ((1e-6, 1, 3e4, BLUE, "DNS computes all of it"),
                            (1e-7, 1, 150, BLUE, "LES computes this part"),):
        ax.plot([x0, x1], [top*y*.3, top*y*.3], color=c, lw=5, solid_capstyle="butt")
        ax.text(1.2, top*y*.3*1.7, t, color=c)
    ax.plot([150, 3e4], [top*3e-8]*2, color=ORANGE, lw=5, ls=(0, (1.2, .6)))
    ax.text(190, top*3e-8*1.7, "...and models this part", color=ORANGE)
    ax.plot([1, 3e4], [top*3e-9]*2, color=ORANGE, lw=5, ls=(0, (1.2, .6)))
    ax.text(1.2, top*3e-9*1.7, "RANS models all of it", color=ORANGE)
    ax.set(xlim=(1, 6e4), ylim=(top*1e-9, top*40), xticks=[], yticks=[],
           xlabel="wavenumber (small eddies to the right)", ylabel="energy")
    ax.minorticks_off()
    save(fig, "fig04_energy_spectrum")


def fig05():
    """Mesh families, and what skewness and aspect ratio look like."""
    from matplotlib.tri import Triangulation
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    ax = axes[0]
    for t in np.linspace(0, 1, 9):
        ax.plot([t, t], [0, 1], color=BLUE, lw=0.9)
        ax.plot([0, 1], [t, t], color=BLUE, lw=0.9)
    ax.set_title("Structured quads", fontsize=10.5)
    rng = np.random.default_rng(3)
    ax = axes[1]
    g = np.linspace(0, 1, 9)
    X, Y = map(np.ravel, np.meshgrid(g, g))
    inner = (X > 0) & (X < 1) & (Y > 0) & (Y < 1)
    X = X + inner * rng.uniform(-.035, .035, X.size)
    Y = Y + inner * rng.uniform(-.035, .035, X.size)
    ax.triplot(Triangulation(X, Y), color=BLUE, lw=0.9)
    ax.set_title("Unstructured triangles", fontsize=10.5)
    ax = axes[2]
    ys = np.concatenate(([0], np.cumsum(0.012 * 1.45 ** np.arange(7))))
    top = ys[-1]
    for y in ys:
        ax.plot([0, 1], [y, y], color=ORANGE, lw=0.9)
    for x in np.linspace(0, 1, 9):
        ax.plot([x, x], [0, top], color=ORANGE, lw=0.9)
    g2 = np.linspace(top, 1, 5)
    X, Y = map(np.ravel, np.meshgrid(g, g2))
    inner = (X > 0) & (X < 1) & (Y > top) & (Y < 1)
    X = X + inner * rng.uniform(-.03, .03, X.size)
    ax.triplot(Triangulation(X, Y), color=BLUE, lw=0.9)
    ax.plot([0, 1], [0, 0], color=INK, lw=3)
    ax.set_title("Inflation layers at a wall", fontsize=10.5)
    ax.text(0.5, -0.1, "wall", ha="center", va="center")
    for ax in axes:
        ax.set(xlim=(-.02, 1.02), ylim=(-.15, 1.02), aspect="equal")
        ax.axis("off")
    fig.tight_layout()
    save(fig, "fig05_mesh_types")


def fig06():
    from cavity import streamfunction
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
    for ax, re in zip(axes, (100, 1000)):
        n = 128
        u, v, p = cavity_field(n, re)
        uc, vc = 0.5*(u[1:, 1:-1] + u[:-1, 1:-1]), 0.5*(v[1:-1, 1:] + v[1:-1, :-1])
        s = (np.arange(n) + .5) / n
        im = ax.pcolormesh(s, s, np.hypot(uc, vc).T, cmap="cividis", vmin=0, vmax=0.8,
                           shading="gouraud", rasterized=True)
        psi = streamfunction(u, 1/n)
        e = np.arange(n + 1) / n
        ax.contour(e, e, psi.T, levels=np.linspace(psi.min()*.97, -0.004, 9),
                   colors="white", linewidths=0.9, linestyles="-")
        ax.contour(e, e, psi.T, levels=[3e-6, 1e-4, 5e-4, 1e-3], colors="white",
                   linewidths=0.9, linestyles="-")
        ax.set(aspect="equal", xlabel="x", title=f"Re = {re}", xticks=[0, .5, 1], yticks=[0, .5, 1])
    axes[0].set_ylabel("y")
    fig.colorbar(im, ax=axes, shrink=0.8, label="speed / lid speed")
    save(fig, "fig06_cavity_flow")


def fig07():
    import ghia
    from cavity import centerlines
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for re, c, ls, m in ((100, BLUE, "-", "o"), (1000, ORANGE, "--", "s")):
        u, v, _ = cavity_field(128, re)
        s, ul, vl = centerlines(u, v)
        axes[0].plot(ul, s, color=c, ls=ls, lw=1.8)
        axes[0].plot(ghia.U[re], ghia.Y, m, mfc="white", mec=c, ms=5.5, mew=1.4)
        axes[1].plot(s, vl, color=c, ls=ls, lw=1.8, label=f"ours, Re={re}")
        axes[1].plot(ghia.X, ghia.V[re], m, mfc="white", mec=c, ms=5.5, mew=1.4, label=f"Ghia, Re={re}")
    axes[0].set(xlabel="u on x = 0.5", ylabel="y")
    axes[1].set(xlabel="x", ylabel="v on y = 0.5")
    axes[1].legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    save(fig, "fig07_ghia_comparison")


def fig08():
    """Error in the centre velocity against cell size, with the extrapolated value."""
    from gci import gci
    ns, vals = [16, 32, 64, 128], []
    for n in ns:
        u, _, _ = cavity_field(n, 100)
        from cavity import centerlines
        from scipy.interpolate import CubicSpline
        s, ul, vl = centerlines(*cavity_field(n, 100)[:2])
        vals.append(float(CubicSpline(s, ul)(0.5)))
    g = gci(vals[-1], vals[-2], vals[-3])
    h = 1 / np.array(ns)
    err = np.abs(np.array(vals) - g["extrapolated"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    axes[0].plot(h, vals, "o-", color=BLUE, lw=1.8)
    axes[0].plot(0, g["extrapolated"], "*", ms=13, color=ORANGE)
    axes[0].annotate("Richardson\nextrapolation", (0, g["extrapolated"]), (0.012, -0.2005),
                     color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE))
    axes[0].set(xlabel="cell size h", ylabel="u at the cavity center", xlim=(-.003, .066))
    axes[1].loglog(h, err, "o-", color=BLUE, lw=1.8)
    axes[1].loglog(h, err[1] * 0.35 * (h / h[1])**2, "--", color=GRAY)
    axes[1].text(0.021, err[1]*0.35*(0.021/h[1])**2*0.42, "slope 2", color=GRAY)
    axes[1].set(xlabel="cell size h", ylabel="|error estimate|")
    axes[1].set_xticks(h, [f"1/{n}" for n in ns])
    axes[1].minorticks_off()
    fig.tight_layout()
    save(fig, "fig08_grid_convergence")


def fig09():
    """The same flow on two grids, drawn with the same smooth shading."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5))
    for ax, n in zip(axes, (16, 128)):
        u, v, p = cavity_field(n, 1000)
        uc, vc = 0.5*(u[1:, 1:-1] + u[:-1, 1:-1]), 0.5*(v[1:-1, 1:] + v[1:-1, :-1])
        s = (np.arange(n) + .5) / n
        im = ax.pcolormesh(s, s, np.hypot(uc, vc).T, cmap="cividis", vmin=0, vmax=0.8,
                           shading="gouraud", rasterized=True)
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1],
               title=f"{n} × {n} cells", xlabel=f"min u on centerline: {u[n//2, 1:-1].min():.3f}")
    fig.colorbar(im, ax=axes, shrink=0.8, label="speed / lid speed")
    save(fig, "fig09_pretty_picture")


def fig10():
    log, u, v = cylinder_field()
    h = 1 / 20
    w = np.diff(v[1:-1, 1:-1], axis=0) / h - np.diff(u[1:-1, 1:-1], axis=1) / h
    x, y = np.arange(1, w.shape[0] + 1) * h - 8, np.arange(1, w.shape[1] + 1) * h - 10
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.9), height_ratios=[1.25, 1])
    ax = axes[0]
    im = ax.pcolormesh(x, y, w.T, cmap="PuOr", vmin=-2, vmax=2, shading="gouraud", rasterized=True)
    ax.contour(x, y, w.T, levels=[0.4, 1.0], colors=INK, linewidths=0.7, linestyles="-")
    ax.contour(x, y, w.T, levels=[-1.0, -0.4], colors=INK, linewidths=0.7, linestyles="--")
    ax.add_patch(Circle((0, 0), 0.5, fc="white", ec=INK, lw=1.4, zorder=5))
    ax.set(aspect="equal", xlim=(-2, 20), ylim=(-3.5, 3.5), ylabel="y / D", xlabel="x / D")
    fig.colorbar(im, ax=ax, label="vorticity", shrink=0.8, pad=0.02)
    ax = axes[1]
    t, cd, cl = log.T
    ax.plot(t, cd, color=ORANGE, lw=1.6, ls="--")
    ax.plot(t, cl, color=BLUE, lw=1.4)
    ax.text(152, 1.62, "drag coefficient (dashed)", color=ORANGE)
    ax.text(152, 0.52, "lift coefficient (solid)", color=BLUE)
    ax.set(xlim=(0, 200), ylim=(-0.6, 2.0), xlabel="time (diameters travelled by the inflow)")
    fig.tight_layout()
    save(fig, "fig10_vortex_street")


def fig11():
    from sod import exact, solve
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    xx = np.linspace(0, 1, 4000)
    ax.plot(xx, exact(xx)[0], color=INK, lw=1.6)
    for n, c, ls in ((100, ORANGE, ":"), (400, BLUE, "--")):
        x, (rho, _, _) = solve(n)
        ax.plot(x, rho, color=c, ls=ls, lw=2, label=f"{n} cells")
    ax.lines[0].set_label("exact")
    ax.annotate("rarefaction", (0.4, 0.66), (0.44, 0.88), arrowprops=dict(arrowstyle="->", color=GRAY))
    ax.annotate("contact", (0.685, 0.36), (0.7, 0.56), arrowprops=dict(arrowstyle="->", color=GRAY))
    ax.annotate("shock", (0.85, 0.2), (0.88, 0.38), arrowprops=dict(arrowstyle="->", color=GRAY))
    ax.set(xlabel="x", ylabel="density", xlim=(0, 1), ylim=(0, 1.05))
    ax.legend(loc="lower left")
    save(fig, "fig11_sod")


if __name__ == "__main__":
    figs = [k for k in sorted(globals()) if k.startswith("fig") and k[3:].isdigit()]
    for name in sys.argv[1:] or figs:
        globals()[name]()
