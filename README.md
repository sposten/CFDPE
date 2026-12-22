# CFDPE — The "Pro Enough" Guide to Computational Fluid Dynamics

A friendly, hands-on guide to CFD for students, engineers and curious programmers: what the Navier–Stokes equations say, how to write a working solver in Python, how to test it against a published benchmark, and how to tell a trustworthy simulation from a pretty picture.

## Files in This Repository

- **[`pro-enough-cfd-guide.md`](pro-enough-cfd-guide.md)** — Full Markdown source (with Mermaid diagrams, math, tables, and exercises).
- **[`pro-enough-cfd-guide.html`](pro-enough-cfd-guide.html)** — Standalone, offline, print-ready HTML handout.
- **[`pro-enough-cfd-guide.pdf`](pro-enough-cfd-guide.pdf)** — Ready-to-share PDF version.
- **[`code/`](code/)** — Every solver and test in the guide, in plain Python with NumPy and SciPy, plus an OpenFOAM version of the cavity case (not run by the author; see its README).
- **[`figures/`](figures/)** — SVG figures and `make_figures.py`, the script that regenerates them from the solvers.

## What's Inside

1. **Part 1: Fluids and the Equations That Run Them** — What CFD is, setting up, viscosity and boundary layers, dimensionless numbers, conservation, Navier–Stokes term by term, and the ladder of simplifications.
2. **Part 2: Turning Calculus into Arithmetic** — Finite differences, volumes and elements; advection schemes; numerical diffusion; stability; Burgers' equation; time stepping; the pressure problem; linear solvers.
3. **Part 3: Build a Solver, Then Put It on Trial** — A lid-driven cavity solver, the Ghia benchmark, grid convergence and GCI, vortex shedding from a cylinder, and the same cavity in OpenFOAM.
4. **Part 4: Real Flows** — Turbulence, RANS models, y+, boundary conditions, meshing, heat transfer, compressible flow, and lattice Boltzmann.
5. **Part 5: Doing It for Real** — Verification and validation, honest post-processing, the tool landscape, GPUs and machine learning, a professional workflow, and "My simulation blew up (or converged to nonsense)."
6. **Appendix A:** Cheat Sheet.
7. **Appendix B:** A–Z Glossary.
8. **Appendix C:** Where to Learn More.
9. **Appendix D:** Answers to the Try It Yourself problems.

## Try the Code

With [uv](https://docs.astral.sh/uv/) installed:

```bash
cd code
uv run --no-project --with numpy --with scipy python cavity.py 64 100
uv run --no-project --with numpy --with scipy python compare_ghia.py 100 64
uv run --no-project --with numpy --with scipy --with pytest python -m pytest -q
```

## Build

```bash
~/Claude/pe-guides-kit/.venv/bin/python ~/Claude/pe-guides-kit/build_guide.py pro-enough-cfd-guide.md
```

Regenerate the figures with `uv run --no-project --with numpy --with scipy --with matplotlib python figures/make_figures.py`.

## Read It Online

The latest edition of every guide in the series is at **[proenough.com/guides](https://proenough.com/guides/)**.

## Suggest a Change

Corrections and improvements are welcome. [Open an issue](../../issues/new/choose) to flag a mistake, or send a pull request that edits `pro-enough-cfd-guide.md` (the HTML and PDF are rebuilt after merging). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the details.

## License

© 2026 Sam Posten, ProEnough LLC. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see [`LICENSE`](LICENSE)). You're free to read, print, share, and adapt it, including for classes and workshops, as long as you credit "Sam Posten, ProEnough LLC (proenough.com)" and share adapted versions under the same license.
