"""Checks for the guide's solvers. Run: python -m pytest -q  (about half a minute)"""
import numpy as np
import pytest

import ghia
from cavity import (centerlines, divergence, poisson_eigenvalues, solve_cavity,
                    solve_poisson, streamfunction)
from gci import gci
from oned import advect, advect_once_around, diffuse
from poisson import conjugate_gradient, multigrid
from sod import exact, solve
from taylor_green import error


@pytest.fixture(scope="module")
def cavity():
    return solve_cavity(64, 100)


def test_poisson_solver_inverts_the_discrete_laplacian():
    n, h = 24, 1 / 24
    f = np.random.default_rng(1).standard_normal((n, n))
    f -= f.mean()
    p = np.pad(solve_poisson(f, poisson_eigenvalues(n, n, h)), 1, mode="edge")
    lap = (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4 * p[1:-1, 1:-1]) / h**2
    assert np.allclose(lap, f, atol=1e-9)


def test_velocity_is_divergence_free(cavity):
    u, v, _, h, _ = cavity
    assert np.abs(divergence(u, v, h)).max() < 1e-10


def test_streamfunction_closes_on_the_lid(cavity):
    u, _, _, h, _ = cavity
    psi = streamfunction(u, h)
    assert np.abs(psi[:, -1]).max() < 1e-10          # no flow through any vertical line
    assert psi.min() == pytest.approx(-0.1034, abs=0.0005)


def test_matches_ghia_re100(cavity):
    u, v, *_ = cavity
    s, uline, vline = centerlines(u, v)
    assert np.abs(np.interp(ghia.Y, s, uline) - ghia.U[100]).max() < 0.01
    assert np.abs(np.interp(ghia.X, s, vline) - ghia.V[100]).max() < 0.01


def test_second_order_on_exact_solution():
    assert np.log2(error(16) / error(32)) == pytest.approx(2.0, abs=0.1)


def test_gci_reproduces_nasa_example():
    g = gci(0.97050, 0.96854, 0.96178)
    assert g["p"] == pytest.approx(1.786170, abs=1e-5)
    assert g["extrapolated"] == pytest.approx(0.97130, abs=1e-5)
    assert 100 * g["gci_fine"] == pytest.approx(0.103083, abs=1e-4)


def test_advection_conserves_mass_and_upwind_stays_bounded():
    for scheme in ("upwind", "lax-wendroff", "tvd"):
        x, u = advect_once_around(scheme=scheme)
        _, u0 = advect_once_around(c=1.0, scheme="upwind")   # c=1 is exact
        assert u.sum() == pytest.approx(u0.sum())
    _, u = advect_once_around(scheme="upwind")
    assert 0 <= u.min() and u.max() <= 1


def test_diffusion_limit():
    spike = np.zeros(51)
    spike[25] = 1
    ok, bad = spike.copy(), spike.copy()
    for _ in range(100):
        ok, bad = diffuse(ok, 0.5), diffuse(bad, 0.55)
    assert ok.max() <= 1 and np.abs(bad).max() > 10


def test_linear_solvers_agree():
    n, h = 31, 1 / 32
    f = np.random.default_rng(2).standard_normal((n, n))
    a, b = conjugate_gradient(f, h, 1e-10)[0], multigrid(f, h, 1e-10)[0]
    assert np.allclose(a, b, atol=1e-8)


def test_sod_converges():
    errs = []
    for n in (100, 400):
        x, (rho, _, _) = solve(n)
        errs.append(np.abs(rho - exact(x)[0]).mean())
    assert errs[1] < 0.6 * errs[0]
