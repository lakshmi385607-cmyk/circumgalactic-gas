import numpy as np
import pytest

from cgmkit.absorption import (
    covering_fraction,
    equivalent_width,
    fit_radial_profile,
    mgii_spectrum,
    optical_depth,
    stack,
)
from cgmkit.halo import KPC, MSUN, NFW, HotHalo, column_density


def test_nfw_scales():
    halo = NFW(1e12)
    assert halo.r200 / KPC == pytest.approx(206, rel=0.02)  # standard value for h = 0.7
    assert halo.mass(halo.r200) / MSUN == pytest.approx(1e12)
    assert 3e5 < halo.t_vir < 1e6


def test_hydrostatic_equilibrium_and_mass():
    halo = NFW(1e13)
    p = HotHalo(halo).profile()
    residual = np.gradient(p["p"], p["r"]) / (-p["rho"] * halo.g(p["r"]))
    assert np.allclose(residual[5:-5], 1, atol=0.01)
    inside = p["r"] <= halo.r200
    mass = np.trapezoid(4 * np.pi * p["r"][inside] ** 2 * p["rho"][inside], p["r"][inside])
    assert mass / MSUN == pytest.approx(0.06 * 1e13, rel=0.01)


def test_massive_halos_are_hotter():
    small, big = (HotHalo(NFW(m)).profile() for m in (1e13, 1e15))
    assert np.median(big["T"]) > 10 * np.median(small["T"])


def test_column_density_of_uniform_sphere():
    r = np.linspace(1e-3, 1, 500)
    assert column_density(r, np.ones_like(r), 0.6)[0] == pytest.approx(1.6, rel=1e-3)


def test_weak_line_equivalent_width():
    wave = np.arange(2790, 2803, 0.005)
    flux = np.exp(-optical_depth(wave, 2796.354, 0.6155, 11.5, 20))
    linear = 8.85e-21 * 10**11.5 * 0.6155 * 2796.354**2  # W = 8.85e-21 N f lambda^2 (A)
    assert equivalent_width(wave, flux, (2794, 2799)) == pytest.approx(linear, rel=0.03)


def test_doublet_ratio_saturates():
    wave = np.arange(2785, 2815, 0.01)

    def ratio(logN):
        flux = mgii_spectrum(wave, logN)
        return equivalent_width(wave, flux, (2792, 2799.9)) / equivalent_width(
            wave, flux, (2799.9, 2808)
        )

    assert ratio(12) == pytest.approx(2, abs=0.1)
    assert ratio(15) < 1.3


def test_stack_recovers_signal():
    rng = np.random.default_rng(0)
    truth = np.linspace(0.8, 1, 50)
    mean, err = stack(truth + rng.normal(0, 0.1, (400, 50)))
    assert np.abs(mean - truth).max() < 0.025
    assert np.median(err) == pytest.approx(0.1 / 20, rel=0.2)


def test_covering_fraction():
    p, lo, hi = covering_fraction([True] * 3 + [False] * 7)
    assert p == 0.3 and lo < p < hi
    assert covering_fraction([False] * 5)[2] > 0


def test_profile_fit():
    b = np.linspace(20, 200, 30)
    (a, s), _ = fit_radial_profile(b, 10 ** (0.3 - 0.008 * b), np.full(30, 0.01))
    assert (a, s) == (pytest.approx(0.3), pytest.approx(-0.008))
