"""Cool-gas absorption around galaxies: Mg II equivalent widths, stacking, covering fractions."""

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import wofz

C_KMS = 299792.458
MGII = {2796.354: 0.6155, 2803.531: 0.3058}  # rest wavelength (A): oscillator strength


def optical_depth(wave, wave0, f, logN, b_kms, v_kms=0.0, gamma=2.6e8):
    """Voigt optical depth. `wave` is in Angstrom and b is the Doppler parameter."""
    v = C_KMS * (np.asarray(wave) / wave0 - 1) - v_kms
    b, lam = b_kms * 1e5, wave0 * 1e-8
    a = gamma * lam / (4 * np.pi * b)
    # pi e^2 / (m_e c) = 0.02654 cm^2 / s
    tau0 = 0.02654 * f * 10.0**logN * lam / (np.sqrt(np.pi) * b)
    return tau0 * wofz(v / b_kms + 1j * a).real


def mgii_spectrum(wave, logN, b_kms=30.0, v_kms=0.0, covering=1.0):
    tau = sum(optical_depth(wave, w0, f, logN, b_kms, v_kms) for w0, f in MGII.items())
    return 1 - covering * (1 - np.exp(-tau))


def equivalent_width(wave, flux, window, error=None):
    """Rest-frame equivalent width in Angstrom, and its error if per-pixel errors are given."""
    m = (wave >= window[0]) & (wave <= window[1])
    dw = np.gradient(wave)[m]
    ew = np.sum((1 - flux[m]) * dw)
    return ew if error is None else (ew, np.sqrt(np.sum((error[m] * dw) ** 2)))


def stack(fluxes, errors=None, n_boot=200, seed=0):
    """Inverse-variance weighted mean spectrum with bootstrap errors over sightlines."""
    fluxes = np.asarray(fluxes)
    w = np.ones_like(fluxes) if errors is None else 1 / np.asarray(errors) ** 2
    rng = np.random.default_rng(seed)
    n = len(fluxes)
    boots = [
        np.average(fluxes[i], axis=0, weights=w[i])
        for i in (rng.integers(0, n, n) for _ in range(n_boot))
    ]
    return np.average(fluxes, axis=0, weights=w), np.std(boots, axis=0)


def covering_fraction(detected, z=1.0):
    """Fraction of sightlines with a detection, and its Wilson score interval."""
    d = np.asarray(detected, bool)
    n = len(d)
    if n == 0:
        raise ValueError("no sightlines")
    p = d.mean()
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return p, centre - half, centre + half


def fit_radial_profile(b_kpc, ew, ew_err):
    """Fit log10(EW) = a + s * b. Returns (a, s) and their covariance. Detections only."""
    y, yerr = np.log10(ew), np.asarray(ew_err) / (np.asarray(ew) * np.log(10))
    return curve_fit(lambda x, a, s: a + s * x, b_kpc, y, sigma=yerr, absolute_sigma=True)
