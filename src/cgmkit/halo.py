"""Hot halo gas in hydrostatic equilibrium in an NFW potential (cgs units throughout)."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

G = 6.6743e-8
KB = 1.380649e-16
MP = 1.67262e-24
KEV = 1.602177e-9
MSUN = 1.98841e33
KPC = 3.085678e21
GYR = 3.15576e16
MU, MU_E, MU_I = 0.6, 1.17, 1.23  # fully ionised gas: per particle, electron and ion


def rho_crit(z: float, h: float = 0.7, om: float = 0.3) -> float:
    H = h * 3.2408e-18 * np.sqrt(om * (1 + z) ** 3 + 1 - om)
    return 3 * H**2 / (8 * np.pi * G)


@dataclass(frozen=True)
class NFW:
    m200: float  # Msun
    c: float = 10.0
    z: float = 0.0

    @property
    def r200(self) -> float:
        return (3 * self.m200 * MSUN / (800 * np.pi * rho_crit(self.z))) ** (1 / 3)

    def mass(self, r):
        def m(x):
            return np.log1p(x) - x / (1 + x)

        return self.m200 * MSUN * m(np.asarray(r) * self.c / self.r200) / m(self.c)

    def g(self, r):
        return G * self.mass(r) / np.asarray(r) ** 2

    @property
    def t_vir(self) -> float:
        return MU * MP * G * self.m200 * MSUN / (2 * KB * self.r200)


def cooling_function(T):
    """Lambda in erg cm^3 / s, normalised to n_e * n_i.

    Bremsstrahlung plus line cooling at 0.3 solar metallicity, from the fit in Tozzi & Norman
    (2001). Intended for T of roughly 1e6 K and above.
    """
    t = KB * np.asarray(T) / KEV
    return 1e-22 * (8.6e-3 * t**-1.7 + 5.8e-2 * t**0.5 + 6.3e-2)


@dataclass(frozen=True)
class HotHalo:
    """Beta-model density holding `f_gas` * M200 of gas inside r200."""

    halo: NFW
    f_gas: float = 0.06
    beta: float = 0.5
    core: float = 0.1  # core radius / r200
    n_grid: int = 2000

    def profile(self) -> dict[str, np.ndarray]:
        r200 = self.halo.r200
        r = np.geomspace(1e-3, 3, self.n_grid) * r200
        shape = (1 + (r / (self.core * r200)) ** 2) ** (-1.5 * self.beta)
        enclosed = cumulative_trapezoid(4 * np.pi * r**2 * shape, r, initial=0)
        rho = shape * self.f_gas * self.halo.m200 * MSUN / np.interp(r200, r, enclosed)

        # dP/dr = -rho g, with T = T_vir at the outer edge.
        weight = rho * self.halo.g(r)
        inner = cumulative_trapezoid(weight, r, initial=0)
        p = rho[-1] * KB * self.halo.t_vir / (MU * MP) + inner[-1] - inner
        T = p * MU * MP / (rho * KB)
        ne, ni = rho / (MU_E * MP), rho / (MU_I * MP)
        t_cool = 1.5 * p / (ne * ni * cooling_function(T))
        t_ff = np.sqrt(2 * r / self.halo.g(r))
        entropy = KB * T / KEV * ne ** (-2 / 3)  # keV cm^2
        return {
            "r": r, "rho": rho, "p": p, "T": T, "ne": ne, "entropy": entropy,
            "t_cool": t_cool, "t_ff": t_ff, "ratio": t_cool / t_ff,
        }


def column_density(r, n, b):
    """Project a spherical density n(r) along the line of sight at impact parameter b."""
    b = np.atleast_1d(b)
    out = np.empty(len(b))
    for i, bi in enumerate(b):
        s = np.linspace(0, np.sqrt(r[-1] ** 2 - bi**2), 4000)
        out[i] = 2 * np.trapezoid(np.interp(np.hypot(s, bi), r, n), s)
    return out
