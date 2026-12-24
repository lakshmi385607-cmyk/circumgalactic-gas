"""Make the example figures: hot-halo profiles by mass, and a mock Mg II stack."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .absorption import mgii_spectrum, stack
from .halo import NFW, HotHalo

out = Path("figures")
out.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
for logm, c in ((12.5, 9), (13.5, 7), (14.5, 5)):
    halo = NFW(10**logm, c)
    p = HotHalo(halo).profile()
    x = p["r"] / halo.r200
    m = (x > 0.01) & (x < 1)
    for ax, key in zip(axes, ("T", "ne", "ratio"), strict=True):
        ax.loglog(x[m], p[key][m], label=f"$10^{{{logm}}}\\,M_\\odot$")
for ax, label in zip(axes, ("T [K]", r"$n_e$ [cm$^{-3}$]", r"$t_{cool}/t_{ff}$"), strict=True):
    ax.set(xlabel=r"$r/r_{200}$", ylabel=label)
axes[2].axhline(10, color="grey", ls=":")
axes[0].legend(frameon=False)
fig.savefig(out / "hot_halo_profiles.png", dpi=140)

rng = np.random.default_rng(1)
wave = np.arange(2780, 2820, 0.4)
noise = 0.15
specs = [
    mgii_spectrum(wave, rng.normal(13.3, 0.3), 40, rng.normal(0, 80), rng.random() < 0.5)
    + rng.normal(0, noise, wave.size)
    for _ in range(300)
]
mean, err = stack(specs)
fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
ax.step(wave, specs[0], where="mid", color="lightgrey", label="one mock sightline")
ax.step(wave, mean, where="mid", color="C0", label="stack of 300")
ax.fill_between(wave, mean - err, mean + err, step="mid", alpha=0.3)
ax.set(xlabel=r"Rest wavelength [$\AA$]", ylabel="Normalised flux", ylim=(0.5, 1.4))
ax.legend(frameon=False)
fig.savefig(out / "mgii_mock_stack.png", dpi=140)
print("wrote", *sorted(str(p) for p in out.glob("*.png")))
