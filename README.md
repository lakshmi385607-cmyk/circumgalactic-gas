# Circumgalactic Gas in Galaxies and Clusters

Tools for studying the multiphase circumgalactic medium (CGM): hot gas in hydrostatic halos, and
cool gas traced by Mg II absorption. This is the topic of my doctoral research at LMU Munich and
the Max Planck Institute for Astrophysics.

> Re-implementation. My original research files were lost in a drive failure. This code was written
> afresh and uses **model and mock data only**. It contains no survey data, thesis measurements or
> published results.

## Contents

| Module | What it covers |
|---|---|
| `cgmkit.halo` | NFW potential, beta-model gas in hydrostatic equilibrium, entropy, cooling and free-fall times, projected column density |
| `cgmkit.absorption` | Mg II doublet Voigt profiles, equivalent widths, spectral stacking with bootstrap errors, covering fractions, radial profile fits |

```bash
pip install -e ".[dev]"
python -m cgmkit     # writes the figures below
pytest
```

## Hot halos

Pressure follows from dP/dr = -rho g. The ratio t_cool/t_ff indicates where hot gas may condense;
the dotted line marks the commonly quoted value of 10.

![Temperature, density and cooling ratio against radius](figures/hot_halo_profiles.png)

The density curves coincide because every halo is given the same gas fraction and profile shape.

## Cool gas

A mock survey in which half of the sightlines have an absorber. The doublet is hard to see in one
noisy spectrum and clear in the stack.

![Mock Mg II stack](figures/mgii_mock_stack.png)

## Limitations

- Halos are spherical and static, with no feedback, rotation or non-thermal pressure.
- The cooling function (Tozzi & Norman 2001) is fixed at 0.3 solar metallicity and becomes
  unreliable below about 1e6 K.
- `fit_radial_profile` uses detections only, so non-detections would bias a real fit.

## References

- Navarro, Frenk & White 1997, ApJ 490, 493
- Tozzi & Norman 2001, ApJ 546, 63
- Tumlinson, Peeples & Werk 2017, ARA&A 55, 389
