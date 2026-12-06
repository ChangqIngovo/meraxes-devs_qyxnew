"""Prompt Pop II CCSN feedback per unit initial stellar mass.

Nomoto, Kobayashi & Tominaga (2013), doi:10.1146/annurev-astro-082812-140956.
The CSV sums the heavy-isotope yields from NuPyCEE's C15_N13_0_0_HNe table
at 13--40 Msun (commit 1ef398beb9a26c1b53459449794ba5bfff65a3c4).
Returned mass is initial minus tabulated remnant mass. Above 40 Msun the
fiducial channel assumes direct collapse. At 8--13 Msun, freeze the endpoint
ejected mass fractions and extrapolate the first lifetime slope in log mass.
Interpolation is linear in mass fractions and log Z, with nearest endpoint
values outside the Z grid. Energy is 1e51 erg per CCSN. The grid describes
prompt CCSN feedback only; it omits AGB, binary interactions and SNe Ia.
"""
from pathlib import Path

import numpy as np


def break_mass(fraction):
    """Invert the Cueto et al. (2024) continuous, mass-normalized broken IMF."""
    if not 0 <= fraction <= 1:
        raise ValueError("f_massive must lie in [0, 1]")
    lo, hi = 0.1, 100.0
    for _ in range(64):
        mc = (lo + hi) / 2
        normal = (0.1**-0.35 - mc**-0.35) / 0.35
        massive = mc**-1.35 * (100.0 - mc)
        if massive / (normal + massive) > fraction:
            lo = mc
        else:
            hi = mc
    return (lo + hi) / 2


def feedback_kernels(f_massive, metallicity, age_myr):
    """Cumulative (f_massive, absolute Z, age/Myr) float64 response arrays."""
    axes = [np.asarray(v, dtype=float) for v in (f_massive, metallicity, age_myr)]
    if any(v.ndim != 1 or v.size == 0 or not np.isfinite(v).all() for v in axes):
        raise ValueError("Expected finite, nonempty, one-dimensional axes")
    f_massive, metallicity, age_myr = axes
    if (metallicity < 0).any() or (age_myr < 0).any():
        raise ValueError("Z and age must be nonnegative")
    raw = np.genfromtxt(Path(__file__).with_name("tables") / "nomoto13_ccsn.csv",
                        delimiter=",", names=True)
    z_table = np.unique(raw["metallicity"])
    edges = np.geomspace(8.0, 40.0, 4097)
    mass = np.sqrt(edges[1:] * edges[:-1])
    number = []
    for f in f_massive:
        mc = break_mass(f)
        norm = (0.1**-0.35 - mc**-0.35) / 0.35 + mc**-1.35 * (100.0 - mc)
        imf = np.where(mass <= mc, mass**-2.35, mc**-1.35 / mass)
        number.append(imf / norm * np.diff(edges))
    number = np.asarray(number)
    tracks = []
    for z in z_table:
        subset = raw[raw["metallicity"] == z]
        m = subset["mass_msun"]
        t = np.log(subset["lifetime_myr"])
        slope = (t[1] - t[0]) / np.log(m[1] / m[0])
        log_time = np.interp(np.log(mass), np.log(m), t) + slope * np.minimum(np.log(mass / m[0]), 0)
        tracks.append([log_time, *(mass * np.interp(mass, m, subset[key] / m)
                                   for key in ("returned_msun", "gross_metals_msun"))])
    tracks = np.asarray(tracks)
    fields = ("sn_energy_erg_per_msun", "returned_mass_fraction", "returned_metal_fraction")
    output = {key: np.empty((len(f_massive), len(metallicity), len(age_myr))) for key in fields}
    for j, z in enumerate(np.clip(metallicity, z_table[0], z_table[-1])):
        hi = np.clip(np.searchsorted(z_table, z), 1, len(z_table)-1)
        lo = hi - 1
        w = np.log(z/z_table[lo]) / np.log(z_table[hi]/z_table[lo])
        log_t, ejecta, metals = tracks[lo] * (1-w) + tracks[hi] * w
        order = np.argsort(log_t)
        count = np.searchsorted(np.exp(log_t[order]), age_myr, side="right")
        for key, weight in zip(fields, [1e51, ejecta, metals]):
            cumulative = np.cumsum((number * weight)[:, order], axis=1)
            cumulative = np.pad(cumulative, ((0, 0), (1, 0)))
            output[key][:, j, :] = cumulative[:, count]
    return output
