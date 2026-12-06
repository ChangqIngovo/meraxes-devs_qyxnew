# Pop II source and feedback responses

Run `bash research/imf_sfe/build_ssp.sh` once to generate the stellar responses from the pinned STScI source archive. Gadi campaign preparation runs this step automatically. The Meraxes runtime reads `data/ssp_fiducial.h5` through `IMFRadiationTable`. It contains responses to one solar mass formed instantaneously. Use the same table and nuisance parameters for both IMF families. The control samples its Salpeter slice at `f_massive=0`. The evolving family samples the IMF corresponding to each cohort’s birth gas metallicity and redshift.

## Stellar light

We computed 55 instantaneous bursts with STScI Starburst99 v7.0.1. Each burst forms one million solar masses between 0.1 and 100 solar masses. The continuous broken IMF has a Salpeter number slope of −2.35 below the transition mass and −1 above. The transition mass is solved for the prescribed fraction of total birth mass in the upper segment. At fractions 0 and 1 the spectrum uses a single power law. Eleven IMF fractions sample the full interval, with smaller steps near the Salpeter limit. [Cueto et al. (2024)](https://arxiv.org/abs/2312.12109)

We selected nonrotating Padova tracks including the AGB, the full isochrone grid and the Lejeune and Hillier stellar atmospheres (IATMOS=4). The five native absolute metallicities are 0.0004, 0.004, 0.008, 0.020 and 0.050. Each birth SSP emits its initial spectrum through 0.1 Myr. The model follows subsequent evolution logarithmically to 2.5 Gyr. The last radiation sample is zero at 2501 Myr. These ages cover the star formation histories of the target redshift interval. The stellar response uses the nearest available track below and above the native metallicity range. A different low-metallicity track or interacting-binary treatment can change the UV and ionizing responses. [Starburst99 source and references](https://massivestars.stsci.edu/starburst99/docs/code.html)

| Dataset | Quantity per solar mass formed |
| --- | --- |
| `Lnu1500` | Intrinsic stellar specific luminosity at 1500 Å in erg s⁻¹ Hz⁻¹, using the stellar continuum column before nebular emission |
| `Qion` | H I ionizing photon rate in s⁻¹ from the native Starburst99 quanta output |
| `Qlyman` | Photon rate in s⁻¹ integrated from 912 to 1216 Å using the stellar spectrum |
| `LX` | Model soft-band luminosity in erg s⁻¹ from young XRBs before the Meraxes host cutoff |
| `returned_mass_fraction` | Cumulative prompt CCSN ejecta mass |
| `returned_metal_fraction` | Cumulative total heavy-element ejecta mass, including both initial and newly synthesized metals |
| `sn_energy_erg_per_msun` | Cumulative prompt CCSN energy in erg |

The stellar spectral output is integrated at native wavelength resolution with interpolated Lyman-band edges. The axes are `(f_massive, metallicity, age_myr)`. Metallicities are absolute mass fractions throughout the runtime. The table has 38 metallicities and 151 ages after adding empirical XRB knots. Stellar rates are interpolated linearly in luminosity against log metallicity when projecting the five track grids onto these knots. Meraxes uses trilinear interpolation on the merged table.

## X-ray calibration

For a population with steady star formation, the integral of its single-burst luminosity over age in years equals its luminosity per unit SFR. We normalize the young XRB response at each metallicity with this relation, using the Table 7 median 0.5–8 keV luminosity per SFR from Lehmer et al. The metallicity knots span 0.02–3 solar, with the authors’ solar mass fraction of 0.02. Outside this interval the normalisation is held at the nearest tabulated endpoint. At the lowest listed metallicity their inferred log luminosity per SFR has a 16–84% interval of −1.71/+1.15 dex around the median. This matters for extrapolation into the Cosmic Dawn. [Lehmer et al. (2024), §2, §6, Table 7](https://arxiv.org/html/2410.19901v1)

The shape in age comes from the same table’s five model curves for luminosity per surviving stellar mass, at 0.05, 0.1, 0.5, 1.0 and 1.5 solar. We use the relative age profiles as a delay model with fixed per-SFR normalization. We interpolate log luminosity in log age and log metallicity. The kernel turns on over 1 Myr from the first tabulated age of 3.02 Myr and tapers to zero over 99–100 Myr. The young population definition follows the paper’s integral to 100 Myr. Individual XRB counts and duty cycles in dwarf galaxies may depart from the mean of this calibration.

The source-band convention assumes unit local-host transmission in the empirical reference band and a power-law photon spectrum proportional to energy to the power −Γ. With Γ=2 the factor from 0.5–8 to 0.2–2 keV is ln(10)/ln(16). Lehmer et al. correct the observed reference band for Milky Way absorption. Its local host absorption and the extrapolation below 0.5 keV are uncertainties in the high-redshift intrinsic normalization. The Salpeter calibration divides the reported Kroupa luminosity per SFR by 1.6, following the IMF conversion used by those authors. Use a common high-redshift XRB efficiency and vary the Meraxes host cutoff in each fit. A different Γ requires recomputing the energy-band conversion with `--photon-index` and matching the energy spectral index Γ−1 in the transfer calculation.

Two assumptions specify the unknown X-ray response to a change in IMF at fixed metallicity and age.

| Option | HMXB luminosity per birth mass |
| --- | --- |
| `progenitors` (supplied) | Scales as the relative number of stars born above 8 solar masses, compared with Salpeter |
| `constant` | Retains the empirically calibrated Salpeter response at each metallicity and age |

These choices test the impact of IMF dependence at fixed metallicity. Neither describes the formation and evolution of individual binaries. Binary fraction, mass pairing, survival and duty cycle can change the IMF dependence of the heating signal. An independently computed binary population grid with the same axes, `LX` units, soft-band attributes and a provenance string `hmxb_model` can replace both options through `--xrb-grid`. [Bray et al. (2025)](https://arxiv.org/abs/2508.18628)

## Chemical feedback

The same IMF weights the 8–40 solar mass core-collapse channel. `feedback.py` integrates nonrotating Nomoto et al. remnant masses, lifetimes and total isotope ejecta, assuming 10⁵¹ erg per event and direct collapse above 40 solar masses. It extends the lowest tabulated ejecta fractions from 13 down to 8 solar masses. The included yields describe prompt CCSN feedback. Enrichment from AGB stars, SNe Ia and interacting binaries would require corresponding delay and yield kernels. [Nomoto, Kobayashi & Tominaga (2013)](https://doi.org/10.1146/annurev-astro-082812-140956)

## Reproduction

Run from the repository root with Python, NumPy and h5py. Use the locally generated table as the stellar grid to change only the HMXB prescription.

```bash
python research/imf_sfe/ssp.py \
  --stellar-grid research/imf_sfe/data/ssp_fiducial.h5 \
  --xrb-response constant --output ssp_constant_xrb.h5
python -m unittest discover -s research/imf_sfe -p test_ssp.py
```

To regenerate the stellar kernels from STScI, use GNU Fortran. The script checks the source archive’s SHA-256 before extracting it, changes the obsolete Fortran OPEN keyword NAME to FILE, and compiles the original synthesis solver. Intermediate spectra and compiled files live in the cache. The archive contains the stellar tracks and atmosphere libraries. The core model description and source references accompany the release. [STScI source download](https://massivestars.stsci.edu/starburst99/docs/code.html)

```bash
python research/imf_sfe/ssp_stars.py --cache /tmp/starburst99 \
  --output stellar_grid.h5 --jobs 2
python research/imf_sfe/ssp.py --stellar-grid stellar_grid.h5 \
  --xrb-response progenitors --output ssp_progenitors.h5
```

At absolute metallicity 0.0004, direct 100 Myr constant-SFR calculations at the ten IMF-bin midpoints gave maximum deviations from the interpolated table of 0.64% in UV, 2.74% in ionizing photons and 0.84% in Lyman-band photons. At fractions 0, 0.5 and 1, doubling the number of evolution steps from 144 to 288 changed all three 100 Myr integrated rates by at most 0.26%. The source rates, band normalization and these interpolation checks precede galaxy formation and IGM evolution.
