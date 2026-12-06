# Pop II radiation and feedback in Meraxes

Modes 1 (evolving) and 2 (fixed Salpeter) use the same cohort integrator. Each Pop II formation event records its initial stellar mass, birth snapshot, absolute gas metallicity, massive-star mass fraction and escape fraction. The latter is evaluated by the native escape-fraction model when the burst forms, including CGM suppression when enabled. Reidentified galaxies use the native backfilled birth snapshot. A merger transfers its progenitor cohorts before subsequent feedback and radiation calculations. Pop III uses the native model.

## Stellar populations

Set `IMFRadiationTable` to the input HDF5 file. Each response has axis order `[f_massive, metallicity, age_myr]`. The code interpolates linearly in each variable, clamps birth abundances to the tabulated limits and sets luminosities to zero beyond the final age. Integrated feedback and ionizing photon counts saturate there. Short-lived populations form uniformly across their birth snapshot interval. Meraxes analytically integrates the piecewise-linear age kernels over that interval. The first snapshot, which has no preceding interval, uses a single birth time.

| Dataset | Response per initial solar mass |
|---|---|
| `Lnu1500` | Intrinsic rest-frame stellar continuum at 1500 Å in erg s⁻¹ Hz⁻¹ |
| `Qion` | H-ionizing photons s⁻¹ |
| `Qlyman` | Photons s⁻¹ between Lyα and the Lyman limit |
| `LX` | Intrinsic HMXB erg s⁻¹ in the band given by file attributes `xray_min_ev` and `xray_max_ev` |
| `returned_mass_fraction`, `returned_metal_fraction` | Cumulative ejected mass and gross metal mass fractions |
| `sn_energy_erg_per_msun` | Cumulative SN energy in erg |

The return, metal and energy curves drive prompt and delayed feedback on the same stellar cohorts. The fixed and evolving cases share the reference energy used in the feedback calibration. For the monochromatic dusty UVLF, stars younger than `BirthCloudLifetime` see birth-cloud and diffuse attenuation, while older stars see diffuse attenuation. The optical depths use the Qiu et al. dust-to-gas model with the native gas abundance, gas mass, disk radius and redshift, evaluated at 1500 Å. [Qiu et al. 2019, equations 14 and 18–20](https://doi.org/10.1093/mnras/stz2233)

## Radiation transport and output

Ionization fronts use the cumulative number of escaped photons. The local ionization rate and the Pop II UV background for feedback use the instantaneous escaped photon rate. Setting the ionizing escape fraction to zero still permits non-ionizing Lyman photons and HMXBs to heat and couple the IGM. In both cohort modes spin-temperature transport runs at every timestep even with galaxy UVB feedback disabled. The radiation transport internally represents these quantities as equivalent stellar mass and SFR using `ReionNionPhotPerBary`; the transport normalization cancels this conversion. The Ly-series solver retains the native spectral shape, normalized by the tabulated non-ionizing Lyman photon rate. An age- or IMF-dependent redistribution between individual Ly-series intervals would require spectra in additional bands.

For $L_E\propto E^{-\alpha}$, the emitted soft luminosity in the heating grid is

$$L_{X,\mathrm{esc}}=\mathrm{IMFXrayEfficiency}\, L_{X,\mathrm{SSP}}
\frac{\int_{E_{\mathrm{cut}}}^{E_{\max}}E^{-\alpha}\,dE}{\int_{E_{\min}}^{E_{\max}}E^{-\alpha}\,dE}.$$

Here $\alpha$ is `SpecIndexXrayGal`, $E_{\mathrm{cut}}$ is `NuXrayThreshold`, and $E_{\max}$ must equal `NuXraySoftCut`. The fiducial table spans 200–2000 eV. The inherited transport extrapolates the normalized power law for harder photons up to `NuXrayMax`. The cutoff is also shared with the native AGN and Pop III sources if enabled. Set `IMFXrayEfficiency=0` for a Pop II HMXB-free control. Legacy source-remapping options `Flag_UseXrayMetallicity`, `XrayScatterDex`, `EscapeFracScatterDex`, and `Flag_RemoveSFRScatter` must be zero in the cohort modes; the galaxy formation histories, birth metallicities and delay kernels supply intrinsic variation. The binary population response to the IMF is a model input.

| Output | Quantity |
|---|---|
| Galaxy `IMFUV1500`, `IMFUV1500Dust` | Intrinsic and attenuated Pop II $L_\nu$ in physical erg s⁻¹ Hz⁻¹ |
| Galaxy `IMFXray` | Escaping Pop II HMXB luminosity in physical erg s⁻¹, including contributions from past star formation |
| Grid `IMFXray` | Same escaping luminosity summed per cell in $10^{40}$ erg s⁻¹ |
| Grids `stars`, `weighted_sfr`, `sfr` | Equivalent mass from cumulative escaped ionizing photons, equivalent SFR from current escaped ionizing photons, and equivalent SFR from emitted non-ionizing Lyman photons |

The native UVLF and DustyLF use these 1500 Å scalar fields in modes 1 and 2 at each requested output snapshot, independently of `CALC_MAGS`. The optional legacy multiband `Mags` and `DustyMags` arrays still describe their photometric template. Use the cohort scalars for IMF inference. At late times, evaluate the age cutoff of the stellar synthesis table before interpreting low-SFR passive galaxies.

On a 64-bit CPU each recorded burst uses 40 bytes of state plus allocation headroom. A live history adds a 72-byte header. The default table uses about 6.3 MiB per MPI rank for its seven response arrays and their integral caches. Histories scale with the number of star-forming events and follow the forest decomposition. The L210 memory requirement can be measured from one representative realization using the existing Meraxes memory logs.

## Numerical checks

The standalone native test `test_imf_radiation` uses analytic kernels to check photon counts, rates, birth-cloud attenuation, stellar mass return, enrichment, passive HMXBs, interpolation and merger conservation. Numerical integration of the normalized native Lyman spectrum reproduces the input photon yield to $10^{-5}$. On the 37-step synthetic integration fixture, both active IMF hypotheses conserved escaping HMXB luminosity between galaxies and grid cells to a relative tolerance of $2\times10^{-8}$ across ten output snapshots. Fixed-IMF HMXB grids, brightness-temperature grids and power spectra were identical with one and two MPI ranks. The fixture tests the solvers using a constructed halo population.
