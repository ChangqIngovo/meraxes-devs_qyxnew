# How much of the high-redshift SFE rise could come from a changing Pop II IMF?

The experiment fits the same JWST UV luminosity functions with two Meraxes populations on identical merger trees. The first forms stars with a Salpeter IMF. In the second the mass fraction in a top-heavy component depends on the metallicity and redshift of each birth event. Both populations can vary their star formation efficiency, its high-redshift slope, burst amplitude, ionizing escape fraction, HMXB normalization and soft X-ray absorption. The calculation follows the resulting feedback, chemical enrichment, dust attenuation, stellar UV light, X-ray heating and neutral hydrogen brightness temperature.

At a physical FOF mass of ten billion solar masses, measure the change in log10 SFE between redshifts 10 and 15. The primary estimator averages surviving Pop II stellar mass divided by halo baryon mass over occupied hosts within ±0.1 dex. Companions in a common group contribute to its stellar mass. Two additional estimators use cumulative formed mass or the current SFR times 0.2 Hubble times. This distinction matters when a change in the IMF changes how much mass a population returns to the gas. Dhandha et al. derived their SFE from a population model and combined UVLF, HERA, SARAS and diffuse-background information. This experiment isolates the information supplied by the UVLF and 21-cm PS. [Dhandha et al.](https://arxiv.org/abs/2503.21687)

The outputs give the posterior probability of a rise, its median and 68% interval in both families, the shift in the median when allowing an evolving IMF, and the change in interval width when adding 21-cm data. Mock observations generated from a held-out evolving-IMF model can quantify the SFE bias incurred by fitting a fixed IMF. The measured HERA fit and a future SKA sensitivity forecast are evaluated independently.

## First results

A direct Starburst99 calculation is available before any halo-level fit. Consider populations forming stars at a constant rate for 100 Myr, with birth abundance held at 0.1 solar. Ratios in the table divide the evolving-IMF value by its Salpeter counterpart at the same epoch and metallicity.

| Redshift | Massive-component mass fraction | Intrinsic UV at fixed SFR | Intrinsic soft X-rays at fixed SFR | X-rays at matched intrinsic UV |
|---|---:|---:|---:|---:|
| 10 | 0.40 | 2.28 | 1.59 | 0.70 |
| 15 | 0.60 | 3.09 | 2.19 | 0.71 |

The X-ray columns assume that the binary luminosity at a given birth abundance scales with the number of progenitors above eight solar masses. Holding the binary response independent of IMF gives 0.44 and 0.32 for the last column. The two redshifts have different UV conversions already. Their ratio corresponds to a **0.133 dex** shift in the star formation rate rise inferred from intrinsic UV alone. Taking 0.1 solar at redshift 10 and 0.03 solar at redshift 15 gives **0.168 dex**. These conditional examples prescribe the abundance and star formation history. The large-volume experiment infers the halo-level SFE and observable heating from simulated galaxy populations. To reproduce, build the response table with `bash research/imf_sfe/build_ssp.sh`, then run `python3 research/imf_sfe/stellar_benchmark.py`.

### A matched cosmological pilot

The public Genesis L10_N512 trees were run at 32³ on two MPI ranks using the same physical parameters, initial density field and final stellar table in both arms. The global absorption minimum among the 62 saved epochs moves from −66.4 mK at redshift 19.50 (fixed) to −112.8 mK at 21.57 (evolving). At redshift 20.07 the volume-averaged Lyman coupling increases from 0.81 to 4.13, while the gas warms from 11.9 to 15.8 K. Stronger coupling pulls the spin temperature closer to the still-cold gas. At redshift 10.02 the neutral fraction is 0.752 versus 0.050, which substantially suppresses the late signal in the evolving arm. The predicted UV luminosity densities differ, and the small volume contains zero hosts in the target mass bin at redshift 14.99. Interpretation of the pilot is limited to the response of these two uncalibrated realizations. [Paired run, numerical outputs and reproduction](L10.md) · [UV-density-matched experiment](UV_MATCH.md) · [Genesis test data](https://zenodo.org/records/23293392)

![Global brightness and three coeval spectra](l10_signal.svg)

## Gadi

In an existing checkout of the fork, use a new worktree if you currently have edits on another branch. The commands below operate from the research branch.

```bash
git fetch origin refs/heads/imf-sfe-cosmic-dawn:refs/remotes/origin/imf-sfe-cosmic-dawn
git switch imf-sfe-cosmic-dawn
git merge --ff-only origin/imf-sfe-cosmic-dawn
bash research/imf_sfe/gadi.sh prepare
bash research/imf_sfe/gadi.sh submit
```

On its first run, `prepare` fetches the official Starburst99 release, verifies its SHA-256, compiles it with GNU Fortran and calculates all 55 stellar models locally. The generated HDF5 is reused on subsequent runs. Set `IMF_SB99_CACHE` to a persistent cache directory, or `IMF_SSP_TABLE` to an existing compatible table.

The default pilot prepares **two** runs with the matched physical settings in `pilot_ranges.json`. Each PBS job uses 32 MPI ranks and requests 320 GB for up to 24 hours. The default master input is `/g/data/qp00/$USER/Results/Genesis_L210_N4320/Fiducial_0.0propscale/meraxes.hdf5`. Set `IMF_BASELINE` to use another master catalogue or a resolved parameter file. Set `IMF_SIMULATION_DIR` if its recorded tree directory has moved. The generator recovers tree format, simulation cosmology and effective model settings from the archived configuration. It activates full spin-temperature evolution, patchy reionization, 21-cm PS and output grids with a default 512³ grid. The galaxy UVB treatment inherits the baseline's `ReionUVBFlag`. The default coeval outputs bracket redshifts 5.9 to 25. The simulation evolves the earlier snapshots before saving this range.

Use a Python environment with the packages in `requirements.txt`. If the module Python lacks dependencies, create a virtual environment on the login node after loading `python3/3.12.1`, install the requirements and set `IMF_PYTHON` to its absolute interpreter. `IMF_STORAGE` can include other Gadi projects required by the tree directory. A run writes `output/meraxes.hdf5`, its linked rank and grid files, its log and `predictions.json` inside the model directory. Persistent full fields can dominate storage. Inspect the pilot's total disk footprint, time and peak memory before choosing the number of concurrent production runs. A 512³ float grid alone uses 512 MiB per saved snapshot.

For an initial quadrature of the common priors, use a separate campaign directory. This example prepares 64 equally weighted scrambled Sobol points, two IMF families and two HMXB responses, giving 256 model rows. The submission limit controls new jobs per invocation. `submit` records PBS identifiers and skips previously submitted or completed models. An interrupted run retains partial output. After checking its log and job status, move any incomplete simulation output aside and remove its `pbs.id` to resubmit. A completed simulation can retry postprocessing from its existing files.

```bash
export IMF_CAMPAIGN=/scratch/qp00/$USER/imf-sfe-grid64
export IMF_DRAWS=64
bash research/imf_sfe/gadi.sh prepare
IMF_LIMIT=4 bash research/imf_sfe/gadi.sh submit
# After all grid rows have predictions
bash research/imf_sfe/gadi.sh fit
```

The number 64 specifies a starting integration grid. Check each family's effective sample size, best fit to the observed UVLF and residuals, occupation in the halo-mass bin, and stability of SFE and PS quantiles under denser and independently scrambled designs. The fixed and evolving arms share the same design points and common galaxy random numbers. Repeat with independent galaxy seeds and independent merger-tree volumes or higher-resolution trees to assess stochastic variance, sample variance and missing low-mass X-ray sources. The final error budget should include finite-volume and halo-resolution checks, especially in the sparsely populated redshift-14.5 JWST bin.

| Common parameter | Default prior for the grid |
|---|---|
| Native star formation efficiency normalization | Log uniform, 0.02 to 0.5 |
| Additional SFE exponent above redshift 10 | Uniform, −3 to 9 |
| Intrinsic SFR scatter per galaxy and snapshot | Uniform, 0 to 0.7 dex before gas supply limits |
| HMXB efficiency multiplier | Log uniform, 0.1 to 10 |
| Lower energy for host transmission | Uniform, 200 to 1500 eV |
| Ionizing escape normalization | Log uniform, 0.03 to 0.6 |
| HMXB response to IMF | Equal weight on a progenitor-scaled and an IMF-independent model |

These are configurable experimental priors. The cutoff acts on the intrinsic spectrum so that changing the host absorption changes both emergent luminosity and spectral shape. The matched SSP table, SFE pivot and halo selection are shared across the two IMF families. `IMF_RANGES` accepts JSON in the format of `pilot_ranges.json`. `IMF_BOTH_XRB=0` selects the progenitor model alone. `IMF_GALAXY_SEED` and `IMF_DESIGN_SEED` control the galaxy and quadrature draws separately. Use a new campaign directory for each distinct set of inputs.

## Observations and postprocessing

The default data contain 29 JWST UVLF points and 11 signed HERA Phase I bandpowers. The HERA likelihood convolves theory with the measured window functions and marginalizes nonnegative foreground contamination. For the lower-redshift comparison set `IMF_HST=1` to include 27 additional HST bins. The released HERA Phase II signed estimates and errors are supplied for overlays. Their covariance and window response are needed to incorporate them in the likelihood. [Observations and survey assumptions](data/OBSERVATIONS.md)

`fit/summary.json` and `fit/weights.csv` contain the inference. The `fit/report` directory contains posterior-predictive plots, machine-readable curves and an SFE summary. The observables include the global brightness temperature, multi-redshift PS, intrinsic/attenuated UV emissivity, scatter in soft X-rays at fixed UV magnitude and the halo masses contributing the X-ray emission.

To produce an SKA-Low forecast and measure fixed-IMF bias, generate a separate held-out realization, point the following variable to its postprocessed JSON and run from the directory containing the production grid. The supplied SKA-Low AA4 design uses a 1080-hour sensitivity at five redshifts and 30 band centers. It approximates the retained errors as independent. The Asimov fit uses the truth spectrum with this sensitivity. The injection additionally replaces the UVLF with the truth prediction.

```bash
export IMF_FORECAST_TRUTH=/path/to/independent/evolving/predictions.json
export IMF_INJECT="$IMF_FORECAST_TRUTH"
IMF_FIT_NAME=fit-ska bash research/imf_sfe/gadi.sh fit
IMF_SFE_PROXY=formed IMF_FIT_NAME=fit-formed bash research/imf_sfe/gadi.sh fit
IMF_SFE_PROXY=sfr_timescale IMF_FIT_NAME=fit-sfr bash research/imf_sfe/gadi.sh fit
```

The fiducial binary kernel uses local XRB calibration and a prescribed response to the ratio of massive-star counts. Current observations leave the IMF dependence of high-redshift HMXB formation uncertain. The absolute UV synthesis uses single-star evolutionary tracks with a metallicity floor of 0.0004. Supernova feedback includes the prompt massive-star contribution with an assumed direct-collapse threshold. These model choices motivate the separate binary-response and SFE-estimator comparisons. [Stellar populations](SSP.md) · [Feedback](FEEDBACK.md) · [Radiation and heating](RADIATION.md) · [Postprocessing and controls](POSTPROCESS.md) · [Inference and diagnostics](INFERENCE.md)
