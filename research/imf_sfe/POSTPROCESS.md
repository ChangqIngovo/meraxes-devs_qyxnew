# Measuring the model outputs

Run the reduction on the Meraxes master file beside its MPI rank and grid files. NumPy, SciPy and h5py are required.

```sh
python research/imf_sfe/postprocess.py output/meraxes.hdf5 --output predictions.json --workers 4
```

The default product includes every saved galaxy snapshot. UV magnitudes are dust-attenuated, rest-frame absolute AB magnitudes at 1500 Å. Modes 1 and 2 both read the IMF-dependent SSP luminosities. The UVLF counts galaxies per simulation volume and magnitude interval. Zero-count bins are retained. Counts, intrinsic and attenuated luminosity density, and conditional means and dispersions of positive log X-ray luminosities are recorded. The fraction of X-ray-dark galaxies in an occupied UV bin is one minus `n_positive_x / uv_counts`. Host-assigned emissivities and the UVLF include non-ghost catalogue members. Meraxes also deposits light from tracked ghosts during temporary halo non-detections. Their FOF mass is unavailable. The separate `epsilon_x_all_sources` includes their contribution, `epsilon_x_unassigned_ghosts`, and can be compared directly with the native total HMXB heating input. `rho_uv_intrinsic_all_sources` and `rho_uv_attenuated_all_sources` cover the same population.

The primary SFE is the mean of the surviving Pop II stellar mass divided by the cosmic baryon fraction times FOF virial mass in occupied hosts within 0.1 dex of 10¹⁰ solar masses. Members are summed within each rank-local FOF before averaging hosts. This is a stellar-to-halo mass measurement. The separate `sfe_formed` tracks all mass formed before stellar mass loss. The separate `sfe_sfr_times_0p2_hubble_time` measures the instantaneous-SFR proxy with a star-formation time of 0.2 Hubble times. The reported host count allows the sampling of a given mass to be checked. Host emissivity arrays store integrated densities per mass bin and include an underflow and an overflow bin.

The default coeval 21-cm estimator takes the volume mean of the saved total `delta_T` cube and Fourier-transforms its dimensional fluctuation in mK. Each populated spherical shell reports the mode-weighted mean of k³ P(k)/(2π²), counting both conjugate modes, from the fundamental through the axial Nyquist. The individual cube mean can pass through zero. `--ps native` reads the native Meraxes stored estimator. A missing cube leaves the default spectrum absent. The units are inverse cMpc for k and square mK for the dimensional band power. The snapshot also records available neutral fraction, gas and spin temperatures, Lyα coupling, and the X-ray contribution to the gas-temperature derivative per unit redshift. Negative values of that derivative indicate heating as redshift decreases.

## Synthetic integration test

From the checkout root, use a CPU build of Meraxes with its MPI and HDF5 runtime libraries available.

```sh
python research/imf_sfe/smoke_inputs.py /tmp/imf-sfe-smoke \
  --ssp research/imf_sfe/data/ssp_fiducial.h5 --meraxes /path/to/meraxes
```

This generates 24 occupied FOF hosts with deterministic mass histories, 37 snapshots from redshift 35 to 8, and periodic density and velocity fields on an 8³ grid in a 10 cMpc/h box. Both IMF families and a control with zero HMXB luminosity run through the normal Meraxes executable. The shared ionizing escape fraction normalization is 0.0002 to retain neutral gas in this artificial volume. The script reduces each output, checks the MPI heating code's volume-averaged HMXB emissivity against the summed escaping galaxy luminosities, and verifies the initial temperature spectrum, mass selection, and response to HMXB heating. Each model has a `predictions.json` and the directory has a `smoke_summary.json`.

In the fiducial integration test at redshift 15, the fixed and evolving branches returned mean brightness temperatures of 32.15 and 32.50 mK, respectively. At k = 0.600 inverse cMpc their powers were 0.222 and 0.528 square mK. Turning off the HMXBs in the evolving branch reduced the mean gas temperature from 1995 K to 4.67 K and changed the brightness temperature to −285.5 mK. These numbers test propagation through the code. Estimating a JWST or HERA constraint requires a representative halo sample, adequate volume and resolution, and marginalization over the SFE and radiation parameters.

Generate the required response table once with `bash research/imf_sfe/build_ssp.sh` before running the standalone reproduction commands.
