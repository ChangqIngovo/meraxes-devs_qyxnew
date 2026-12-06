# Inferring the rise in star formation efficiency

The comparison uses the same measured UVLFs for both Pop II IMF families and evaluates both with and without a multi-redshift 21-cm likelihood. The primary estimand is the log change in the integrated baryon conversion proxy at fixed halo mass. The postprocessor defines the numerator, halo selection and baryon fraction. The default reports the surviving Pop II stellar mass proxy. Use `--sfe-proxy formed` for the available gross formed stellar mass proxy or `--sfe-proxy sfr_timescale` for the instantaneous 0.2 Hubble-time SFR proxy. The gross mass convention, including whether Pop III contributes when enabled, is set by the saved catalogue; compare like definitions across runs. Dhandha et al. describe their population-averaged efficiency and its connection to stellar-to-halo mass in §2.2.1. A Meraxes star formation law parameter, the instantaneous SFR, cumulative formed mass and surviving stellar mass give different quantities. Report the definition in `summary.json` when comparing results. [Dhandha et al. 2025](https://arxiv.org/html/2503.21687v2)

## Run

From the repository root, after populating a parameter grid with the HDF5 postprocessor, run

```bash
python3 research/imf_sfe/inference.py --grid /path/to/grid.json \
  --observations /path/to/uvlf-and-hera.json \
  --history-z 8 9 10 11 12 13 14 15 --baseline-z 10 --target-z 15 \
  --output /path/to/fit
```

Add `--forecast forecast.json --truth <model-id-or-prediction-path>` for an Asimov PS forecast. This combines measured UVLFs with predicted PS values and the supplied forecast covariance. Measured HERA data are evaluated in a separate fit. Add `--inject <model-id-or-prediction-path>` for a separate injection with the truth model's UVLF and PS. For bias estimates prefer an independent held-out realization. Injections use the Gaussian PS measurement design from the forecast (or Gaussian PS detections when an explicit forecast is absent). A published upper-limit threshold is inappropriate as a mock bandpower draw. The Asimov run measures expected bias under the chosen covariance; noise realizations and held-out ICs are required to estimate frequentist coverage.

`summary.json` reports posterior medians and 16th/84th percentiles in the fixed family, the evolving family and their posterior-weighted mixture. Its `log10_sfe_ratio` is log10[SFE(target)/SFE(baseline)] for each realization before computing posterior quantiles. `fixed_minus_evolving_median_log10_rise` is in dex. A positive value means fixing the IMF leads to a larger inferred rise. A null interval denotes an undefined log ratio (zero SFE at an anchor carries positive posterior mass). The reported fractional reduction in 68% interval width is one minus joint width divided by UV-only width. Negative reductions can occur. A null reduction denotes zero or undefined baseline width. `weights.csv` contains the posterior probability for each grid row in each fit after model averaging.

## Prediction and prior

The grid JSON has a `models` list. Every entry contains a unique `id`, a `family` (`fixed` or `evolving`), a `prediction` path relative to the manifest, a positive `prior_mass`, and a `parameters` object containing the sampled physical parameters. A prediction file is the standard `postprocess.py` product. In addition to snapshot `z`, `sfe`, `muv`, `phi`, `k`, and `delta2` values, it carries top-level `log10_halo_mass_msun` and `sfe_definition` metadata.

Explicit grid-cell prior masses are normalized *within* each family, followed by family priors from `family_priors` (default fixed 0.5, evolving 0.5). Use integration-cell volumes under a declared physical prior or weights for samples drawn from a prior, accounting for any uneven seed replication. Supply `nuisance_parameters` listing the shared SFE, burst, X-ray and absorption axes. By default all common parameter names are checked. Missing nuisance partners or unequal joint nuisance prior masses across the families raise an error unless the manifest explicitly records a `different_prior_reason`; this changes the interpretation of the comparison. Family-specific IMF parameters can have additional physically motivated priors. Document parameter ranges, transformed priors, treatment of seeds and family prior probabilities with the campaign.

The inverse CDF of the discrete weighted models is used for credible limits. A grid with less than a few populated posterior cells cannot resolve a posterior width. Inspect `effective_grid_rows` and `weights.csv`, rerun with a finer or larger grid, and check convergence of the quantiles. Repeat forecasts with justified variations in foregrounds and covariance. When comparing family evidences, within each experiment the data selection and nuisance priors must be consistent. Grid fits using independent thermal power limits should not be described as a reproduction of Dhandha et al.'s full multiwavelength likelihood.

## Observational input

Every observed/forecast JSON file contains `blocks`. Each block has a unique `name`, a provenance `source`, `observable` (`uvlf` or `ps`), `kind`, an effective `z` and an `x` coordinate per datum. `y` is required for observations. Blocks are independent; put correlated points in a single covariance block. Overlapping surveys, products or estimators derived from the same modes must not be added as independent measurements.

| Field | Meaning |
| --- | --- |
| `x`, UVLF | Dust-attenuated rest-frame 1500 Å absolute AB magnitude. Optional arrays `x_lo,x_hi` request a bin-average; this integrates overlap against intrinsic model histogram edges when available. |
| `y`, UVLF | Linear number density per comoving Mpc³ per magnitude. Supply errors in the same linear units. |
| `x, y`, PS | Comoving wavenumber in Mpc⁻¹ and dimensional brightness-temperature bandpower Δ² in mK². Convert published h Mpc⁻¹ using the observational release's fiducial h and document it. |
| `window_k, window` | Optional PS response at true physical k nodes. The matrix has one row per bandpower and its multiplication returns predicted bandpowers in the data convention. Without this, theory is sampled at the supplied effective k. |
| `kind=gaussian` | `sigma` or a symmetric positive definite `covariance` in squared data units. Independent split-normal measurements can instead supply `err_minus,err_plus` about `y`. |
| `kind=upper` | A genuine censored measurement with independent Gaussian measurement noise `sigma` and threshold `y`. Uses the probability of falling below that threshold. Use only with a justified sampling model. |
| `kind=hera_foreground` | Supply signed measured power estimator `y` and its independent Gaussian error `sigma`. Marginalizing an unknown additive nonnegative foreground with a flat prior gives log Φ[(y−model)/sigma]. A plotted confidence bound alone is insufficient to determine both parameters. |
| forecast block | A Gaussian PS block with an explicit survey/noise model in `source` and `sigma` or `covariance`. Means come from the supplied truth model. Include thermal noise, sample variance and foreground treatment appropriate to the experiment. |

All snapshots and model predictions used in interpolation must bracket the data. The implemented projection is linear in redshift and coordinate using effective observed redshift. For a broad photometric selection or broad instrument frequency kernel, supply separately forward-modelled matched bins or implement the survey selection operator before treating a fit as a precision constraint. A nonzero model count in a finite volume is not guaranteed for very rare objects; evaluate finite-volume uncertainty, selection and faint-end resolution before interpreting the absolute goodness of fit.

## Reproduce checks

```bash
python3 -m unittest discover -s research/imf_sfe -p test_inference.py -v
```

## Hypothetical heating-era sensitivity test

For the same reference realization, compare independent per-band thermal errors of 20 and 5 mK². These two targets illustrate the precision the proposed discrimination would require. The generator convolves the reference PS with spherical k²-weighted shell windows at z = 10, 12, 15 and 18. The default windows span 0.08–0.45 comoving Mpc⁻¹. Its covariance includes independent thermal variance, reference-dependent Gaussian sample variance and a common fractional power calibration term. The default effective volume of (200 cMpc)³, retained-mode fraction of 0.25 and calibration precision of 5% are assumptions. The generated design records them and the predicted mode counts explicitly. These targets do not estimate SKA/HERA performance.

```bash
for sigma in 20 5; do
  python3 research/imf_sfe/inference_forecast.py --reference /path/to/reference/predictions.json \
    --thermal-sigma "$sigma" --output "forecast-${sigma}.json"
  python3 research/imf_sfe/inference.py --grid /path/to/grid.json \
    --observations /path/to/uvlf-and-hera.json --forecast "forecast-${sigma}.json" \
    --truth /path/to/reference/predictions.json --inject /path/to/reference/predictions.json \
    --output "fit-${sigma}"
done
```

Use a reference that brackets the entire survey redshift and k range. For an instrument-specific result, replace the design JSON with a cited response matrix and full positive-definite covariance in the same units. The likelihood keeps the covariance fixed during each forecast fit.

## Published SKA sensitivity design and generated research report

The bundled SKA AA4 forecast design has 1080 hours of integration, 30 retained power measurements across five frequency bands, and externally modelled noise. Its assumptions and provenance are in `data/OBSERVATIONS.md`. Supply a truth realization with spectra reaching the highest band near z=22.67. Report it as a forecast. The actual HERA estimates continue to enter only the measured-data fit.

```bash
python3 research/imf_sfe/inference.py --grid /path/to/grid.json \
  --observations research/imf_sfe/data/observations.json research/imf_sfe/data/hst.json \
  --forecast research/imf_sfe/data/ska_aa4_forecast.json --truth /path/to/reference/predictions.json \
  --inject /path/to/reference/predictions.json --output /path/to/fit

python3 research/imf_sfe/report.py --grid /path/to/grid.json --fit /path/to/fit \
  --observations research/imf_sfe/data/observations.json research/imf_sfe/data/hst.json \
  --experiment observed_uv_plus_ps --output /path/to/report-hera
```

Run the last command with `--experiment observed_uv_plus_forecast_ps` and a separate directory to plot the forecast. The report writes four figures in `posterior_predictive.pdf` (UVLF, SFE/global brightness temperature, multi-scale PS, and emissivity by host), `prediction_intervals.csv` and `research_summary.md`. Conditional bands summarize uncertainty in the simulation-grid prediction; measurement noise and scatter among individual galaxies are separate. The CSV leaves missing outputs blank and records their posterior coverage. It does not renormalize away missing models. The ratio uses escaping soft X-ray emissivity and intrinsic 1500 Å emissivity. Host fractions are based on summed escaping X-rays or intrinsic UV below the chosen mass bin boundary, default 10^10 solar masses.
