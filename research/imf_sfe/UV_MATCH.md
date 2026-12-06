# Does matching the UV luminosity density match the 21-cm signal?

At redshift 14.991 the fixed-IMF Genesis L10 pilot gives a dust-attenuated 1500 Å luminosity density of 4.713 × 10²⁵ erg s⁻¹ Hz⁻¹ cMpc⁻³. Holding the trees, seed, feedback choice, and all other parameters fixed, we varied only the evolving IMF model’s star-formation parameter. With `SfEfficiency=0.026372` the model gives 4.699 × 10²⁵ in the same units, 0.293% below the fixed reference. The fixed model uses 0.15. These are parameters of the galaxy star-formation law. Neither sample contains a halo within 0.1 dex of 10¹⁰ solar masses at this epoch.

| Model | UV density / fixed | Escaping X / observed UV (10¹³ Hz) | Mean Tk (K) | Mean Ts (K) | Mean Lyα coupling | Mean xHI | Mean Tb (mK) | Δ² (mK²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed IMF | 1.0000 | 2.043 | 112.3 | 101.3 | 13.71 | 0.9830 | +18.70 | 2.987 |
| Evolving IMF, original parameter | 2.9664 | 1.410 | 266.9 | 243.5 | 53.17 | 0.8974 | +23.52 | 14.32 |
| Evolving IMF, UV matched | 0.9971 | 1.270 | 70.0 | 67.8 | 17.68 | 0.9675 | +11.22 | 1.553 |
| Evolving IMF, matched parameter, IMF-independent HMXB response | 0.9971 | 0.440 | 24.4 | 25.1 | 16.15 | 0.9685 | −24.00 | 17.44 |

X/UV divides the escaping 0.5–2 keV HMXB luminosity density by the dust-attenuated 1500 Å specific luminosity density of the same halo-associated galaxies. The reduction sums UV light down to the simulation’s resolved galaxy population. The intrinsic UV densities are 4.916 × 10²⁵ and 5.805 × 10²⁵ erg s⁻¹ Hz⁻¹ cMpc⁻³ in the fixed and matched models, respectively. Including tracked galaxies that temporarily lack an identified halo, the total X-ray luminosity densities entering the heating calculation are 9.871 × 10³⁸ and 6.122 × 10³⁸ erg s⁻¹ cMpc⁻³ for the fixed and UV-matched populations. Powers are measured at the same k = 0.599878 cMpc⁻¹ shell, with 12 modes including conjugates.

Matching the UV density leaves 37.8% less soft X-ray power per unit UV in the evolving model. Its gas is cooler and its Lyα coupling is stronger. The resulting mean 21-cm brightness temperature falls by 7.47 mK and its power at the measured scale falls by 48.0%. The last row repeats the matched model at its fitted parameter, removing the explicit massive-star progenitor enhancement from the HMXB table while retaining the age and metallicity dependence. The mean spin temperature drops below the 43.6 K CMB and the global signal moves into absorption. All stellar, supernova and metal-return responses and the fixed-IMF X-ray table slice are identical between these two evolving runs.

## What the UV match selects

The same integrated light can come from different numbers of galaxies at different magnitudes. The fixed and matched catalogues contain 6,004 and 6,001 non-ghost galaxies. Their respective counts in six magnitude bins are shown below.

| Rest-frame attenuated absolute magnitude interval | Fixed | Evolving, matched |
| --- | ---: | ---: |
| −26 to −18 | 1 | 1 |
| −18 to −16 | 17 | 29 |
| −16 to −14 | 192 | 150 |
| −14 to −12 | 476 | 220 |
| −12 to −10 | 329 | 327 |
| −10 to −8 | 49 | 276 |

Normalizing each six-bin histogram to unit total gives a total variation distance of 0.259, half the sum of the absolute differences in bin probabilities. The match controls one luminosity-weighted moment at one epoch. A fit to the JWST UVLF must use its measured magnitude bins, redshift dependence and uncertainties. Determining whether the residual 21-cm differences are observable requires larger volumes, observational window functions and a likelihood that marginalizes over the stellar and HMXB parameters.

## Reproduce this comparison

First complete the paired L10 driver. The matching driver reuses its frozen executable, SSP, input parameters and MPI settings. It runs the evolving model at successively smaller efficiencies until the UV target is bracketed, then evaluates native models within the bracket using log interpolation. The accepted model is the first within 0.9%. This finds a solution connected to the baseline by the sampled bracket without assuming a unique global solution. The final binary-response control uses the accepted efficiency and records its UV mismatch directly.

```sh
python3 research/imf_sfe/match_l10_uv.py --pair /path/to/l10-pair \
  --output /path/to/new/uv-match --ranks 2
```

Only snapshot 48 is saved in the truncated runs. The fixed truncated control reproduces the full fixed-run UV density to better than one part in a million. The driver retains parameters, native logs, reduced predictions, the search history and the CSV. Its temporary native HDF5 runs are removed after reduction. [Paired run](L10.md) · [Measured values](data/uv_matched_l10.csv)
