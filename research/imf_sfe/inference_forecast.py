#!/usr/bin/env python3
"""Build a hypothetical multi-z PS sensitivity target and bandpower windows.

This is a sensitivity requirement test. Thermal errors, survey volume and usable
mode fraction are design inputs. An actual survey forecast should substitute
its published response and total covariance in inference.py --forecast.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from inference import Block, Prediction, ascending, vector


def forecast(reference, redshifts, edges, volume, fraction, thermal_sigma, calibration):
    z = ascending(vector(redshifts, "redshifts"), "redshifts")
    e = ascending(vector(edges, "k edges"), "k edges")
    if len(e) < 2 or e[0] <= 0 or not all(np.isfinite([volume,fraction,thermal_sigma,calibration])):
        raise ValueError("positive finite shell edges and finite design inputs are required")
    if volume <= 0 or not 0 < fraction <= 1 or thermal_sigma <= 0 or calibration < 0:
        raise ValueError("volume and thermal_sigma must be positive, 0 < fraction <= 1, calibration >= 0")
    # Full real-field mode count; factor 2 in the sample variance accounts for
    # Hermitian pairs. Uniform sampling of the surviving solid angle is assumed.
    nshell = len(e)-1
    counts = volume * fraction * np.diff(e**3) / (6 * np.pi**2)
    if np.any(counts < 2):
        raise ValueError("design contains a shell with fewer than two real-field Fourier modes")
    nodes, weights = leggauss(8)
    wn = len(nodes)
    knodes = (e[:-1,None] + e[1:,None])/2 + np.diff(e)[:,None] * nodes/2
    w = weights * knodes**2
    w /= w.sum(axis=1)[:,None]
    response = np.zeros((nshell, wn * nshell))
    for i in range(nshell):
        response[i,i*wn:(i+1)*wn] = w[i]
    kavg = np.sum(w * knodes, axis=1)
    row = {"name":"hypothetical_heating_epoch_bands", "source":"Hypothetical sensitivity target; "
           "assumed thermal error, Gaussian coeval sample variance, retained Fourier-mode fraction "
           "and a common bandpower calibration error. No telescope performance is implied.",
           "observable":"ps", "kind":"gaussian", "z":np.repeat(z,nshell).tolist(),
           "x":np.tile(kavg,len(z)).tolist(), "window_k":knodes.ravel().tolist(),
           "window":np.tile(response,(len(z),1)).tolist()}
    design = Block({**row, "sigma":[thermal_sigma]*len(row["x"])}, forecast=True)
    spectrum = design.project(reference)
    sample = (2 / np.tile(counts,len(z))) * spectrum**2
    # Thermal_sigma represents a final, per-band, independent measurement error
    # (not a power per Fourier mode). Sample and calibration errors are additional.
    cov = np.diag(thermal_sigma**2 + sample) + calibration**2 * np.outer(spectrum,spectrum)
    row["covariance"] = cov.tolist()
    return {"design":{"label":"hypothetical", "instrument":None,
                      "reference":str(reference.path), "k_edges_cMpc_inv":e.tolist(),
                      "volume_per_redshift_cMpc3":volume,
                      "usable_mode_fraction":fraction, "thermal_sigma_per_band_mK2":thermal_sigma,
                      "fractional_common_power_calibration":calibration,
                      "full_real_field_mode_counts_per_shell":counts.tolist(),
                      "reference_bandpowers_mK2":spectrum.tolist(),
                      "approximations":["independent coeval shells before calibration",
                                        "Gaussian cosmic sample variance",
                                        "scalar retained fraction for foreground loss",
                                        "no signal loss or light-cone evolution within a redshift bin"]},
            "blocks":[row]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True, help="Meraxes prediction for sample variance")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--redshifts", type=float, nargs="+", default=[10,12,15,18])
    ap.add_argument("--k-edges", type=float, nargs="+", default=[0.08,0.14,0.25,0.45],
                    help="physical comoving Mpc^-1")
    ap.add_argument("--volume", type=float, default=200**3, help="effective volume per coeval slice, cMpc^3")
    ap.add_argument("--fraction", type=float, default=0.25, help="assumed fraction of retained Fourier modes")
    ap.add_argument("--thermal-sigma", type=float, required=True, help="assumed independent error per band, mK^2")
    ap.add_argument("--calibration", type=float, default=0.05, help="common fractional error on all powers")
    args = ap.parse_args()
    data = forecast(Prediction(args.reference), args.redshifts,args.k_edges,args.volume,
                    args.fraction,args.thermal_sigma,args.calibration)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
