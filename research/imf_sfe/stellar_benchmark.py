"""Quantify differential UV conversion and HMXB output for controlled Pop II populations."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent


def massive_fraction(z, abundance):
    # Same Chon–Cueto closure and boundary treatment as src/core/imf_transition.c.
    log_z = np.log10(max(1e-4, abundance / .0134))
    x = 1 + min(-1, log_z)
    return float(np.clip(1.07*(1 - 2**x) + .04*2.67**x*np.clip(z, 0, 20), 0, 1)
                 * np.clip(-log_z, 0, 1))


def rates(table, z, abundance, duration):
    f = massive_fraction(z, abundance)
    axes = tuple(table[name][:] for name in ("f_massive", "metallicity", "age_myr"))
    if not 0 < duration <= axes[-1][-1]:
        raise ValueError("Duration falls outside SSP age grid")
    t = np.r_[axes[-1][axes[-1] < duration], duration]
    Z = np.full_like(t, np.clip(abundance, axes[1][0], axes[1][-1]))
    result = {}
    for name in ("Lnu1500", "Qion", "LX"):
        kernel = RegularGridInterpolator(axes, table[name][:])
        fixed, evolving = (float(trapezoid(kernel(np.column_stack((np.full_like(t, v), Z, t))), t)*1e6)
                           for v in (0, f))
        if min(fixed, evolving) <= 0:
            raise ValueError(f"{name} has zero emission in this age window")
        result[name] = {"fixed": fixed, "evolving": evolving, "ratio": evolving / fixed}
    return {"z": z, "Z_over_Zsun": abundance/.0134, "f_massive": f, "constant_sfr_age_myr": duration,
            "rates_per_msun_per_year": result,
            "lx_at_matched_intrinsic_uv_ratio": result["LX"]["ratio"] / result["Lnu1500"]["ratio"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ssp", type=Path, default=HERE / "data/ssp_fiducial.h5")
    ap.add_argument("--duration-myr", type=float, default=100)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    with h5py.File(args.ssp, "r") as table:
        # Fixed-birth-environment examples. Zsun follows the IMF convention;
        # the stellar tracks and XRB calibration use absolute mass fraction.
        rows = [rates(table, z, .0134*rel, args.duration_myr) for z, rel in
                ((10., .1), (15., .1), (10., .03), (15., .03), (10., 1.))]
        model = str(table.attrs["hmxb_model"])
    pairs = []
    for i, j in ((0, 1), (2, 3), (0, 3), (4, 3)):
        b10 = rows[i]["rates_per_msun_per_year"]["Lnu1500"]["ratio"]
        b15 = rows[j]["rates_per_msun_per_year"]["Lnu1500"]["ratio"]
        pairs.append({"Z10_solar": rows[i]["Z_over_Zsun"], "Z15_solar": rows[j]["Z_over_Zsun"],
                      "uv_only_offset_in_inferred_log10_sfr_rise_dex": float(np.log10(b15 / b10))})
    output = {"description": "Constant SFR for the stated duration. Fixed birth IMF and abundance within each "
              "population. Intrinsic 1500-A light and unabsorbed 0.2-2 keV X-rays. No halo, feedback or dust fit.",
              "hmxb_model": model, "populations": rows, "two_epoch_comparisons": pairs}
    text = json.dumps(output, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
