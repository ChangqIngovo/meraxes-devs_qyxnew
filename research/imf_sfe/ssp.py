"""Assemble the Pop II response table consumed by Meraxes (NumPy and h5py)."""
import argparse
from pathlib import Path
import tempfile

import h5py
import numpy as np

from feedback import break_mass, feedback_kernels
from ssp_stars import STELLAR_FIELDS

TABLE = Path(__file__).with_name("data") / "lehmer24_xrb.csv"
SOLAR_Z_XRB = 0.02  # Lehmer et al. §2.1, scaled-solar O/H to absolute Z
XRB_SHAPE_Z = np.array([0.05, 0.10, 0.50, 1.00, 1.50])
UNITS = {"Lnu1500": "erg s^-1 Hz^-1 Msun_formed^-1", "Qion": "photons s^-1 Msun_formed^-1",
         "Qlyman": "photons s^-1 Msun_formed^-1", "LX": "erg s^-1 Msun_formed^-1",
         "returned_mass_fraction": "Msun/Msun_formed", "returned_metal_fraction": "Msun/Msun_formed",
         "sn_energy_erg_per_msun": "erg/Msun_formed"}


def progenitors(f):
    """Number born at 8--100 Msun per initial solar mass for the specified IMF."""
    mc = break_mass(f)
    norm = (0.1**-0.35 - mc**-0.35)/0.35 + mc**-1.35 * (100.-mc)
    low = (8.**-1.35 - max(mc, 8.)**-1.35)/1.35
    high = mc**-1.35 * np.log(100./max(mc, 8.))
    return (low+high)/norm


def empirical_xrb(fractions, z, age, raw, response, photon_index):
    """A young-XRB delay distribution normalized to Table 7's integral per SFR."""
    logtime = raw["log_age_yr"]
    shape_columns = raw.dtype.names[3:]
    shape = np.stack([np.interp(np.log10(np.maximum(age, 1.e-8)*1.e6),
                                logtime, raw[key]) for key in shape_columns])
    # Columns 7--21 give luminosities per surviving mass. We use only their
    # relative time dependence as a delay prior. The independent, per-SFR
    # columns below set the integrated output per unit *birth* mass.
    xrb = np.empty((len(z), len(age)))
    integrate = getattr(np, "trapezoid", None) or np.trapz
    exponent = 2.-photon_index
    if abs(exponent) < 1.e-8:
        band_ratio = np.log(2./0.2)/np.log(8./0.5)
    else:
        band_ratio = (2.**exponent-.2**exponent)/(8.**exponent-.5**exponent)
    for iz, metal in enumerate(z):
        zrel = metal/SOLAR_Z_XRB
        log_shape = [np.interp(np.log(zrel), np.log(XRB_SHAPE_Z), col) for col in shape.T]
        delay = 10.**np.array(log_shape)
        delay[(age < 10.**(logtime[0]-6)) | (age > 100.)] = 0.
        # Table convention is a young-source population (<100 Myr). Use a
        # one-Myr turn on at the first calibrated age and turn off at 100 Myr.
        delay *= np.clip(age-10.**(logtime[0]-6), 0., 1.) * np.clip(100.-age, 0., 1.)
        lx_sfr = 10.**np.interp(np.log(zrel), np.log(raw["z_solar"]), raw["log_lx_per_sfr"])
        # Lehmer §4 uses 1.6 between Kroupa and Salpeter L_X/SFR.
        xrb[iz] = delay / integrate(delay, age*1.e6) * lx_sfr * band_ratio / 1.6
    factors = [progenitors(f)/progenitors(0.) if response == "progenitors" else 1. for f in fractions]
    return np.array(factors)[:, None, None] * xrb


def resample_stars(values, old_z, old_age, z, age):
    """Linear in time, linear in luminosity versus log metallicity; clamp to available tracks."""
    result = np.empty((values.shape[0], len(z), len(age)))
    for i, rows in enumerate(values):
        at_age = np.array([np.interp(age, old_age, row) for row in rows])
        for k, column in enumerate(at_age.T):
            result[i, :, k] = np.interp(np.log(z), np.log(old_z), column)
    result[:, :, age > 2500.5] = 0.
    return result


def axes(source):
    values = [np.asarray(source[k], dtype=float) for k in ("f_massive", "metallicity", "age_myr")]
    if any(a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all() or (np.diff(a) <= 0).any() for a in values):
        raise ValueError("Axes must be finite, strictly increasing one-dimensional arrays")
    f, z, t = values
    if f[0] != 0. or f[-1] != 1. or z[0] <= 0 or t[0] != 0.:
        raise ValueError("SSP axes require f=0,1 endpoints, positive Z and a zero-age sample")
    return f, z, t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stellar-grid", type=Path, required=True, help="output of ssp_stars.py or a previous assembled table")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--xrb-response", choices=("progenitors", "constant"), default="progenitors")
    ap.add_argument("--photon-index", type=float, default=2., help="N(E) proportional to E^-Gamma for band conversion")
    ap.add_argument("--xrb-grid", type=Path, help="optional independent intrinsic LX grid on the identical output axes in 200--2000 eV")
    args = ap.parse_args()
    if args.output.resolve() == args.stellar_grid.resolve() or (args.xrb_grid and args.output.resolve() == args.xrb_grid.resolve()):
        ap.error("Choose an output path distinct from input tables")
    if not np.isfinite(args.photon_index) or not 0 < args.photon_index < 5:
        ap.error("Photon index must be strictly between 0 and 5")
    raw = np.genfromtxt(TABLE, skip_header=1, names=True, delimiter=",")
    with h5py.File(args.stellar_grid, "r") as source:
        f, old_z, old_age = axes(source)
        if old_age[-1] < 2499.:
            raise ValueError("Expected a stellar response grid extending to 2.5 Gyr")
        z = np.unique(np.round(np.r_[old_z, raw["z_solar"]*SOLAR_Z_XRB, XRB_SHAPE_Z*SOLAR_Z_XRB], 12))
        start = 10.**(raw["log_age_yr"][0]-6)
        age = np.unique(np.r_[old_age, start, start+1., 99., 100., 2501.])
        result = {}
        for key in STELLAR_FIELDS:
            value = np.asarray(source[key], dtype=float)
            if value.shape != (len(f), len(old_z), len(old_age)):
                raise ValueError(f"Shape mismatch for {key}")
            result[key] = resample_stars(value, old_z, old_age, z, age)
        provenance = {k:source.attrs[k] for k in ("stellar_source", "starburst99_source_sha256")}
    result.update(feedback_kernels(f, z, age))
    if args.xrb_grid:
        with h5py.File(args.xrb_grid, "r") as external:
            if not all(np.array_equal(a,b) for a,b in zip(axes(external), (f,z,age))):
                raise ValueError("External LX grid must match all three assembled axes")
            if (external.attrs["xray_min_ev"], external.attrs["xray_max_ev"]) != (200., 2000.):
                raise ValueError("Expected external 200--2000 eV intrinsic LX")
            result["LX"] = external["LX"][:]
            model = external.attrs["hmxb_model"]
            xrb_reference = external.attrs.get("xrb_reference", model)
    else:
        result["LX"] = empirical_xrb(f, z, age, raw, args.xrb_response, args.photon_index)
        model = f"Lehmer+2024 Table 7 young-XRB empirical anchor; IMF response={args.xrb_response}; photon index={args.photon_index:g}"
        xrb_reference = "https://arxiv.org/abs/2410.19901; host 0.5--8 keV transmission set to unity in reference calibration"
    provenance.update(xray_min_ev=200., xray_max_ev=2000., hmxb_model=model,
                      xrb_reference=xrb_reference,
                      feedback_source="Nomoto, Kobayashi & Tominaga 2013; prompt 8--40 Msun CCSNe, 1e51 erg per event",
                      imf="Cueto+2024 continuous Salpeter (-2.35) to log-flat (-1) above transition mass; 0.1--100 Msun",
                      uv_continuum="Intrinsic stellar-only specific luminosity at 1500 Angstrom",
                      schema_version=1)
    for key, field in result.items():
        if field.shape != (len(f), len(z), len(age)) or not np.isfinite(field).all() or field.min() < 0:
            raise ValueError(f"Invalid dimensions or values for {key}")
    if np.any(result["returned_metal_fraction"] > result["returned_mass_fraction"]) or np.max(result["returned_mass_fraction"]) > 1.:
        raise ValueError("Ejected mass fractions inconsistent")
    for key in ("returned_mass_fraction", "returned_metal_fraction", "sn_energy_erg_per_msun"):
        if np.any(result[key][:, :, 0] != 0.) or np.any(np.diff(result[key], axis=2) < 0):
            raise ValueError(f"Invalid cumulative response in {key}")
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with h5py.File(tmp_path, "w") as out:
            out.attrs.update(provenance)
            for name, value in (("f_massive", f), ("metallicity", z), ("age_myr", age)):
                out[name] = value
            for key, field in result.items():
                out.create_dataset(key, data=field, compression="gzip", shuffle=True).attrs["unit"] = UNITS[key]
        tmp_path.replace(args.output)
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
