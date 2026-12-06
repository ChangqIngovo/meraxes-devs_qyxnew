#!/usr/bin/env python3
"""Measure rest-frame Pop II UVLF, halo SFE, and coeval total 21-cm statistics.

Run on the master HDF5 in the same directory as its rank/grid files. All
physical cMpc quantities below have the simulation's h factor removed.
"""

import argparse
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from scipy import fft


SFE_DEFINITION = (
    "mean over occupied non-ghost FOF hosts of total surviving Pop II stellar "
    "mass in all members / (cosmic baryon fraction * FOF virial mass)"
)
AB_ZERO = 2.5 * np.log10(4.0 * np.pi * (10.0 * 3.085677581491367e18) ** 2) - 48.60
HOST_EDGES = np.arange(5., 15.25, 0.25)
MYR = 1e6 * 365.25 * 86400.0


def scalar(attrs, key):
    a = np.asarray(attrs[key])
    if a.size != 1:
        raise ValueError(f"Expected one value for {key}, found shape {a.shape}")
    value = a.reshape(-1)[0].item()
    return value.decode("utf-8").rstrip("\x00") if isinstance(value, bytes) else value


def rest_uv_band(params):
    """Actual ordering in magnitudes.c is beta bands, rest bands, observer bands."""
    if "RestBands" not in params:
        return None
    def edges(name):
        txt = str(scalar(params, name)) if name in params else ""
        return np.asarray([float(tok) for tok in txt.split(",") if tok.strip()]).reshape(-1, 2)
    rest = edges("RestBands")
    candidates = np.flatnonzero(np.isclose(rest.mean(axis=1), 1500., atol=1.))
    return len(edges("BetaBands")) + int(candidates[0]) if candidates.size else None


def hubble_years(params, z):
    a = 1. + z
    e2 = float(scalar(params, "OmegaM")) * a ** 3 + float(scalar(params, "OmegaLambda")) * (
        a ** (3 * (1 + float(scalar(params, "wLambda")))) if "wLambda" in params else 1.)
    for key, exponent in (("OmegaR", 4), ("OmegaK", 2)):
        if key in params:
            e2 += float(scalar(params, key)) * a ** exponent
    return 3.085677581491367e19 / (100. * float(scalar(params, "Hubble_h")) * np.sqrt(e2)) / (MYR / 1e6)


def bandpowers(cube, length, workers=1):
    """Mode-weighted mean of k^3 |FFT|^2 V/(2 pi² N^6); keep full spherical shells."""
    n = cube.shape[0]
    if cube.shape != (n, n, n) or n < 2:
        raise ValueError(f"Expected a coeval cubic grid, found {cube.shape}")
    field = np.array(cube, dtype=np.float32, copy=True)
    ave = float(np.mean(field, dtype=np.float64))
    if not np.isfinite(ave):
        raise ValueError("Non-finite brightness temperature")
    # Use the dimensional field directly, including at the absorption/emission crossing.
    field -= ave
    modes = fft.rfftn(field, workers=workers)
    del field
    modes[0, 0, 0] = 0.
    k0 = 2. * np.pi / length
    # Put the fundamental safely above the first bin boundary.
    edges = k0 * 0.9999 * np.power(1.25, np.arange(2 + int(np.ceil(np.log(n) / np.log(1.25)))))
    k_nyquist = np.pi * n / length
    edges = np.r_[edges[edges < k_nyquist], np.nextafter(k_nyquist, np.inf)]
    kxy = fft.fftfreq(n) * n * k0
    kz = fft.rfftfreq(n) * n * k0
    weights = np.full(kz.size, 2)
    weights[0] = 1
    if not n % 2:
        weights[-1] = 1
    kperp2 = kxy[:, None] ** 2 + kz[None, :] ** 2
    count = np.zeros(len(edges) - 1)
    ksum = np.zeros_like(count)
    psum = np.zeros_like(count)
    norm = length ** 3 / (n ** 6 * 2 * np.pi ** 2)
    for ix, kx in enumerate(kxy):
        kval = np.sqrt(kx ** 2 + kperp2)
        bins = np.searchsorted(edges, kval, side="right") - 1
        keep = (bins >= 0) & (bins < count.size)
        weight = np.broadcast_to(weights, kval.shape)[keep]
        idx = bins[keep]
        k = kval[keep]
        amp = modes[ix][keep]
        power = (amp.real.astype(np.float64) ** 2 + amp.imag.astype(np.float64) ** 2) * norm
        count += np.bincount(idx, weights=weight, minlength=count.size)
        ksum += np.bincount(idx, weights=weight * k, minlength=count.size)
        psum += np.bincount(idx, weights=weight * k**3 * power, minlength=count.size)
    good = count > 0
    return {"global_tb_mK": ave, "k": (ksum[good] / count[good]).tolist(),
            "delta2": (psum[good] / count[good]).tolist(), "n_modes": count[good].astype(int).tolist(),
            "ps_estimator": "full-sphere coeval cube to axial Nyquist"}


def brightness(group, length, params, ps_method, workers):
    out = {"global_tb_mK": None, "k": [], "delta2": [], "ps_estimator": None}
    if "Grids" not in group:
        return out
    grid = group["Grids"]
    for ds, attr, key in (("xH", "volume_weighted_global_xH", "xhi_volume"),
                          ("Tk_box", "volume_ave_TK", "tk_mean_K"),
                          ("TS_box", "volume_ave_Xheat", "xheat_dTk_dz_K"),
                          ("TS_box", "volume_ave_xalpha", "xalpha_mean"),
                          ("TS_box", "volume_ave_TS", "ts_mean_K")):
        if ds in grid and attr in grid[ds].attrs:
            value = float(scalar(grid[ds].attrs, attr))
            out[key] = value if np.isfinite(value) else None
    if "delta_T" not in grid:
        return out
    if not int(scalar(params, "Flag_IncludeSpinTemp")):
        raise ValueError("A saturated-temperature run cannot measure the heating signal")
    delta = grid["delta_T"]
    if ps_method == "cube" and delta.ndim == 3:
        out.update(bandpowers(delta, length, workers))
    else:
        if "volume_ave_Tb" in delta.attrs:
            out["global_tb_mK"] = float(scalar(delta.attrs, "volume_ave_Tb"))
        if ps_method == "native" and {"PS_data", "k_bins"} <= set(grid):
            # The native Meraxes estimator samples the stored real-FFT half cube.
            k, p = grid["k_bins"][:], grid["PS_data"][:]
            n = int(scalar(params, "ReionGridDim"))
            good = np.isfinite(k) & (k > 0) & (k <= np.pi * n / length)
            if not np.all(np.isfinite(p[good]) & (p[good] >= 0)):
                raise ValueError("Invalid native PS. Use --ps cube with saved delta_T.")
            out.update(k=k[good].tolist(), delta2=p[good].tolist(), ps_estimator="Meraxes native coeval")
    return out


def nonnegative(x, name):
    if not np.all(np.isfinite(x) & (x >= 0)):
        raise ValueError(f"Invalid {name} for a catalogue member")
    return x.astype(np.float64)


def catalogues(group, params, edges, length, z, target, half_width, mode):
    """Only one MPI-rank catalogue resident at once. CentralGal is rank-local."""
    volume = length**3
    baryons = float(scalar(params, "BaryonFrac"))
    if not 0 < baryons <= 1:
        raise ValueError("BaryonFrac must lie in (0,1]")
    mass_unit = float(scalar(params, "UnitMass_in_g")) / 1.989e33 / float(scalar(params, "Hubble_h"))
    phot_band = rest_uv_band(params) if mode == 0 else None
    nmag = np.zeros(edges.size - 1, dtype=np.int64)
    host_luv = np.zeros(len(HOST_EDGES) + 1)
    host_xray = np.zeros_like(host_luv)
    host_sfr = np.zeros_like(host_luv)
    sums = np.zeros(4)
    n_hosts = 0
    nrows = 0
    n_kept = 0
    has_gross = True
    has_uv = has_xray = mode in (1, 2)
    n_xray = np.zeros_like(nmag)
    logx_sum = np.zeros(nmag.size)
    logx2_sum = np.zeros(nmag.size)
    intrinsic_luv = 0.
    dusty_luv = 0.
    ghost_lx = ghost_uv = ghost_uv_dust = 0.
    for name in sorted(g for g in group if re.fullmatch(r"Core\d+", g)):
        core = group[name]
        if "Galaxies" not in core:
            continue
        table = core["Galaxies"]
        if not table.size:
            continue
        names = set(table.dtype.names)
        st = "Pop2StellarMass" if "Pop2StellarMass" in names else "StellarMass"
        if st == "StellarMass" and "SfrIII" in names:
            raise ValueError("Mini-halo catalogue must retain Pop2StellarMass")
        fields = ["GhostFlag", "CentralGal", "FOFMvir", st, "Sfr"]
        has_gross &= "GrossStellarMass" in names
        if "GrossStellarMass" in names:
            fields.append("GrossStellarMass")
        if mode in (1, 2):
            fields.extend(["IMFUV1500", "IMFUV1500Dust", "IMFXray"])
        elif phot_band is not None and {"Mags", "DustyMags"} <= names:
            fields.extend(["Mags", "DustyMags"])
        if not set(fields) <= names:
            raise ValueError(f"{table.name} missing {sorted(set(fields) - names)}")
        data = table.fields(fields)[:]
        nrows += data.size
        keep = data["GhostFlag"] == 0
        n_kept += np.count_nonzero(keep)
        if has_xray:
            # Meraxes deposits light from tracked ghosts during temporary halo
            # non-detections. Their FOF mass is undefined in the output.
            ghost_lx += nonnegative(data["IMFXray"][~keep], "IMFXray").sum()
            ghost_uv += nonnegative(data["IMFUV1500"][~keep], "IMFUV1500").sum()
            ghost_uv_dust += nonnegative(data["IMFUV1500Dust"][~keep], "IMFUV1500Dust").sum()
        if not np.any(keep):
            continue
        central = data["CentralGal"][keep]
        if np.any((central < 0) | (central >= data.size)):
            raise ValueError(f"Invalid rank-local CentralGal in {table.name}")
        hosts = np.unique(central)
        if np.any(data["CentralGal"][hosts] != hosts) or np.any(data["GhostFlag"][hosts] != 0):
            raise ValueError(f"Invalid FOF central pointer in {table.name}")
        member_mh = data["FOFMvir"][central].astype(float) * mass_unit
        if not np.all(np.isfinite(member_mh) & (member_mh > 0)):
            raise ValueError("FOFMvir is missing or nonpositive")
        mh = data["FOFMvir"][hosts].astype(float) * mass_unit
        logmh = np.log10(mh)
        sel = np.abs(logmh - target) <= half_width
        n_hosts += int(sel.sum())
        sums[0] += logmh[sel].sum()
        massbin = np.searchsorted(HOST_EDGES, np.log10(member_mh), side="right")
        sfr = nonnegative(data["Sfr"][keep], "Sfr")
        host_sfr += np.bincount(massbin, weights=sfr, minlength=host_sfr.size)
        channels = [(1, nonnegative(data[st][keep], st) * mass_unit), (3, sfr)]
        if "GrossStellarMass" in names:
            channels.append((2, nonnegative(data["GrossStellarMass"][keep], "GrossStellarMass") * mass_unit))
        for i, value in channels:
            host_total = np.bincount(central, weights=value, minlength=data.size)[hosts]
            sums[i] += (host_total[sel] / (baryons * mh[sel])).sum()
        if mode in (1, 2):
            uv = nonnegative(data["IMFUV1500"][keep], "IMFUV1500")
            atten = nonnegative(data["IMFUV1500Dust"][keep], "IMFUV1500Dust")
            lx = nonnegative(data["IMFXray"][keep], "IMFXray")
            host_xray += np.bincount(massbin, weights=lx, minlength=host_xray.size)
            has_uv = has_xray = True
        elif "Mags" in fields:
            mint = data["Mags"][keep, phot_band]
            matt = data["DustyMags"][keep, phot_band]
            # Sentinel for unscheduled photometry is 999.999. Zero-flux galaxies have +inf.
            if np.all(mint >= 999.) and np.all(np.isfinite(mint)):
                continue
            if np.any(np.isnan(mint) | np.isnan(matt) | np.isneginf(mint) | np.isneginf(matt)):
                raise ValueError("Invalid catalogue UV magnitudes")
            uv = 10. ** (0.4 * (AB_ZERO - mint.astype(float)))
            atten = 10. ** (0.4 * (AB_ZERO - matt.astype(float)))
            has_uv = True
        else:
            continue
        mags = AB_ZERO - 2.5 * np.log10(atten[atten > 0])
        nmag += np.histogram(mags, bins=edges)[0]
        if has_xray:
            # A dark HMXB population remains in uv_counts. Scatter is conditional
            # on positive escaping luminosity. Centre the moments for precision.
            positive_x = lx[atten > 0] > 0
            logx = np.log10(lx[atten > 0][positive_x]) - 40.
            mag_x = mags[positive_x]
            n_xray += np.histogram(mag_x, bins=edges)[0]
            logx_sum += np.histogram(mag_x, bins=edges, weights=logx)[0]
            logx2_sum += np.histogram(mag_x, bins=edges, weights=logx ** 2)[0]
        intrinsic_luv += uv.sum()
        dusty_luv += atten.sum()
        host_luv += np.bincount(massbin, weights=uv, minlength=host_luv.size)
    if nrows != int(scalar(group.attrs, "NGalaxies")):
        raise ValueError(f"{group.name}: total rank rows do not match master NGalaxies")
    x_at_uv = None
    if has_xray:
        mu = logx_sum / np.maximum(n_xray, 1)
        std = np.sqrt(np.maximum(logx2_sum / np.maximum(n_xray, 1) - mu ** 2, 0.))
        x_at_uv = {
            "n_positive_x": n_xray.tolist(),
            "mean_log10_lx": [float(x + 40.) if n else None for x, n in zip(mu, n_xray)],
            "std_log10_lx_dex": [float(x) if n >= 2 else None for x, n in zip(std, n_xray)],
        }
    return {
        "xray_at_muv": x_at_uv,
        "ngal_non_ghost": int(n_kept), "n_sfe_hosts": n_hosts,
        "mean_log10_host_mass": sums[0] / n_hosts if n_hosts else None,
        "sfe": sums[1] / n_hosts if n_hosts else None,
        "sfe_formed": sums[2] / n_hosts if n_hosts and has_gross else None,
        "sfe_sfr_times_0p2_hubble_time": 0.2 * hubble_years(params, z) * sums[3] / n_hosts if n_hosts else None,
        "muv": (0.5 * (edges[:-1] + edges[1:])).tolist() if has_uv else [],
        "muv_edges": edges.tolist() if has_uv else [],
        "phi": (nmag / (np.diff(edges) * volume)).tolist() if has_uv else [],
        "uv_counts": nmag.tolist() if has_uv else [],
        "rho_uv_intrinsic": intrinsic_luv / volume if has_uv else None,
        "rho_uv_attenuated": dusty_luv / volume if has_uv else None,
        "epsilon_x_soft_escaping": host_xray.sum() / volume if has_xray else None,
        "epsilon_x_all_sources": (host_xray.sum() + ghost_lx) / volume if has_xray else None,
        "epsilon_x_unassigned_ghosts": ghost_lx / volume if has_xray else None,
        "rho_uv_intrinsic_all_sources": (intrinsic_luv + ghost_uv) / volume if has_xray else None,
        "rho_uv_attenuated_all_sources": (dusty_luv + ghost_uv_dust) / volume if has_xray else None,
        "x_to_uv_intrinsic_Hz": host_xray.sum() / intrinsic_luv if has_xray and intrinsic_luv > 0 else None,
        "host_emissivity": {"rho_uv_intrinsic": (host_luv / volume).tolist() if has_uv else None,
                            "epsilon_x_soft_escaping": (host_xray / volume).tolist() if has_xray else None,
                            "rho_sfr_popii": (host_sfr / volume).tolist()},
    }


def read_predictions(master, edges, target=10., half_width=0.1, ps_method="cube", workers=1, snapshots=None):
    with h5py.File(master, "r") as src:
        params = src["InputParams"].attrs
        mode = int(scalar(params, "Flag_IMF_transition")) if "Flag_IMF_transition" in params else 0
        if mode not in (0, 1, 2):
            raise ValueError(f"Unknown IMF transition mode {mode}")
        if "FlagInteractive" in params and int(scalar(params, "FlagInteractive")) == 2:
            raise ValueError("Per-galaxy catalogues are required; FlagInteractive=2 stores distributions only")
        if "VolumeFactor" in params and float(scalar(params, "VolumeFactor")) != 1.:
            raise ValueError("Co-spatial density/galaxy statistics require full-volume trees (VolumeFactor=1)")
        length = float(scalar(params, "BoxSize")) / float(scalar(params, "Hubble_h"))
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Invalid comoving box side")
        ncores = int(scalar(src.attrs, "NCores"))
        groups = {int(g[4:]): g for g in src if re.fullmatch(r"Snap\d+", g)}
        wanted = sorted(groups if snapshots is None else set(snapshots))
        if not wanted or not set(wanted) <= groups.keys():
            raise ValueError(f"Missing requested snapshots; available indices: {sorted(groups)}")
        rows = []
        for i in wanted:
            group = src[groups[i]]
            if {k for k in group if re.fullmatch(r"Core\d+", k)} != {f"Core{c}" for c in range(ncores)}:
                raise ValueError(f"{group.name}: rank groups disagree with NCores")
            z = float(scalar(group.attrs, "Redshift"))
            row = {"snapshot": i, "z": z}
            row.update(catalogues(group, params, edges, length, z, target, half_width, mode))
            row.update(brightness(group, length, params, ps_method, workers))
            rows.append(row)
        record_params = (
            "IMFRadiationTable", "IMFXrayEfficiency", "NuXrayThreshold", "NuXraySoftCut", "EscapeFracNorm",
            "SfEfficiency", "SfEfficiencyHighZSlope", "SfrBurstScatterDex",
            "Hubble_h", "BaryonFrac", "Flag_IncludeSpinTemp", "Flag_IncludePecVelsFor21cm", "ReionGridDim",
        )
        return {
            "log10_halo_mass_msun": target, "host_mass_half_width_dex": half_width,
            "sfe_definition": SFE_DEFINITION, "imf_transition_mode": mode, "box_side_cMpc": length,
            "input_parameters": {key: scalar(params, key) for key in record_params if key in params},
            "host_mass_edges_log10_msun": HOST_EDGES.tolist(),
            "host_emissivity_bins": "First bin below first edge; last bin at or above last edge. Integrated per bin.",
            "units": {"muv": "rest-frame attenuated M_AB at 1500 Angstrom", "phi": "cMpc^-3 mag^-1",
                      "k": "cMpc^-1", "delta2": "mK^2", "global_tb_mK": "mK",
                      "rho_uv_intrinsic": "erg s^-1 Hz^-1 cMpc^-3", "rho_uv_attenuated": "erg s^-1 Hz^-1 cMpc^-3",
                      "epsilon_x_soft_escaping": "erg s^-1 cMpc^-3", "rho_sfr_popii": "Msun yr^-1 cMpc^-3"},
            "snapshots": sorted(rows, key=lambda row: row["z"]),
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("master", type=Path, help="Meraxes master HDF5 with its external links intact")
    ap.add_argument("--output", type=Path, default=Path("predictions.json"))
    ap.add_argument("--snapshots", type=int, nargs="+", help="Output snapshot indices (default: all)")
    ap.add_argument("--log10-halo-mass", type=float, default=10., help="Pivot log10(M_FOF/Msun)")
    ap.add_argument("--host-half-width-dex", type=float, default=.1)
    ap.add_argument("--muv-min", type=float, default=-26.)
    ap.add_argument("--muv-max", type=float, default=-8.)
    ap.add_argument("--muv-width", type=float, default=.25)
    ap.add_argument("--ps", choices=("cube", "native"), default="cube",
                    help="Compute full-sphere band powers from delta_T or read native stored half-FFT estimator")
    ap.add_argument("--workers", type=int, default=1, help="CPU threads for the cube FFT")
    args = ap.parse_args()
    if not np.isfinite([args.muv_min, args.muv_max, args.muv_width, args.log10_halo_mass, args.host_half_width_dex]).all():
        ap.error("Mass and magnitude arguments must be finite")
    if args.muv_min >= args.muv_max or args.muv_width <= 0 or args.host_half_width_dex <= 0 or args.workers < 1:
        ap.error("Expected increasing magnitude limits, positive bin widths and at least one worker")
    nbins = (args.muv_max - args.muv_min) / args.muv_width
    if round(nbins) < 1 or not np.isclose(round(nbins), nbins, rtol=0, atol=1e-8):
        ap.error("Magnitude interval must contain an integer number of bins")
    edges = np.linspace(args.muv_min, args.muv_max, round(nbins) + 1)
    result = read_predictions(args.master, edges, args.log10_halo_mass, args.host_half_width_dex,
                              args.ps, args.workers, args.snapshots)
    if args.output.resolve() == args.master.resolve():
        ap.error("Choose an output path different from the input HDF5")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
            f.close()
            os.replace(tmp, args.output)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
