#!/usr/bin/env python3
"""Generate tiny deterministic merger trees and grids for an end-to-end smoke run.

This periodic input is synthetic; neither its mass function nor spatial modes
are calibrated to cosmology. Use it to exercise the Meraxes readers, IMF
branches and radiation pipeline, never to infer population-level quantities.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np


def write_inputs(out, table=None):
    repo_input = Path(__file__).resolve().parents[2] / "input"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sim = out / "synthetic"
    grids, trees = sim / "grids", sim / "trees"
    grids.mkdir(parents=True, exist_ok=True)
    trees.mkdir(exist_ok=True)
    # Uniform intervals in matter-era cosmic time in each segment. Include the
    # two SFE pivots exactly and start above the 30-redshift heating boundary.
    pivot = (1. + np.array([35., 15., 10., 8.])) ** -1.5
    a = np.r_[np.linspace(pivot[0], pivot[1], 17),
              np.linspace(pivot[1], pivot[2], 13)[1:], np.linspace(pivot[2], pivot[3], 9)[1:]] ** (2./3.)
    nh = 24
    idx = np.arange(nh)
    identifiers = idx + 1
    h = .6751
    side = 10.
    dim = 8
    base_masses = 10 ** np.linspace(8.8, 10.9, nh)
    positions = np.random.default_rng(957).uniform(.03, .97, (nh, 3)) * side / h
    smooth = np.indices((dim, dim, dim))
    wave = np.cos(2*np.pi*smooth[0]/dim) + .6*np.sin(2*np.pi*smooth[1]/dim)
    np.savetxt(sim / "a_list.txt", a, fmt="%.17g")
    with h5py.File(trees / "meraxes_augmented_stats.h5", "w") as f:
        f.attrs.update(n_snaps=len(a), n_halos_max=nh, n_fof_groups_max=nh)
        f["n_halos"] = f["n_fof_groups"] = np.full(len(a), nh, dtype="i4")
        forests = f.create_group("forests")
        forests.attrs["n_forests"] = nh
        forests["forest_ids"] = identifiers.astype("i8")
        forests["max_contemporaneous_halos"] = forests["max_contemporaneous_fof_groups"] = np.ones(nh, dtype="i4")
        for i in range(len(a)):
            f[f"snapshots/Snap{i:03d}"] = np.ones(nh, dtype="i4")
    with h5py.File(trees / "tree_new.hdf5", "w") as f:
        f.create_group("Header/Units").attrs["Mass_unit_to_solarmass"] = 1.
        for i, scale in enumerate(a):
            g = f.create_group(f"Snap_{i:03d}")
            g.attrs.update(NHalos=nh, scalefactor=scale)
            g["ID"] = (10**12*i + identifiers).astype("u8")
            g["Head"] = 10**12*min(i+1, len(a)-1) + identifiers
            g["ForestID"] = identifiers.astype("i8")
            g["hostHaloID"] = -np.ones(nh, dtype="i8")
            mass = base_masses * (scale * 16.)**2.2
            # Physical virial radius (Mpc), illustrative matter-era scaling.
            rho_crit = 2.775e11 * h**2 * (.3121/scale**3 + .6879)
            radius = (3 * mass / (4 * np.pi * 200 * rho_crit)) ** (1./3.)
            vel = np.sqrt(4.30091e-9 * mass / radius)
            g["Mass_tot"] = g["Mass_200crit"] = mass.astype("f4")
            g["R_200crit"] = radius.astype("f4")
            g["Vmax"] = vel.astype("f4")
            g["AngMom"] = (.035 * np.sqrt(2.) * radius * vel).astype("f4")
            g["npart"] = np.maximum(1, np.round(mass*h/(6.4536e-05*1e10))).astype("u8")
            for j, axis in enumerate("XYZ"):
                g[axis+"c"] = (positions[:, j] * scale).astype("f4")
                g["V"+axis+"c"] = np.zeros(nh, dtype="f4")
            with h5py.File(grids / f"snap_{i:04d}.hdf5", "w") as grid:
                grid.create_group("Header").attrs["BoxSize"] = np.full(3, side/h)
                gg = grid.create_group("PartType1/Grids")
                mean = 134217728 * 6.4536e-05 / ((side/h)**3*h)
                gg["Density"] = (mean * (1. + .12*scale/a[-1]*wave)).astype("f4")
                for j, axis in enumerate("xyz"):
                    gg["V"+axis] = (5*np.sin(2*np.pi*smooth[j]/dim)).astype("f4")
    for name, mode in [("legacy", 0), ("fixed", 2), ("evolving", 1), ("xray_off", 1)]:
        if mode and table is None:
            continue
        outdir = out / name
        outdir.mkdir(exist_ok=True)
        params = {
            "FileNameGalaxies": "meraxes", "DefaultsFile": repo_input/"params/defaults.par",
            "SimParamsFile": repo_input/"params/simulations/Genesis_L10_N512.par",
            "SimulationDir": sim, "OutputDir": outdir, "OutputSnapshots": "0, 8, 15, 16, 17, 24, 27, 28, 29, 36",
            "CoolingFuncsDir": repo_input/"cooling_functions", "PhotometricTablesDir": repo_input/"photometric_tables",
            "StellarFeedbackDir": repo_input/"stellar_feedback_tables/Salpeter",
            "TablesForXHeatingDir": repo_input/"21cmFAST-tables", "RecombinationDir": str(repo_input)+"/",
            "ReionGridDim": dim, "FlagIgnoreProgIndex": 1, "Flag_IncludeSpinTemp": 1,
            "Flag_Compute21cmBrightTemp": 1, "Flag_ComputePS": 1, "Flag_PatchyReion": 1,
            # Keep this overdense toy sample partially neutral so both heating spectra can be measured.
            "EscapeFracNorm": .0002, "Flag_OutputGrids": 1, "Flag_IncludeAGNXray": 0, "Flag_IncludePecVelsFor21cm": 1,
        }
        if mode:
            params.update(Flag_IMF_transition=mode, IMFRadiationTable=table.resolve(), NuXrayThreshold=500.,
                          NuXraySoftCut=2000., Flag_IRA=0, Flag_UseXrayMetallicity=0, XrayScatterDex=0.,
                          EscapeFracScatterDex=0., IMFXrayEfficiency=0. if name == "xray_off" else 1.)
        (out / (name + ".par")).write_text("".join(f"{k} : {v}\n" for k, v in params.items()))


def run_smoke(directory, executable):
    """Run and verify the full physics and catalogue-to-heating conversion."""
    post = Path(__file__).with_name("postprocess.py")
    directory = directory.resolve()
    verified = {}
    rows = {}
    for name in ("fixed", "evolving", "xray_off"):
        output = directory / name
        product = output / "predictions.json"
        with (directory / (name + ".log")).open("w") as log:
            subprocess.run([str(executable.resolve()), str(directory / (name + ".par"))],
                           cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
        master = output / "meraxes.hdf5"
        subprocess.run([sys.executable, str(post), str(master), "--output", str(product)], check=True)
        pred = json.loads(product.read_text())
        series = {v["snapshot"]: v for v in pred["snapshots"]}
        if len(series) != 10 or pred["imf_transition_mode"] != (2 if name == "fixed" else 1):
            raise ValueError(f"{name}: missing snapshots or wrong mode")
        with h5py.File(master, "r") as f:
            cm_per_mpc = float(np.asarray(f["InputParams"].attrs["UnitLength_in_cm"]).item())
            for i, v in series.items():
                c_emissivity = f["XrayEmissivity_HMXB"][i] * cm_per_mpc**3
                np.testing.assert_allclose(c_emissivity, v["epsilon_x_all_sources"], rtol=1e-4, atol=0)
        row = series[16]
        if not (row["rho_uv_attenuated"] > 0 and row["sfe"] > 0 and 0 < row["xhi_volume"] < 1):
            raise ValueError(f"{name}: expected a luminous population in partially neutral gas at z=15")
        rows[name] = (series[0], row)
        verified[name] = {k: row[k] for k in ("z", "sfe", "rho_uv_attenuated", "epsilon_x_soft_escaping",
                                                "xhi_volume", "tk_mean_K", "global_tb_mK", "k", "delta2")}
    first, fixed = rows["fixed"]
    _, evolving = rows["evolving"]
    _, off = rows["xray_off"]
    # Shared initial conditions, before any luminous cohort forms.
    for initial, _ in rows.values():
        np.testing.assert_allclose(initial["delta2"], first["delta2"])
    if off["epsilon_x_soft_escaping"] != 0 or not evolving["tk_mean_K"] > off["tk_mean_K"]:
        raise ValueError("HMXB ablation did not remove its energy or reduce the gas temperature")
    for key in ("sfe", "rho_uv_attenuated", "epsilon_x_soft_escaping", "global_tb_mK", "delta2"):
        if np.allclose(fixed[key], evolving[key], atol=0, rtol=1e-5):
            raise ValueError(f"Fixed and evolving fixtures are indistinguishable in {key}")
    (directory / "smoke_summary.json").write_text(json.dumps({
        "kind": "synthetic integration test; arbitrary halo population and escape fraction",
        "snapshot_16": verified
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--ssp", type=Path, help="Write matched IMF parameter files for this radiation table")
    ap.add_argument("--meraxes", type=Path, help="Run the matched models and HMXB-free control with this executable")
    args = ap.parse_args()
    if args.meraxes and args.ssp is None:
        ap.error("--meraxes requires --ssp")
    write_inputs(args.directory, args.ssp)
    if args.meraxes:
        run_smoke(args.directory, args.meraxes)
