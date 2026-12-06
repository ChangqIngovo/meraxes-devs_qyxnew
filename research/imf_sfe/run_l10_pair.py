#!/usr/bin/env python3
"""Run the paired fiducial IMF models on the public Genesis L10_N512 trees."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter

import h5py
import numpy as np


HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    table = HERE / "data/ssp_fiducial.h5"
    data = HERE.parents[1] / "input"
    sim = args.simulation.resolve()
    if not (sim / "a_list.txt").exists() or len(np.loadtxt(sim / "a_list.txt")) != 76:
        raise ValueError("Expected the public L10_N512 simulation directory containing 76 snapshots")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    binary = out / "meraxes"
    ssp = out / "ssp_fiducial.h5"
    shutil.copy2(args.meraxes, binary)
    shutil.copyfile(table, ssp)
    for source in [data / "params/defaults.par", data / "params/simulations/Genesis_L10_N512.par"]:
        shutil.copyfile(source, out / source.name)
    common = {
        "DefaultsFile": out / "defaults.par", "SimParamsFile": out / "Genesis_L10_N512.par",
        "FileNameGalaxies": "meraxes", "SimulationDir": sim, "OutputSnapshots": "14:76",
        "PhotometricTablesDir": data/"photometric_tables", "CoolingFuncsDir": data/"cooling_functions",
        "StellarFeedbackDir": data/"stellar_feedback_tables/Salpeter", "RecombinationDir": str(data)+"/",
        "TablesForXHeatingDir": data/"21cmFAST-tables", "RandomSeed": 1809,
        "Flag_IncludeRecombinations": 1, "ReionUVBFlag": 2, "Flag_FescCGMSuppression": 2,
        "FlagMCMC": 0, "Flag_PatchyReion": 1, "Flag_ReionizationModifier": 1, "Flag_IRA": 0,
        "Flag_IncludeSpinTemp": 1, "Flag_Compute21cmBrightTemp": 1, "Flag_ComputePS": 1,
        "Flag_OutputGrids": 1, "Flag_OutputGridsPostReion": 1, "Flag_ConstructLightcone": 0,
        "Flag_UseXrayMetallicity": 0, "Flag_IncludeAGNXray": 0, "XrayScatterDex": 0,
        "EscapeFracScatterDex": 0, "Flag_RemoveSFRScatter": 0, "Flag_SourceRecalibration": 0,
        "SfEfficiency": .15, "SfEfficiencyHighZSlope": 0, "SfrBurstScatterDex": 0,
        "IMFXrayEfficiency": 1., "NuXrayThreshold": 500., "NuXraySoftCut": 2000.,
        "EscapeFracNorm": .15, "IMFRadiationTable": ssp,
    }
    mpi = ["mpirun", "-np", "2"]
    if args.loopback_tcp:
        mpi += ["--bind-to", "none", "--oversubscribe", "--mca", "pml", "ob1",
                "--mca", "btl", "tcp,self", "--mca", "btl_tcp_if_include", "lo"]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    run_info = {"binary_sha256": digest(binary), "ssp_sha256": digest(ssp),
                "ranks": 2, "threads_per_rank": 1, "mpi": mpi, "runs": {}}
    rows = []
    for family, mode in (("fixed", 2), ("evolving", 1)):
        run_dir = out / family
        run_dir.mkdir()
        params = dict(common, OutputDir=run_dir, Flag_IMF_transition=mode)
        par = run_dir / "input.par"
        par.write_text("".join(f"{k} : {v}\n" for k, v in params.items()))
        start = perf_counter()
        log_path = run_dir / "meraxes.log"
        with log_path.open("w") as log:
            subprocess.run([*mpi, str(binary), str(par)], stdout=log, stderr=subprocess.STDOUT,
                           check=True, env=env, cwd=run_dir)
        sim_seconds = perf_counter() - start
        master = run_dir / "meraxes.hdf5"
        product = run_dir / "predictions.json"
        start = perf_counter()
        subprocess.run([sys.executable, str(HERE / "postprocess.py"), str(master),
                        "--output", str(product)], check=True, env=env)
        reduce_seconds = perf_counter() - start
        result = json.loads(product.read_text())
        snaps = result["snapshots"]
        if {s["snapshot"] for s in snaps} != set(range(14, 76)) or result["imf_transition_mode"] != mode:
            raise ValueError(f"{family}: incomplete or incorrect simulation output")
        rss = re.findall(r"max rank RSS = ([\d.]+) GB, total RSS \(sum over ranks\) = ([\d.]+) GB", log_path.read_text())
        with h5py.File(master) as f:
            if np.array(f.attrs["NCores"]).item() != 2:
                raise ValueError(f"{family}: expected two MPI ranks")
            cm_per_mpc = np.asarray(f["InputParams"].attrs["UnitLength_in_cm"]).item()
            native_x = f["XrayEmissivity_HMXB"][:] * cm_per_mpc**3
        for s in snaps:
            np.testing.assert_allclose(s["epsilon_x_all_sources"], native_x[s["snapshot"]], rtol=1e-4, atol=0)
        for z in (20., 15., 10.):
            s = min(snaps, key=lambda x: abs(x["z"]-z))
            kidx = int(np.argmin(np.abs(np.asarray(s["k"])-.6)))
            rows.append({"family": family, "snapshot": s["snapshot"], "z": s["z"], "k_cMpc_inv": s["k"][kidx],
                         "global_tb_mK": s["global_tb_mK"], "delta2_mK2": s["delta2"][kidx],
                         "xhi_volume": s["xhi_volume"], "epsilon_x_erg_s_cMpc3": s["epsilon_x_all_sources"],
                         "rho_uv_dust_erg_s_Hz_cMpc3": s["rho_uv_attenuated"], "ngal": s["ngal_non_ghost"],
                         "n_pivot_hosts": s["n_sfe_hosts"], "sfe": s["sfe"]})
        run_info["runs"][family] = {
            "simulation_seconds": sim_seconds, "postprocess_seconds": reduce_seconds, "saved_snapshots": len(snaps),
            "max_rank_rss_GB": max(float(a) for a, b in rss),
            "max_summed_rank_rss_GB": max(float(b) for a, b in rss),
        }
        print(f"{family} verified {len(snaps)} outputs in {sim_seconds:.1f} + {reduce_seconds:.1f} seconds", flush=True)
    with (out / "l10_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--simulation", type=Path, required=True, help="Extracted L10_N512 data directory")
    ap.add_argument("--meraxes", type=Path, required=True, help="Built CPU executable")
    ap.add_argument("--output", type=Path, required=True, help="New output directory for the pair")
    ap.add_argument("--loopback-tcp", action="store_true", help="Use OpenMPI TCP transport within a single host")
    run(ap.parse_args())
