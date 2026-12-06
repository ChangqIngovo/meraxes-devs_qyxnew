#!/usr/bin/env python3
"""Match the evolving model's attenuated 1500 Å luminosity density at L10 snapshot 48."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np


HERE = Path(__file__).resolve().parent
SNAP = 48
RHO = "rho_uv_attenuated"
MUV_EDGES = [-26, -18, -16, -14, -12, -10, -8]


def snap(product):
    return next(s for s in json.loads(product.read_text())["snapshots"] if s["snapshot"] == SNAP)


def run_model(pair, out, base, name, efficiency, table, mpi):
    dest = out / name
    dest.mkdir()
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    values = dict(line.split(" : ", 1) for line in (pair / base / "input.par").read_text().splitlines())
    with TemporaryDirectory(dir=dest) as native:
        env["TMPDIR"] = native
        values.update(SfEfficiency=format(efficiency, ".15g"), OutputSnapshots=str(SNAP),
                      IMFRadiationTable=str(table), OutputDir=native)
        par = dest / "input.par"
        par.write_text("".join(f"{k} : {v}\n" for k, v in values.items()))
        with (dest/"meraxes.log").open("w") as log:
            subprocess.run([*mpi, str(pair/"meraxes"), str(par)], check=True, env=env,
                           stdout=log, stderr=subprocess.STDOUT, cwd=dest)
        product = dest / "predictions.json"
        subprocess.run([sys.executable, str(HERE/"postprocess.py"), str(Path(native)/"meraxes.hdf5"),
                        "--output", str(product)], check=True)
    return snap(product)


def measure(name, efficiency, model, fixed):
    def counts(s):
        return np.histogram(s["muv"], bins=MUV_EDGES, weights=s["uv_counts"])[0].astype(int)
    a, b = counts(model), counts(fixed)
    idx = int(np.argmin(np.abs(np.asarray(model["k"])-.6)))
    return {"model": name, "sf_parameter": efficiency, "snapshot": SNAP, "z": model["z"],
            "uv_ratio_to_fixed": model[RHO]/fixed[RHO], "rho_uv_attenuated": model[RHO],
            "rho_uv_intrinsic": model["rho_uv_intrinsic"], "epsilon_x_assigned": model["epsilon_x_soft_escaping"],
            "epsilon_x_all": model["epsilon_x_all_sources"], "x_per_observed_uv_hz": model["epsilon_x_soft_escaping"]/model[RHO],
            "mean_tb_mK": model["global_tb_mK"], "k_cMpc_inv": model["k"][idx], "delta2_mK2": model["delta2"][idx],
            "tk_mean_K": model["tk_mean_K"], "ts_mean_K": model["ts_mean_K"], "xalpha_mean": model["xalpha_mean"],
            "xhi": model["xhi_volume"], "ngal_non_ghost": model["ngal_non_ghost"], "n_pivot_hosts": model["n_sfe_hosts"],
            "shape_total_variation": 0.5*np.abs(a/a.sum()-b/b.sum()).sum(),
            **{f"count_m{abs(x)}_m{abs(y)}": int(n) for x, y, n in zip(MUV_EDGES[:-1], MUV_EDGES[1:], a)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", type=Path, required=True, help="Completed run_l10_pair.py output")
    ap.add_argument("--output", type=Path, required=True, help="New directory for logs, predictions and summary")
    ap.add_argument("--ranks", type=int, choices=(1, 2), default=2, help="MPI ranks per truncated rerun")
    args = ap.parse_args()
    out, pair = args.output.resolve(), args.pair.resolve()
    out.mkdir(parents=True, exist_ok=False)
    table = pair/"ssp_fiducial.h5"
    provenance = json.loads((pair/"run_info.json").read_text())
    for path, key in [(pair/"meraxes", "binary_sha256"), (table, "ssp_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != provenance[key]:
            raise ValueError(f"{path}: SHA-256 differs from the original pair")
    mpi = provenance["mpi"]
    mpi[mpi.index("-np")+1] = str(args.ranks)
    original = snap(pair/"fixed/predictions.json")
    base_eff = float(dict(line.split(" : ", 1) for line in (pair/"fixed/input.par").read_text().splitlines())["SfEfficiency"])
    rows = [measure("fixed_reference", base_eff, original, original)]
    reference = run_model(pair, out, "fixed", "fixed_truncated", base_eff, table, mpi)
    rows.append(measure("fixed_truncated", base_eff, reference, original))
    if abs(reference[RHO]/original[RHO] - 1) >= .001:
        raise ValueError("Fixed truncated rerun changed the UV target by more than 0.1%")
    history = []

    def evaluate(efficiency):
        model = run_model(pair, out, "evolving", f"trial-{len(history):02}", efficiency, table, mpi)
        ratio = model[RHO]/original[RHO]
        history.append({"efficiency": efficiency, "uv_ratio": ratio})
        (out/"search.json").write_text(json.dumps(history, indent=2)+"\n")
        print(f"Evolving SfEfficiency {efficiency:.8g}: UV ratio {ratio:.7f}", flush=True)
        return model, math.log(ratio)

    hi = base_eff
    baseline, fhi = evaluate(hi)
    rows.append(measure("evolving_unmatched", hi, baseline, original))
    if fhi <= 0:
        raise ValueError("Expected the fiducial evolving IMF to overshoot the fixed-model UV target")
    for _ in range(8):
        lo = hi/3.
        model, flo = evaluate(lo)
        if flo <= 0:
            break
        hi, fhi = lo, flo
    else:
        raise ValueError("Unable to bracket the observed UV target")
    eff = lo
    for _ in range(24):
        if abs(model[RHO]/original[RHO]-1.) <= .009:
            break
        # Safeguard log-space false position against repeatedly selecting a single endpoint.
        fraction = np.clip(-flo/(fhi-flo), .15, .85)
        eff = math.exp(math.log(lo) + fraction*math.log(hi/lo))
        model, val = evaluate(eff)
        if val <= 0:
            lo, flo = eff, val
        else:
            hi, fhi = eff, val
    else:
        raise ValueError("A 1% integrated UV match was not resolved")
    rows.append(measure("evolving_matched", eff, model, original))
    print("Matched observables", json.dumps(rows[-1]), flush=True)
    alternate = out/"ssp_imf_independent_xrb.h5"
    subprocess.run([sys.executable, str(HERE/"ssp.py"), "--stellar-grid", str(table), "--output", str(alternate),
                    "--xrb-response", "constant"], check=True)
    with h5py.File(alternate) as independent, h5py.File(table) as fiducial:
        for field in fiducial:
            if field != "LX":
                np.testing.assert_array_equal(independent[field][:], fiducial[field][:])
        np.testing.assert_array_equal(independent["LX"][0], fiducial["LX"][0])
    alt = run_model(pair, out, "evolving", "imf_independent_xrb", eff, alternate, mpi)
    rows.append(measure("matched_parameter_imf_independent_xrb", eff, alt, original))
    with (out/"uv_matched_l10.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
