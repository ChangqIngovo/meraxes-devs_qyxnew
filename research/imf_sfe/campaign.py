"""Prepare matched Pop II IMF runs from an existing Meraxes simulation configuration."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import h5py
import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = ROOT / "input"
DEFAULTS = INPUT / "params/defaults.par"
TABLE = HERE / "data/ssp_fiducial.h5"

# Common priors in both families. The efficiency and luminosity factors
# are sampled in log10; the high-z slope, burst scatter and cutoff are linear.
AXES = {
    "sfe": ("SfEfficiency", "log", .02, .5),
    "sfe_evolution": ("SfEfficiencyHighZSlope", "linear", -3., 9.),
    "burstiness": ("SfrBurstScatterDex", "linear", 0., .7),
    "f_x": ("IMFXrayEfficiency", "log", .1, 10.),
    "absorption": ("NuXrayThreshold", "linear", 200., 1500.),
    "f_esc": ("EscapeFracNorm", "log", .03, .6),
}


def read_par(path):
    values = {}
    for line in path.read_text().splitlines():
        line = line.partition("#")[0].strip()
        if line:
            key, sep, value = line.partition(":")
            if not sep or not re.fullmatch(r"\w+", key.strip()):
                raise ValueError(f"Expected flat Meraxes parameters at {path}: {line}")
            values.setdefault(key.strip(), value.strip().replace("@INPUT_FILE_DIR@", str(INPUT)))
    return values


def baseline(path):
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as handle:
            values = {}
            for key, raw in handle["InputParams"].attrs.items():
                value = np.asarray(raw).reshape(-1)
                if value.size != 1:
                    continue
                value = value.item()
                values[key] = value.decode().rstrip("\0") if isinstance(value, bytes) else str(value)
    else:
        values = read_par(path)
        for name in ("SimParamsFile", "DefaultsFile"):
            if values.get(name):
                other = Path(values[name])
                if not other.is_absolute():
                    other = path.parent / other
                for key, value in read_par(other).items():
                    values.setdefault(key, value)
    known = set(re.findall(r'(?:strncpy|strcpy)\(params_tag\[n_param\],\s*"([^"]+)"', (ROOT / "src/core/read_params.c").read_text()))
    values = {k: v for k, v in values.items() if k in known and str(v).strip()}
    if not {"BoxSize", "SimulationDir", "Hubble_h", "TreesID"} <= values.keys():
        raise ValueError("Expected an effective baseline with tree directory/format, BoxSize and Hubble_h")
    if values.get("ForestIDFile"):
        raise ValueError("21-cm heating requires the full tree volume; baseline specifies ForestIDFile")
    values.pop("SimParamsFile", None)
    # All effective baseline physics values have already been merged. Use tables
    # from the source checkout unless the table is a simulation-specific input.
    values.update(DefaultsFile=str(DEFAULTS), FileNameGalaxies="meraxes",
                  PhotometricTablesDir=str(INPUT / "photometric_tables"),
                  CoolingFuncsDir=str(INPUT / "cooling_functions"),
                  StellarFeedbackDir=str(INPUT / "stellar_feedback_tables/Salpeter"),
                  TablesForXHeatingDir=str(INPUT / "21cmFAST-tables"), RecombinationDir=str(INPUT) + "/")
    return values


def snapshot_range(simdir, zlo, zhi):
    a = np.atleast_1d(np.loadtxt(simdir / "a_list.txt"))
    if a.ndim != 1 or a.size < 2 or not np.all(np.isfinite(a) & (a > 0)) or np.any(np.diff(a) <= 0):
        raise ValueError("a_list must contain positive increasing scale factors")
    z = 1. / a - 1.
    if not z[-1] <= zlo < zhi <= z[0]:
        raise ValueError(f"Requested z={zlo:g}–{zhi:g}; simulation covers {z[-1]:g}–{z[0]:g}")
    start = int(np.flatnonzero(z >= zhi)[-1])
    last = int(np.flatnonzero(z <= zlo)[0])
    return f"{start}:{last + 1}"


def digest(path):
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(block)
    return hashed.hexdigest()


def prior_design(n, seed, ranges):
    if n < 1 or n & (n - 1):
        raise ValueError("--draws must be a positive power of two for a nested Sobol design")
    unit = qmc.Sobol(len(AXES), scramble=True, seed=seed).random_base2(int(math.log2(n)))
    draws = []
    for point in unit:
        row = {}
        for u, (name, (_, scale, low, high)) in zip(point, AXES.items()):
            low, high = ranges.get(name, (low, high))
            if not np.isfinite([low, high]).all() or high < low or (scale == "log" and low <= 0):
                raise ValueError(f"Invalid limits for {name}")
            val = 10 ** ((1 - u) * np.log10(low) + u * np.log10(high)) if scale == "log" else (1 - u) * low + u * high
            row[name] = float(val)
        draws.append(row)
    return draws


def prepare(args):
    out = args.output.resolve()
    ssps = [path.resolve() for path in (args.ssp or [TABLE])]
    if len({p.stem for p in ssps}) != len(ssps):
        raise ValueError("SSP table names must identify distinct response models")
    for table in ssps:
        if not h5py.is_hdf5(table):
            raise ValueError(f"Missing SSP HDF5: {table}")
    values = baseline(args.baseline.resolve())
    simdir = (args.simulation_dir or Path(values["SimulationDir"])).resolve()
    snap_range = snapshot_range(simdir, *args.z_range)
    defaults = read_par(DEFAULTS)
    # Keep the parameter file short and let Meraxes resolve all values equal
    # to the current defaults. This also respects its fixed-size input parser.
    values = {k: v for k, v in values.items() if str(v) != defaults.get(k)}
    values.update(SimulationDir=str(simdir), OutputSnapshots=snap_range, ReionGridDim=args.grid_dim,
                  RandomSeed=args.galaxy_seed, FlagMCMC=0, Flag_PatchyReion=1,
                  Flag_ReionizationModifier=1, Flag_IRA=0, Flag_IncludeSpinTemp=1, Flag_Compute21cmBrightTemp=1,
                  Flag_ComputePS=1, Flag_OutputGrids=1, Flag_OutputGridsPostReion=1,
                  Flag_ConstructLightcone=0, Flag_UseXrayMetallicity=0, NuXraySoftCut=2000,
                  Flag_IncludeAGNXray=0, XrayScatterDex=0, EscapeFracScatterDex=0,
                  Flag_RemoveSFRScatter=0, Flag_SourceRecalibration=0)
    if args.grid_dim < 4:
        raise ValueError("--grid-dim must be at least 4")
    ranges = json.loads(args.ranges.read_text()) if args.ranges else {}
    if not ranges.keys() <= AXES.keys():
        raise ValueError("Unknown axis in ranges")
    rows = []
    plans = {}
    for i, point in enumerate(prior_design(args.draws, args.design_seed, ranges)):
        for table in ssps:
            family_parameters = {**point, "ssp_response": table.stem}
            for family, mode in (("fixed", 2), ("evolving", 1)):
                run = f"{family}-{i:05d}-{table.stem}"
                folder = out / run
                params = {**values, **{AXES[k][0]: f"{v:.16g}" for k, v in point.items()},
                          "Flag_IMF_transition": mode, "IMFRadiationTable": str(table), "OutputDir": str(folder / "output")}
                if any(len(str(v).encode()) >= 255 or any(c in str(v) for c in ("#", "\n", "\r")) for v in params.values()):
                    raise ValueError("Parameter too long or contains reserved characters")
                plans[folder / "input.par"] = "".join(f"{k} : {v}\n" for k, v in params.items())
                rows.append({"id": run, "parameters": family_parameters, "family": family,
                             "prediction": f"{run}/predictions.json", "prior_mass": 1 / (len(ssps) * args.draws)})
    manifest = {"models": rows, "nuisance_parameters": [*AXES, "ssp_response"], "design_seed": args.design_seed,
                "galaxy_seed": args.galaxy_seed, "grid_dim": args.grid_dim, "output_snapshots": snap_range,
                "parameters": {k: [v[1], *ranges.get(k, v[2:])] for k, v in AXES.items()},
                "baseline": str(args.baseline.resolve()), "tables_sha256": {str(p): digest(p) for p in ssps},
                "commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()}
    plans[out / "grid.json"] = json.dumps(manifest, indent=2) + "\n"
    for path, data in plans.items():
        if path.exists() and path.read_text() != data:
            raise ValueError(f"Existing campaign differs at {path}; select a new output directory")
    for path, data in plans.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(data)
    print(f"{len(rows)} runs prepared at {out}. Redshift range {args.z_range}, snapshot slice {snap_range}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Master meraxes.hdf5 or resolved input.par")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulation-dir", type=Path, help="Override tree directory when moving a baseline")
    parser.add_argument("--draws", type=int, default=1, help="Sobol points per IMF and SSP (one is a pilot)")
    parser.add_argument("--grid-dim", type=int, default=512)
    parser.add_argument("--z-range", type=float, nargs=2, default=[5.9, 25.], metavar=("LOW", "HIGH"))
    parser.add_argument("--ssp", type=Path, nargs="+", help="One table per alternative binary response")
    parser.add_argument("--design-seed", type=int, default=463)
    parser.add_argument("--galaxy-seed", type=int, default=1809)
    parser.add_argument("--ranges", type=Path, help="JSON mapping prior names to [min,max], equal values fix an axis")
    args = parser.parse_args()
    try:
        prepare(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
