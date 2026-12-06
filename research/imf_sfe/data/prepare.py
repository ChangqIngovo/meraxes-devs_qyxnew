"""Prepare UVLF/21-cm data for a flat Meraxes cosmology. See OBSERVATIONS.md."""
import argparse
import csv
import hashlib
import json
import math
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.integrate import quad


HERE = Path(__file__).resolve().parent
ARCHIVE_HASH = "6f2d6a20423da845af45326af4f6e93ee6fa99bb0d0363bf35b53037f80827b8"
DONNAN = "Donnan et al. (2024), Table 2, https://arxiv.org/html/2403.03171v2#S4.T2"
BOUWENS = "Bouwens et al. (2021), Tables 4–5, https://arxiv.org/abs/2102.07775"
HERA = "HERA Collaboration (2023), Tables 3–4 and Eq. 11, https://arxiv.org/abs/2210.04912"
SURVEY = (0.7, 0.3)


def read_table(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def distance(z, h, omega_m):
    """Comoving line-of-sight distance in Mpc; flat, zero radiation."""
    return 2997.92458 / h * quad(lambda s: (omega_m * (1 + s)**3 + 1 - omega_m)**-0.5,
                                 0, z, epsabs=1e-10)[0]


def uv_blocks(jwst, cosmology):
    rows = read_table("donnan2024.csv" if jwst else "bouwens2021.csv")
    blocks = []
    for z, selected in groupby(rows, key=lambda row: float(row["z"])):
        rows_z = list(selected)
        shift = -5 * math.log10(distance(z, *cosmology) / distance(z, *SURVEY))
        if jwst:
            zlo, zhi = (float(rows_z[0][key]) for key in ("z_low", "z_high"))
            def vol(c):
                return distance(zhi, *c)**3 - distance(zlo, *c)**3
        else:
            # Only the selection-weighted mean z is used for the HST dropout sample.
            def vol(c):
                h, om = c
                return distance(z, h, om)**2 / (h * math.sqrt(om * (1 + z)**3 + 1 - om))
        scale = vol(SURVEY) / vol(cosmology) * 1e-6
        centre = np.array([float(r["MUV_AB"]) + shift for r in rows_z])
        half = np.array([float(r["width_mag"])/2 for r in rows_z])
        def phi_column(key):
            return [float(r[key + "_1e-6"]) * scale for r in rows_z]
        block = {"name": f"{'Donnan24' if jwst else 'Bouwens21'}_z{z:g}",
                 "source": DONNAN if jwst else BOUWENS, "observable": "uvlf",
                 "kind": "gaussian", "z": [z] * len(rows_z),
                 "x": centre.tolist(), "x_lo": (centre-half).tolist(),
                 "x_hi": (centre+half).tolist(), "y": phi_column("phi"),
                 "native_rest_wavelength_A": 1500 if jwst else 1600}
        if jwst:
            block.update(err_minus=phi_column("err_minus"), err_plus=phi_column("err_plus"),
                         survey_z_range=[zlo, zhi])
        else:
            block["sigma"] = phi_column("sigma")
        blocks.append(block)
    return blocks


def ps_blocks(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_HASH:
        raise ValueError("Archive does not match the documented HERA window release")
    blocks = []
    rows = read_table("hera2023.csv")
    with np.load(archive, allow_pickle=False) as data:
        for band, selected in groupby(rows, key=lambda row: int(row["band"])):
            rows_z = list(selected)
            field = rows_z[0]["field"]
            index = "ABCDE".index(field)
            idx = [int(row["window_row"]) for row in rows_z]
            key = f"band{band}"
            k = data[key][index, idx, 0]
            err = np.array([float(r["sigma_mK2"]) for r in rows_z])
            paper_k = np.array([float(r["k_h_Mpc"]) for r in rows_z])
            # Rounded published bin locations and errors identify the response rows.
            if not (np.allclose(k / 0.6727, paper_k, atol=0.012, rtol=0)
                    and np.allclose(np.sqrt(data[key][index, idx, 2]), err, atol=1, rtol=.002)):
                raise ValueError(f"Window alignment failed for {key}, field {field}")
            w = data["wf" + key][index, idx, :].copy()
            # Trim only numerically tiny wings and retain the response normalization.
            tiny = np.abs(w) < 1e-8
            discarded = np.sum(np.where(tiny, np.abs(w), 0), axis=1)
            w[tiny] = 0
            keep = np.any(w != 0, axis=0)
            z = float(next(v for v in data["z_bands"] if round(v) == band))
            blocks.append({"name": f"HERA23_z{band}_field{field}", "source": HERA,
                           "observable": "ps", "kind": "hera_foreground",
                           "z": [z] * len(k), "x": k.tolist(),
                           "y": [float(r["signed_Delta2_mK2"]) for r in rows_z],
                           "sigma": err.tolist(),
                           "window_k": data["kwf" + key][keep].tolist(),
                           "window": w[:, keep].tolist(),
                           "window_discarded_abs_row_weight": discarded.tolist()})
    return blocks


def ska_design(file):
    """Select published nonoverlapping frequency bands and finite AA4 sensitivity bins."""
    import yaml

    checksum = "7acf6160fbc35b5f254ae7609723e024e5dcb94462fe554704e507e4a4f34476"
    if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
        raise ValueError("SKA-Low AA4 sensitivity file hash differs from the cited release")
    data = yaml.safe_load(file.read_text())["data"]
    blocks = []
    for z, k_hmpc, sigma in zip(data["z"], data["k"], data["delta_squared"]):
        if z not in (7.8775, 9.1457, 10.8367, 16.755, 22.6733):
            continue
        k = np.asarray(k_hmpc) * 0.6774
        sigma = np.asarray(sigma, dtype=float)
        keep = np.isfinite(sigma) & (k >= 0.15) & (k <= 0.60)
        blocks.append({"name": f"SKA_AA4_1080h_z{z:g}",
                       "source": "Breitman et al. (2026), arXiv:2606.00219; EoRImaging/eor_limits AA4 deep 1080 h",
                       "observable": "ps", "kind": "gaussian", "z": [z] * int(keep.sum()),
                       "x": k[keep].tolist(), "sigma": sigma[keep].tolist()})
    return {"use": "Independent-bin Asimov forecast design, thermal noise plus fiducial sample variance; supply --forecast and --truth",
            "h_source": 0.6774, "k_units": "comoving Mpc^-1",
            "sigma_units": "mK^2 on dimensionless Delta^2",
            "covariance_model": "diagonal fixed at Breitman et al. mock cosmology and signal",
            "source_url": "https://github.com/EoRImaging/eor_limits/blob/60fd65156f7d2185a19734fd437374d612a15b92/src/eor_limits/sensitivities/Breitman2026_AA4_deep1080h.yaml",
            "source_sha256": checksum, "blocks": blocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hera-npz", required=True, type=Path)
    parser.add_argument("--ska-yaml", type=Path, help="Regenerate the optional AA4 forecast using PyYAML")
    parser.add_argument("--h", type=float, default=0.6751)
    parser.add_argument("--omega-m", type=float, default=0.3121)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if not (0 < args.h < 2 and 0 < args.omega_m < 1):
        parser.error("Expected positive h<2 and 0<Omega_m<1 in a flat cosmology")
    c = (args.h, args.omega_m)
    metadata = {"UV_cosmology": {"h": args.h, "Omega_m": args.omega_m, "Omega_k": 0},
                "uvlf_units": "comoving Mpc^-3 mag^-1; absolute AB mag",
                "ps_units": "Delta^2 in mK^2; k in comoving Mpc^-1"}
    args.out.mkdir(parents=True, exist_ok=True)
    if args.ska_yaml:
        (args.out / "ska_aa4_forecast.json").write_text(
            json.dumps(ska_design(args.ska_yaml), indent=2, allow_nan=False) + "\n")
    for file, blocks in (("observations.json", uv_blocks(True, c) + ps_blocks(args.hera_npz)),
                         ("hst.json", uv_blocks(False, c))):
        (args.out / file).write_text(json.dumps({**metadata, "blocks": blocks}, indent=2,
                                                allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
