"""Compute instantaneous Pop II stellar responses with the STScI Starburst99 v7.0.1 release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

import h5py
import numpy as np

from feedback import break_mass

URL = "https://massivestars.stsci.edu/starburst99/src/galaxy.tar.gz"
SHA256 = "2231a62a1a7a11d3d90cdeb2acce2d05a3bf54680348e1db0334c5a093b5e5b1"
METALLICITIES = np.array([0.0004, 0.004, 0.008, 0.020, 0.050])
FRACTIONS = np.sort(np.r_[np.linspace(0, 1, 9), 0.03125, 0.0625])
STELLAR_FIELDS = ("Lnu1500", "Qion", "Qlyman")
H_C = 6.62607015e-27 * 2.99792458e18  # h*c in erg Angstrom


def prepare(directory, compiler):
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "galaxy.tar.gz"
    if not archive.is_file():
        with urlopen(URL, timeout=180) as response, tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
            while block := response.read(2**20):
                out.write(block)
            downloaded = Path(out.name)
        downloaded.replace(archive)
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"Starburst99 source checksum mismatch in {archive}")
    source = directory / "source"
    source.mkdir(exist_ok=True)
    with tarfile.open(archive) as stream:
        stream.extractall(source, filter="data")
    # Modern GNU Fortran spells the legacy OPEN(NAME=...) specifier FILE=.
    code = (source / "galaxy.f").read_text()
    (source / "native.f").write_text(re.sub(r"([,(])name=", r"\1file=", code, flags=re.I))
    subprocess.run([*shlex.split(compiler), "-O2", "-std=legacy", "-fallow-argument-mismatch",
                    "-fno-range-check", "-fdec", "native.f", "-o", "sb99"], cwd=source, check=True)
    return source


def project(run):
    # Columns: age (yr), lambda (AA), total, stellar, nebular log10 L_lambda (erg/s/AA).
    values = np.loadtxt(run / "fort.92", skiprows=6, usecols=(0, 1, 3))
    wave = np.unique(values[:, 1])
    spectra = values.reshape((-1, len(wave), 3))
    if not np.all(spectra[:, :, 1] == wave) or not np.all(spectra[:, :, 0] == spectra[:, :1, 0]):
        raise ValueError("Unexpected Starburst99 spectrum ordering")
    l_lambda = 10.0**spectra[:, :, 2] / 1.e6  # 1e6 Msun instantaneous burst
    age = spectra[:, 0, 0] / 1.e6
    q = np.loadtxt(run / "fort.98", skiprows=7, usecols=(0, 1))
    if not np.array_equal(q[:, 0] / 1.e6, age):
        raise ValueError("Spectrum and ionizing-photon output ages differ")
    lnu = np.array([np.interp(1500., wave, row) for row in l_lambda]) * 1500.**2 / 2.99792458e18
    within = (wave > 912.) & (wave < 1216.)
    interval = np.r_[912., wave[within], 1216.]
    photons = np.array([np.interp(interval, wave, row) * interval / H_C for row in l_lambda])
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return age, (lnu, 10.0**q[:, 1] / 1.e6, integrate(photons, interval, axis=1))


def simulate(source, f, zindex, steps):
    with tempfile.TemporaryDirectory(dir=source.parent) as work:
        run = Path(work)
        for name in ("tracks", "lejeune", "auxil"):
            (run / name).symlink_to(source / name, target_is_directory=True)
        if f == 0. or f == 1.:
            slopes, bounds = [2.35 if f == 0. else 1.], [0.1, 100.]
        else:
            slopes, bounds = [2.35, 1.], [0.1, break_mass(f), 100.]
        template = (source / "output/standard.input1").read_text().splitlines()
        # The verified upstream Fortran reads fixed-format records by their position.
        settings = {1: "imf_sfe", 9: str(len(slopes)), 11: "".join(f"{v:12.7f}" for v in slopes),
                    13: "".join(f"{m:12.7f}" for m in bounds), 25: str(41+zindex),
                    29: "0.1", 31: "1", 35: str(steps), 37: "2500.", 44: "0.001", 46: "4",
                    53: "   3   0", 55: "".join(f"{1 if n in (1,7) else -1:3d}" for n in range(1,16))}
        for i, field in settings.items():
            template[i] = field
        (run / "fort.1").write_text("\n".join(template) + "\n")
        process = subprocess.run([source / "sb99"], cwd=run, capture_output=True, text=True)
        if process.returncode or not (run / "fort.98").is_file():
            raise RuntimeError(f"Starburst99 failed for f={f}, Z index={zindex}: {process.stderr} {process.stdout}")
        age, fields = project(run)
        if age[-1] < 2499 or np.any(np.diff(age) <= 0):
            raise ValueError(f"Incomplete Starburst99 burst for f={f}, Z index={zindex}")
        return age, fields


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--compiler", default="gfortran")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=144)
    args = ap.parse_args()
    if args.jobs < 1 or args.steps < 1:
        ap.error("steps and jobs must be positive")
    source = prepare(args.cache.resolve(), args.compiler)
    tasks = [(i, j) for i in range(len(FRACTIONS)) for j in range(len(METALLICITIES))]
    def run(job):
        i, j = job
        return simulate(source, FRACTIONS[i], j, args.steps)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run, tasks))
    age = results[0][0]
    with h5py.File(args.output, "w") as out:
        out.attrs["starburst99_source_sha256"] = SHA256
        out.attrs["stellar_source"] = "Starburst99 v7.0.1; Padova AGB tracks, Lejeune + Hillier WR atmospheres (IATMOS=4), full isochrone"
        out["age_myr"] = np.r_[0., age]
        out["f_massive"] = FRACTIONS
        out["metallicity"] = METALLICITIES
        for n, key in enumerate(STELLAR_FIELDS):
            rows = []
            for t, fields in results:
                if not np.array_equal(age, t) or not np.all(np.isfinite(fields[n])) or np.min(fields[n]) < 0:
                    raise ValueError(f"Invalid {key} in Starburst99 model grid")
                rows.append(np.r_[fields[n][0], fields[n]])
            values = np.array(rows).reshape(len(FRACTIONS), len(METALLICITIES), -1)
            out.create_dataset(key, data=values, compression="gzip", shuffle=True)


if __name__ == "__main__":
    main()
