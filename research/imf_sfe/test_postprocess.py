"""Observable-level regressions for the MPI catalogue and dimensional 21-cm estimator."""
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest

import postprocess as pp


def make_output(directory, mode=1):
    """Two MPI ranks reuse local central index 0, one satellite and one ghost."""
    master = directory / "meraxes.h5"
    base = [("CentralGal", "i4"), ("GhostFlag", "i4"), ("FOFMvir", "f4"),
            ("Pop2StellarMass", "f4"), ("StellarMass", "f4"), ("GrossStellarMass", "f4"),
            ("Sfr", "f4"), ("SfrIII", "f4")]
    fields = ([("IMFUV1500", "f8"), ("IMFUV1500Dust", "f8"), ("IMFXray", "f8")] if mode
              else [("Mags", "f4", (2,)), ("DustyMags", "f4", (2,))])
    uv = 10 ** ((pp.AB_ZERO + 19.25) / 2.5)
    with h5py.File(master, "w") as f:
        f.attrs["NCores"] = [2]
        params = f.create_group("InputParams")
        params.attrs.update(Flag_IMF_transition=mode, Hubble_h=.5, BaryonFrac=.2, BoxSize=5.,
                            UnitMass_in_g=1.989e43, Flag_IncludeSpinTemp=1, OmegaM=.3, OmegaLambda=.7)
        if not mode:
            params.attrs.update(RestBands="1450,1550", BetaBands="1200,1300")
        group = f.create_group("Snap010")
        group.attrs.update(NGalaxies=4, Redshift=15.)
        empty = f.create_group("Snap012")
        empty.attrs.update(NGalaxies=0, Redshift=10.)
        for i in (0, 1):
            counts = [3, 1]
            data = np.zeros(counts[i], dtype=base + fields)
            data["FOFMvir"] = .5
            data["StellarMass"] = .5  # Includes Pop III, which must be excluded.
            data["Pop2StellarMass"] = [.002, .003, .9] if i == 0 else [.015]
            data["GrossStellarMass"] = 2. * data["Pop2StellarMass"]
            data["Sfr"] = 1.
            data["SfrIII"] = 30.
            if i == 0:
                data["CentralGal"][2] = -1
                data["GhostFlag"][2] = 1
            if mode:
                data["IMFUV1500"] = 2. * uv
                data["IMFUV1500Dust"] = uv
                data["IMFXray"] = [1e39, 0., 1e45] if i == 0 else [1e41]
            else:
                data["Mags"] = [-25., -19.75]
                data["DustyMags"] = [-24., -19.25]
            fname = f"rank{i}.h5"
            with h5py.File(directory / fname, "w") as rank:
                rank.create_dataset("Snap010/Galaxies", data=data)
            group.create_group(f"Core{i}")["Galaxies"] = h5py.ExternalLink(fname, "/Snap010/Galaxies")
            empty.create_group(f"Core{i}")
        grid = group.create_group("Grids")
        grid.create_dataset("delta_T", data=np.full((8, 8, 8), -20., dtype="f4"))
    return master


@pytest.mark.parametrize("n", [7, 8])
@pytest.mark.parametrize("axis", [0, 2])
def test_dimensionful_fft_and_exact_full_sphere(n, axis):
    length = 100.
    kf = 2 * np.pi / length
    coord = np.indices((n, n, n))[axis]
    cube = np.cos(2 * np.pi * coord / n)
    for offset in (0., -32.):
        d = pp.bandpowers(cube + offset, length)
        assert d["global_tb_mK"] == pytest.approx(offset, abs=2e-6)
        assert d["k"][0] == pytest.approx(kf)
        assert d["n_modes"][0] == 6
        # Unit cosine: conjugate amplitudes 1/2, six available modes.
        assert d["delta2"][0] == pytest.approx(kf**3 * length**3 / (2*np.pi**2*12), rel=2e-6)
        assert max(d["delta2"][1:]) < 1e-10
        kindex = np.fft.fftfreq(n) * n
        q = np.stack(np.meshgrid(kindex, kindex, kindex))
        q2 = np.sum(q ** 2, axis=0)
        assert sum(d["n_modes"]) == np.count_nonzero((q2 > 0) & (q2 <= (n/2.)**2))


def test_end_to_end_external_ranks(tmp_path):
    master = make_output(tmp_path)
    out = tmp_path / "product.json"
    subprocess.run([sys.executable, str(Path(pp.__file__)), str(master), "--output", str(out),
                    "--muv-min", "-21", "--muv-max", "-18", "--muv-width", ".5"], check=True)
    d = json.loads(out.read_text())
    empty, s = d["snapshots"]
    assert d["box_side_cMpc"] == 10.
    assert empty["sfe"] is None and empty["k"] == []
    assert empty["phi"] == [0.] * 6
    assert s["ngal_non_ghost"] == 3
    assert s["n_sfe_hosts"] == 2
    assert s["sfe"] == pytest.approx(.1)  # halo ratios 0.05, 0.15
    assert s["sfe_formed"] == pytest.approx(.2)
    assert s["sfe_sfr_times_0p2_hubble_time"] > 0
    assert s["uv_counts"] == [0, 0, 0, 3, 0, 0]
    assert sum(s["phi"]) == pytest.approx(3 / (10. ** 3 * .5))
    assert s["rho_uv_intrinsic"] / s["rho_uv_attenuated"] == pytest.approx(2.)
    assert s["epsilon_x_soft_escaping"] == pytest.approx(1.01e41 / 1000.)
    assert s["epsilon_x_all_sources"] == pytest.approx((1e45 + 1.01e41)/1000.)
    assert s["epsilon_x_unassigned_ghosts"] == pytest.approx(1e45/1000.)
    assert s["rho_uv_intrinsic_all_sources"] == pytest.approx(s["rho_uv_intrinsic"]*4/3)
    assert sum(s["host_emissivity"]["rho_sfr_popii"]) == pytest.approx(3./1000.)
    assert sum(s["host_emissivity"]["rho_uv_intrinsic"]) == pytest.approx(s["rho_uv_intrinsic"])
    assert s["xray_at_muv"]["n_positive_x"][3] == 2
    assert s["xray_at_muv"]["mean_log10_lx"][3] == pytest.approx(40.)
    assert s["xray_at_muv"]["std_log10_lx_dex"][3] == pytest.approx(1.)
    assert s["global_tb_mK"] == -20 and max(s["delta2"]) == 0.


def test_legacy_photometry_and_missing_data(tmp_path):
    master = make_output(tmp_path, mode=0)
    edges = np.array([-25., -20., -19., -18.])
    row = pp.read_predictions(master, edges, snapshots=[10])["snapshots"][0]
    assert row["uv_counts"] == [0, 3, 0]
    assert row["epsilon_x_soft_escaping"] is None
    assert row["xray_at_muv"] is None
    with h5py.File(master, "r+") as f:
        f["InputParams"].attrs["RestBands"] = "1200,1300"
    assert pp.read_predictions(master, edges, snapshots=[10])["snapshots"][0]["muv"] == []
    (tmp_path / "rank0.h5").unlink()
    with pytest.raises((KeyError, OSError, ValueError)):
        pp.read_predictions(master, edges)
