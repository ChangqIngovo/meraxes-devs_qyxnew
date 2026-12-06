"""Calibration and unit tests of the locally generated production response table."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

from ssp import TABLE, UNITS, axes, progenitors


class ResponseTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).with_name("data") / "ssp_fiducial.h5"
        cls.source = h5py.File(cls.path, "r")

    @classmethod
    def tearDownClass(cls):
        cls.source.close()

    def test_populations_and_units(self):
        h = self.source
        f, z, age = axes(h)
        for key, unit in UNITS.items():
            self.assertEqual(h[key].attrs["unit"], unit)
            self.assertEqual(h[key].shape, (len(f), len(z), len(age)))
            self.assertTrue(np.all(np.isfinite(h[key][:])))
            self.assertGreaterEqual(h[key][:].min(), 0.)
        self.assertAlmostEqual(progenitors(1.), np.log(100./8.) / (100.-0.1))
        self.assertGreater(h["Lnu1500"][-1, 0, 0], h["Lnu1500"][0, 0, 0])
        for key in ("returned_mass_fraction", "returned_metal_fraction", "sn_energy_erg_per_msun"):
            self.assertTrue(np.all(h[key][:, :, 0] == 0.))
            self.assertTrue(np.all(np.diff(h[key][:], axis=2) >= 0.))
        self.assertTrue(np.all(h["returned_metal_fraction"][:] <= h["returned_mass_fraction"][:]))

    def test_integrated_empirical_calibration(self):
        h = self.source
        f, z, age = axes(h)
        raw = np.genfromtxt(TABLE, skip_header=1, names=True, delimiter=",")
        integrate = getattr(np, "trapezoid", None) or np.trapz
        flux_per_sfr = integrate(h["LX"][:], age * 1e6, axis=2)  # SFR in Msun / yr
        solar = 0.02
        reference = 10.**np.interp(np.log(z/solar), np.log(raw["z_solar"]), raw["log_lx_per_sfr"])
        np.testing.assert_allclose(flux_per_sfr[0], reference * np.log(10.) / np.log(16.) / 1.6)
        for i, frac in enumerate(f):
            np.testing.assert_allclose(flux_per_sfr[i] / flux_per_sfr[0], progenitors(frac) / progenitors(0.))
        self.assertTrue(np.all(h["LX"][:, :, age >= 100.] == 0.))
        self.assertTrue(np.all(h["LX"][:, :, age <= 3.] == 0.))

    def test_changing_xrb_policy_preserves_other_channels(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "constant.h5"
            subprocess.run([sys.executable, str(Path(__file__).with_name("ssp.py")), "--stellar-grid", str(self.path),
                            "--xrb-response", "constant", "--output", str(path)], check=True)
            with h5py.File(path, "r") as alt:
                for key in self.source:
                    if key != "LX":
                        np.testing.assert_array_equal(alt[key][:], self.source[key][:])
                for value in alt["LX"]:
                    np.testing.assert_array_equal(value, self.source["LX"][0])


if __name__ == "__main__":
    unittest.main()
