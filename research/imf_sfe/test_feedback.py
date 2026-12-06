"""Checks on mass normalization, finite lifetimes and heavy-element conservation."""
import unittest
import numpy as np
from feedback import break_mass, feedback_kernels


class FeedbackTests(unittest.TestCase):
    def test_mass_fraction_beyond_break(self):
        for f in (0.0, 0.001, 0.1, 0.5, 0.99, 1.0):
            mc = break_mass(f)
            low = (0.1**-0.35 - mc**-0.35) / 0.35
            high = mc**-1.35 * (100.0 - mc)
            self.assertAlmostEqual(high / (high + low), f, places=12)

    def test_ccsn_counts_and_mass_conservation(self):
        r = feedback_kernels([0, 0.5, 1], [0, 0.001, 0.02],
                             [0, 1, 5, 10, 20, 50, 100, 1000])
        e, gas, metals = (r[k] for k in ("sn_energy_erg_per_msun", "returned_mass_fraction",
                                         "returned_metal_fraction"))
        salpeter = ((8.0**-1.35-40.0**-1.35)/1.35) / ((0.1**-0.35-100.0**-0.35)/0.35)
        logflat = np.log(40.0/8.0) / (100.0-0.1)
        np.testing.assert_allclose(e[[0,-1], 0, -1]/1e51, [salpeter, logflat], rtol=1e-7)
        for v in r.values():
            self.assertTrue((np.diff(v, axis=-1) >= 0).all())
            np.testing.assert_array_equal(v[:, :, :2], 0)
            np.testing.assert_array_equal(v[:, :, -1], v[:, :, -2])
        self.assertTrue((metals <= gas).all() and (gas <= 1).all())
        self.assertNotEqual(metals[0, 0, -1], metals[0, -1, -1])


if __name__ == "__main__":
    unittest.main()
