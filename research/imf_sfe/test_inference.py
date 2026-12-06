"""Regression checks on synthetic fixtures, without observational claims."""
import json
import tempfile
import unittest
from pathlib import Path

import csv

import numpy as np
from scipy.stats import multivariate_normal

from inference import Block, Prediction, main
from inference_forecast import forecast
from report import main as make_report


class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = []
        for family in ("fixed", "evolving"):
            for i in range(3):
                name = f"{family}-{i}"
                self.models.append({"id": name, "prediction": f"{name}.json", "family": family,
                                    "parameters": {"beta": i, "burst": 0.2}, "prior_mass": 1})
                low, high = 0.025, 0.025 * (1 + i + int(family == "fixed"))
                self.write(f"{name}.json", {"log10_halo_mass_msun": 10,
                           "sfe_definition": "synthetic proxy", "snapshots": [
                               {"z": z, "sfe": sfe, "k": [.1,.2,.3], "delta2": [1+i, 4+2*i, 9+3*i],
                                "phi": [0., .002 + .0001*i, .004], "muv": [-21,-20,-19],
                                "muv_edges": [-21.5,-20.5,-19.5,-18.5]}
                               for z,sfe in ((10,low),(15,high))]})
        self.grid = self.write("grid.json", {"models": self.models})
        self.uv = {"source": "synthetic", "name": "artificial UV", "observable": "uvlf",
                   "kind":"gaussian", "x":[-20.],"z":[12.5],"y":[.002],"err_minus":[.001],
                   "err_plus":[.002],"x_lo":[-20.75],"x_hi":[-19.25]}
        self.upper = {"source": "synthetic", "name":"artificial HERA", "observable":"ps",
                      "kind":"hera_foreground","x":[.2],"z":[12.5],"y":[2.], "sigma":[1.]}
        self.future = {"source": "synthetic", "name":"synthetic noise", "observable":"ps",
                       "kind":"gaussian","x":[.1,.2],"z":[11,14],"covariance":[[.04,.01],[.01,.04]]}
        self.obs = self.write("data.json", {"blocks":[self.uv, self.upper]})

    def write(self, name, obj):
        path = self.root / name
        path.write_text(json.dumps(obj))
        return path

    def test_projections_and_likelihood(self):
        m = Prediction(self.root / "fixed-1.json")
        uv = Block(self.uv)
        expected = (.25*0. + 1*.0021 + .25*.004)/1.5
        self.assertAlmostEqual(uv.project(m)[0], expected)
        self.assertGreater(Block(self.upper).loglike([2]), Block(self.upper).loglike([5]))
        a = Block({**self.future, "window_k":[.1,.2,.3],
                   "window":[[.5,.5,0],[0,.25,.75]]}, forecast=True)
        projected = a.project(m)
        np.testing.assert_allclose(projected, [.5*2 + .5*6, .25*6 + .75*12])
        data = projected - np.array([.12,.25])
        self.assertAlmostEqual(a.loglike(projected, data), multivariate_normal.logpdf(
                                data, mean=projected, cov=self.future["covariance"]))
        with self.assertRaisesRegex(ValueError, "outside"):
            m.measurement("ps", 20, .2)
        with self.assertRaisesRegex(ValueError, "outside"):
            m.measurement("uvlf", 10, -20, (-22,-19))

    def test_heldout_truth_closure_and_forecast(self):
        future = self.write("forecast.json", {"blocks":[self.future]})
        out = self.root / "out"
        main(["--grid", str(self.grid), "--observations", str(self.obs), "--forecast", str(future),
              "--truth","evolving-2","--inject",str(self.root / "evolving-2.json"),
              "--output",str(out)])
        result = json.loads((out / "summary.json").read_text())
        self.assertIn("observed_uv_plus_ps", result["experiments"])
        fit = result["experiments"]["injected_uv_plus_ps"]
        self.assertNotIn(self.upper["name"], fit["blocks"])
        self.assertEqual(fit["evolving"]["median_minus_injected"]["sfe_target"], 0.)
        self.assertAlmostEqual(fit["fixed"]["median_minus_injected"]["sfe_target"], 0.025)
        self.assertEqual(fit["evolving"]["max_weight_row"], "evolving-2")
        self.assertEqual(fit["fixed"]["max_weight_row"], "fixed-2")
        self.assertAlmostEqual(fit["log_bayes_factor_evolving_over_fixed"], 0.)
        weights = np.genfromtxt(out / "weights.csv", delimiter=",", names=True)
        np.testing.assert_allclose(weights["observed_uv_plus_ps"].sum(), 1.)
        self.assertIn("sfe_target",result["relative_width_reductions"]["injected_ps_given_injected_uv"]["fixed"])

    def test_forecast_response_and_covariance(self):
        m = Prediction(self.root / "fixed-1.json")
        f = forecast(m, [10,15], [.1,.2,.3], 1e7, .5, 5., .05)
        block = f["blocks"][0]
        np.testing.assert_allclose(np.sum(block["window"],axis=1), 1.)
        pred = Block(block, forecast=True).project(m)
        np.testing.assert_allclose(pred, f["design"]["reference_bandpowers_mK2"])
        C = np.asarray(block["covariance"])
        self.assertTrue(np.all(np.linalg.eigvalsh(C)>0))
        self.assertGreater(C[0,1], 0.)
        self.assertGreater(C[1,1], 25.)
        obs = self.write("forecast.json", f)
        out = self.root / "fc"
        main(["--grid",str(self.grid),"--observations",str(self.obs),
              "--forecast",str(obs),"--truth","fixed-1","--output",str(out)])
        self.assertIn("observed_uv_plus_forecast_ps", json.loads((out/"summary.json").read_text())["experiments"])

    def test_missing_grid_partner_rejected(self):
        self.write("grid.json", {"models": self.models[:-1]})
        with self.assertRaisesRegex(ValueError, "different nuisance priors"):
            main(["--grid",str(self.grid),"--observations",str(self.obs),"--output",str(self.root)])

    def test_published_data_and_full_forecast_pipeline_with_mock_fields(self):
        # The data files are genuine. The synthetic model spectra below only
        # exercise bin projection/likelihood interfaces, not scientific inference.
        data = Path(__file__).parent / "data"
        mags = np.arange(-28., -7., .25)
        k = np.geomspace(.04, 2., 40)
        for i, row in enumerate(self.models):
            path = self.root / row["prediction"]
            model = json.loads(path.read_text())
            model["imf_transition_mode"] = 1 if row["family"] == "evolving" else 2
            model["host_mass_half_width_dex"] = .1
            model["snapshots"] = [
                {"z": z, "muv": mags.tolist(), "phi": (2e-5*(1+i/8)*10**(.16*(mags+20))).tolist(),
                 "k": k.tolist(), "delta2": ((4+i)/(1+k)).tolist(),
                 "sfe": .01*(1+i/5)*(1+z/10), "sfe_formed": .02*(1+i/5)*(1+z/10)}
                for z in [5., 10., 15., 20.]]
            self.write(row["prediction"], model)
        truth = self.root / "evolving-1.json"
        design = forecast(Prediction(truth), [10,12,15,18], [.08,.14,.25,.45], 200**3,.25,20,.05)
        spec = self.write("full-forecast.json", design)
        out = self.root / "end-to-end"
        main(["--grid",str(self.grid),"--observations",str(data/"observations.json"),str(data/"hst.json"),
              "--forecast",str(spec),"--truth",str(truth),"--inject",str(truth),"--output",str(out),
              "--sfe-proxy","formed"])
        report = json.loads((out/"summary.json").read_text())
        self.assertEqual(report["sfe_proxy"], "formed")
        self.assertEqual(len(report["experiments"]), 5)
        self.assertTrue(any(b["kind"]=="hera_foreground" for b in report["data_blocks"]))
        for fit in report["experiments"].values():
            self.assertTrue(np.isfinite(fit["log_bayes_factor_evolving_over_fixed"]))
        plots = self.root / "report"
        make_report(["--grid",str(self.grid),"--fit",str(out),"--output",str(plots),
                     "--observations",str(data/"observations.json"),str(data/"hst.json"),
                     "--experiment","observed_uv_plus_forecast_ps","--uv-z","9","14.5"])
        self.assertTrue((plots/"posterior_predictive.pdf").read_bytes().startswith(b"%PDF"))
        self.assertIn("SFE", (plots/"research_summary.md").read_text())
        with (plots/"prediction_intervals.csv").open() as stream:
            records = list(csv.DictReader(stream))
        self.assertTrue(any(r["observable"] == "sfe" and r["q50"] != "" for r in records))
        self.assertTrue(any(r["observable"] == "x_to_uv_Hz" and r["q50"] == "" and
                            float(r["posterior_coverage"]) == 0 for r in records))

    def test_host_fractions_include_open_end_bins(self):
        from report import host_fraction
        path = self.root / "fixed-0.json"
        data = json.loads(path.read_text())
        data["host_mass_edges_log10_msun"] = [9.,10.,11.]
        for row in data["snapshots"]:
            row["host_emissivity"] = {"epsilon_x_soft_escaping":[1.,2.,3.,4.]}
        self.write(path.name,data)
        m = Prediction(path)
        self.assertAlmostEqual(host_fraction(m,12.5,m.host_edges,10.,"epsilon_x_soft_escaping"),.3)

    def test_junk_input_rejected(self):
        with self.assertRaises(ValueError):
            Block({**self.upper,"sigma":[0]})
        with self.assertRaises(ValueError):
            Block({**self.uv,"x_hi":[-22]})
        with self.assertRaises(ValueError):
            Block({**self.future,"y":[1,2], "covariance":[[1,0],[1,1]]})
        with self.assertRaises(ValueError):
            Block({**self.future,"kind":"upper"}, forecast=True)


if __name__ == "__main__":
    unittest.main()
