#!/usr/bin/env python3
"""Discrete-prior inference for matched fixed/evolving Pop II IMF Meraxes grids.

Magnitudes are attenuated rest-frame M1500 (AB). UVLFs are linear differential
number densities per comoving Mpc^3 per mag. PS predictions/measurements are
Delta^2 in mK^2 at k in comoving Mpc^-1. See INFERENCE.md for input schemas,
selection, priors and the distinction between real-data and Asimov fits.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import log_ndtr, logsumexp


FAMILIES = ("fixed", "evolving")
SFE_KEYS = {"surviving": "sfe", "formed": "sfe_formed", "sfr_timescale": "sfe_sfr_times_0p2_hubble_time"}
ALTERNATE_DEFINITIONS = {
    "formed": "mean over selected occupied hosts of catalogue GrossStellarMass / (fb * Mh)",
    "sfr_timescale": "mean over selected occupied hosts of 0.2 * SFR / (H(z) * fb * Mh)"
}


def read_json(path):
    with Path(path).open(encoding="utf8") as stream:
        return json.load(stream)


def vector(values, label, length=None):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{label} must be a finite, nonempty vector")
    if length is not None and len(values) != length:
        raise ValueError(f"{label} must have {length} entries")
    return values


def ascending(values, label):
    if np.any(np.diff(values) <= 0):
        raise ValueError(f"{label} must be strictly increasing")
    return values


def bracket(axis, value, label):
    """Give interpolation nodes and weights without extrapolation."""
    pos = int(np.searchsorted(axis, value))
    for i in (pos, pos - 1):
        if 0 <= i < len(axis) and np.isclose(axis[i], value, rtol=1e-10, atol=1e-10):
            return [(i, 1.0)]
    if pos == 0 or pos == len(axis):
        raise ValueError(f"{label}={value:g} outside [{axis[0]:g}, {axis[-1]:g}]")
    w = (value - axis[pos - 1]) / (axis[pos] - axis[pos - 1])
    return [(pos - 1, 1.0 - w), (pos, w)]


def sample(axis, values, x, label):
    return sum(w * values[i] for i, w in bracket(axis, x, label))


class Prediction:
    def __init__(self, path):
        self.path = Path(path)
        data = read_json(path)
        self.mass = float(data["log10_halo_mass_msun"])
        self.definition = data["sfe_definition"]
        self.half_width = data.get("host_mass_half_width_dex")
        self.imf_mode = data.get("imf_transition_mode")
        self.host_edges = data.get("host_mass_edges_log10_msun")
        if not np.isfinite(self.mass) or not isinstance(self.definition, str) or not self.definition.strip():
            raise ValueError(f"{path} lacks a finite target mass and defined SFE proxy")
        self.snaps = sorted(data["snapshots"], key=lambda row: row["z"])
        self.z = ascending(vector([row["z"] for row in self.snaps], f"{path}: z"), "snapshot redshifts")
        self.axes = {}

    def at_z(self, z, getter):
        return sum(w * getter(i) for i, w in bracket(self.z, z, "redshift"))

    def sfe(self, z, proxy="surviving"):
        def at_index(i):
            value = self.snaps[i].get(SFE_KEYS[proxy])
            if value is None or not np.isfinite(float(value)) or value < 0:
                raise ValueError(f"{self.path}: undefined {proxy} SFE near z={z:g} at the requested halo mass")
            return float(value)
        return self.at_z(z, at_index)

    def axis(self, i, obs):
        key = (i, obs)
        if key not in self.axes:
            xkey, ykey = ("muv", "phi") if obs == "uvlf" else ("k", "delta2")
            snap = self.snaps[i]
            x = ascending(vector(snap[xkey], xkey), xkey)
            y = vector(snap[ykey], ykey, len(x))
            if (y < 0).any() or (obs == "ps" and (x <= 0).any()):
                raise ValueError(f"{self.path}: negative prediction or non-positive k at z={snap['z']}")
            edges = None
            if obs == "uvlf" and snap.get("muv_edges") is not None:
                edges = ascending(vector(snap["muv_edges"], "muv_edges", len(x) + 1), "muv_edges")
                if not ((edges[:-1] < x) & (x < edges[1:])).all():
                    raise ValueError("UVLF centers must lie inside their reported bins")
            self.axes[key] = x, y, edges
        return self.axes[key]

    def measurement(self, obs, z, x, bin_limits=None):
        def at_snapshot(i):
            axis, y, edges = self.axis(i, obs)
            if bin_limits is None:
                return sample(axis, y, x, obs)
            lo, hi = bin_limits
            if edges is not None:
                bracket(edges, lo, "UVLF lower magnitude edge")
                bracket(edges, hi, "UVLF upper magnitude edge")
                overlap = np.maximum(0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))
                return float(overlap @ y / (hi - lo))
            nodes = np.r_[lo, axis[(axis > lo) & (axis < hi)], hi]
            vals = np.array([sample(axis, y, node, "MUV") for node in nodes])
            return float(np.sum(np.diff(nodes) * (vals[:-1] + vals[1:]) / 2) / (hi - lo))
        return self.at_z(z, at_snapshot)


class Block:
    def __init__(self, row, forecast=False):
        self.name = row["name"]
        self.source = row["source"]
        self.obs = row["observable"]
        self.kind = row["kind"]
        if not str(self.name).strip() or not str(self.source).strip():
            raise ValueError("block name and source are required")
        if self.obs not in ("uvlf", "ps") or self.kind not in ("gaussian", "upper", "hera_foreground"):
            raise ValueError(f"{self.name}: unknown observable or likelihood: {self.obs}, {self.kind}")
        if self.kind == "hera_foreground" and self.obs != "ps":
            raise ValueError("hera_foreground is restricted to residual power contamination")
        if forecast and (self.kind != "gaussian" or self.obs != "ps"):
            raise ValueError("forecasts must be Gaussian PS measurement blocks")
        self.z = vector(row["z"], "z")
        n = len(self.z)
        self.x = vector(row["x"], "x", n)
        self.y = np.zeros(n) if forecast else vector(row["y"], "y", n)
        self.lo = self.hi = None
        if "x_lo" in row or "x_hi" in row:
            if self.obs != "uvlf":
                raise ValueError(f"{self.name}: supply a PS bandpower response with window_k/window")
            self.lo = vector(row["x_lo"], "x_lo", n)
            self.hi = vector(row["x_hi"], "x_hi", n)
            if not ((self.lo < self.x) & (self.x < self.hi)).all():
                raise ValueError(f"{self.name}: invalid bin edges")
        self.window = self.window_k = None
        if "window" in row or "window_k" in row:
            self.window_k = ascending(vector(row["window_k"], "window_k"), "window_k")
            self.window = np.asarray(row["window"], dtype=float)
            if (self.obs != "ps" or self.window.shape != (n, len(self.window_k)) or
                    not np.isfinite(self.window).all() or np.any(~np.any(self.window != 0, axis=1))):
                raise ValueError(f"{self.name}: invalid PS response matrix")
        if self.obs == "ps" and np.any(self.x <= 0):
            raise ValueError(f"{self.name}: PS requires k>0")
        self.chol = self.minus = self.plus = self.sigma = None
        modes = sum(k in row for k in ("covariance", "sigma", "err_minus"))
        if modes != 1 or ("err_plus" in row) != ("err_minus" in row):
            raise ValueError(f"{self.name}: supply covariance, sigma, or both asymmetric errors")
        if "covariance" in row:
            cov = np.asarray(row["covariance"], dtype=float)
            if (self.kind != "gaussian" or cov.shape != (n, n) or not np.isfinite(cov).all()
                    or not np.allclose(cov, cov.T, rtol=1e-9, atol=0)):
                raise ValueError(f"{self.name}: need a symmetric, Gaussian-block covariance")
            self.chol = np.linalg.cholesky(cov)
        elif "sigma" in row:
            self.sigma = vector(row["sigma"], "sigma", n)
            if (self.sigma <= 0).any():
                raise ValueError(f"{self.name}: uncertainties must be positive")
        else:
            self.minus = vector(row["err_minus"], "err_minus", n)
            self.plus = vector(row["err_plus"], "err_plus", n)
            if self.kind != "gaussian" or min(self.minus.min(), self.plus.min()) <= 0:
                raise ValueError(f"{self.name}: split-normal errors must be positive")

    def project(self, model):
        values = []
        for i, (z, x) in enumerate(zip(self.z, self.x)):
            if self.window is None:
                limits = (self.lo[i], self.hi[i]) if self.lo is not None else None
                values.append(model.measurement(self.obs, z, x, limits))
            else:
                values.append(sum(w * model.measurement("ps", z, k)
                                  for k, w in zip(self.window_k, self.window[i]) if w != 0))
        return np.array(values)

    def loglike(self, predicted, y=None):
        y = self.y if y is None else y
        diff = np.asarray(predicted) - y
        if self.kind in ("upper", "hera_foreground"):
            # Independent censoring of an estimator, or nonnegative additive
            # foreground marginalized using a uniform improper prior.
            return float(log_ndtr(-diff / self.sigma).sum())
        n = len(diff)
        if self.chol is not None:
            whitened = solve_triangular(self.chol, diff, lower=True)
            return float(-0.5 * (whitened @ whitened + n * math.log(2 * math.pi))
                         - np.log(np.diag(self.chol)).sum())
        if self.minus is not None:
            sigma = np.where(diff < 0, self.minus, self.plus)
            norm = np.log(np.sqrt(2 / np.pi) / (self.minus + self.plus)).sum()
        else:
            sigma = self.sigma
            norm = -np.log(np.sqrt(2 * np.pi) * sigma).sum()
        return float(norm - 0.5 * np.square(diff / sigma).sum())


def load_blocks(paths, forecast=False):
    rows = []
    for path in paths:
        rows.extend(Block(row, forecast) for row in read_json(path)["blocks"])
    if not rows or len({block.name for block in rows}) != len(rows):
        raise ValueError("datasets must contain individually named, distinct blocks")
    return rows


def read_grid(path):
    grid = read_json(path)
    rows = grid["models"]
    families = np.array([r["family"] for r in rows])
    ids = [r["id"] for r in rows]
    if set(families) != set(FAMILIES) or len(ids) != len(set(ids)):
        raise ValueError("expected unique row IDs and complete fixed/evolving comparison")
    raw = vector([r["prior_mass"] for r in rows], "prior_mass")
    if np.any(raw <= 0):
        raise ValueError("all grid rows need positive explicit quadrature/prior mass")
    family_prior = grid.get("family_priors", {"fixed": 0.5, "evolving": 0.5})
    if (set(family_prior) != set(FAMILIES) or min(family_prior.values()) <= 0
            or not np.isclose(sum(family_prior.values()), 1.0)):
        raise ValueError("family_priors must be positive and sum to one")
    prior = raw.copy()
    shared = set(rows[0]["parameters"])
    for row in rows:
        if not isinstance(row["parameters"], dict) or not row["parameters"]:
            raise ValueError("each model needs explicit physical/nuisance parameters")
        shared &= set(row["parameters"])
    columns = grid.get("nuisance_parameters", sorted(shared))
    if not columns or not set(columns) <= shared:
        raise ValueError("grid lacks declared common nuisance axes")
    joint_masses = {}
    for family in FAMILIES:
        mask = families == family
        prior[mask] = raw[mask] / raw[mask].sum() * family_prior[family]
        masses = {}
        for i in np.flatnonzero(mask):
            key = tuple(rows[i]["parameters"][k] for k in columns)
            masses[key] = masses.get(key, 0) + prior[i] / family_prior[family]
        joint_masses[family] = masses
    fixed, evolving = (joint_masses[k] for k in FAMILIES)
    matched = fixed.keys() == evolving.keys() and all(
        np.isclose(w, evolving[key], rtol=1e-8, atol=1e-14) for key, w in fixed.items())
    if not matched and not grid.get("different_prior_reason"):
        raise ValueError("model families have different nuisance priors or missing grid partners; "
                         "use common grid support/weights or explicitly document different_prior_reason")
    paths = [Path(path).parent / r["prediction"] for r in rows]
    if len(set(p.resolve() for p in paths)) != len(rows):
        raise ValueError("each realization must have a distinct prediction product")
    predictions = [Prediction(p) for p in paths]
    for row, p in zip(rows, predictions):
        if p.imf_mode is not None and p.imf_mode != {"fixed": 2, "evolving": 1}[row["family"]]:
            raise ValueError(f"{p.path}: IMF mode disagrees with the matched-table {row['family']} family")
    if len({(p.mass, p.half_width, p.definition) for p in predictions}) != 1:
        raise ValueError("predictions mix halo mass selections or SFE definitions")
    audit = {"family_priors": family_prior, "matched_nuisance_priors": matched,
             "nuisance_parameters": columns, "different_prior_reason": grid.get("different_prior_reason")}
    return rows, families, prior, predictions, audit


def interval(values, weights):
    positive = weights > 0
    values, weights = values[positive], weights[positive]
    if not np.isfinite(values).all():
        return None
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    cumulative /= cumulative[-1]
    return {key: float(values[order[np.searchsorted(cumulative, p)]])
            for key, p in (("q16", 0.16), ("q50", 0.5), ("q84", 0.84))}


def derived(pred, z0, z1, history_z, proxy):
    low, high = pred.sfe(z0, proxy), pred.sfe(z1, proxy)
    logrise = math.log10(high / low) if min(low, high) > 0 else float("nan")
    values = {"sfe_baseline": low, "sfe_target": high, "sfe_difference": high-low,
              "log10_sfe_ratio": logrise}
    values.update({f"sfe_z_{z:g}": pred.sfe(z, proxy) for z in history_z})
    return values


def summarize(loglike, families, prior, physical, rows, truth=None):
    lpost = np.log(prior) + loglike
    if not np.isfinite(lpost).any():
        raise ValueError("all grid likelihoods are zero or nonfinite")
    evidence, out = {}, {}
    for family in (*FAMILIES, "marginal"):
        mask = families == family if family != "marginal" else np.ones(len(prior), dtype=bool)
        normal = logsumexp(lpost[mask])
        if not np.isfinite(normal):
            raise ValueError(f"{family}: all likelihoods are zero or nonfinite")
        weights = np.exp(lpost[mask] - normal)
        q = {k: interval(v[mask], weights) for k, v in physical.items()}
        out[family] = {"credible_intervals": q, "effective_grid_rows": float(1 / np.sum(weights**2)),
                       "probability_sfe_increases": float(weights[physical["sfe_difference"][mask] > 0].sum()),
                       "posterior_model_probability": float(np.exp(normal - logsumexp(lpost))),
                       "max_weight_row": rows[np.flatnonzero(mask)[np.argmax(weights)]]["id"]}
        if truth is not None:
            out[family]["median_minus_injected"] = {
                k: q[k]["q50"] - t for k, t in truth.items() if q[k] is not None and np.isfinite(t)}
        evidence[family] = normal - math.log(prior[mask].sum())
    out["log_bayes_factor_evolving_over_fixed"] = float(evidence["evolving"] - evidence["fixed"])
    med = [out[f]["credible_intervals"]["log10_sfe_ratio"] for f in FAMILIES]
    shift = med[0]["q50"]-med[1]["q50"] if all(med) else None
    out["fixed_minus_evolving_median_log10_rise"] = shift
    # Normalize only if the central fixed-IMF interval is separated from zero.
    out["median_log_rise_shift_as_fraction_of_fixed_log_rise"] = (
        shift / med[0]["q50"] if shift is not None and med[0]["q16"] > 0 else None)
    return out, np.exp(lpost - logsumexp(lpost))


def compare_widths(base, new):
    result = {}
    for family in (*FAMILIES, "marginal"):
        result[family] = {}
        for key, a in base[family]["credible_intervals"].items():
            b = new[family]["credible_intervals"][key]
            result[family][key] = (1 - (b["q84"] - b["q16"]) / (a["q84"] - a["q16"])
                                   if a and b and a["q84"] > a["q16"] else None)
    return result


def run(args):
    rows, families, prior, models, audit = read_grid(args.grid)
    observed = load_blocks(args.observations)
    forecast = load_blocks([args.forecast], True) if args.forecast else []
    all_blocks = observed + forecast
    if len({b.name for b in all_blocks}) != len(all_blocks):
        raise ValueError("observations and forecast must use distinct names")
    uv = [b for b in observed if b.obs == "uvlf"]
    ps = [b for b in observed if b.obs == "ps"]
    if not uv:
        raise ValueError("a measured UVLF block is required")
    if args.target_z <= args.baseline_z:
        raise ValueError("target redshift must exceed baseline redshift")
    history = sorted(set([args.baseline_z, args.target_z, *args.history_z]))
    per_model = [derived(p, args.baseline_z, args.target_z, history, args.sfe_proxy) for p in models]
    physical = {k: np.array([row[k] for row in per_model]) for k in per_model[0]}

    def get_truth(token):
        matches = [models[i] for i, row in enumerate(rows) if row["id"] == token]
        p = matches[0] if matches else Prediction(token)
        if (p.mass, p.half_width, p.definition) != (models[0].mass, models[0].half_width, models[0].definition):
            raise ValueError("injection/forecast uses a different SFE definition or mass")
        return p
    if args.forecast and not args.truth:
        raise ValueError("--forecast needs --truth model-id or predictions.json")
    if args.truth and not args.forecast:
        raise ValueError("--truth is used with --forecast")
    obs_meta = [{"name": b.name, "observable": b.obs, "kind": b.kind, "n": len(b.x),
                 "source": b.source} for b in all_blocks]
    report = {"sfe_definition": ALTERNATE_DEFINITIONS.get(args.sfe_proxy, models[0].definition),
              "sfe_proxy": args.sfe_proxy, "log10_halo_mass_msun": models[0].mass,
              "host_mass_half_width_dex": models[0].half_width,
              "baseline_z": args.baseline_z, "target_z": args.target_z, "history_z": history,
              "prior": audit, "data_blocks": obs_meta, "forecast_truth": args.truth,
              "injected_truth": args.inject, "experiments": {}, "relative_width_reductions": {}}
    matrix = {}
    for b in all_blocks:
        try:
            matrix[b.name] = np.stack([b.project(m) for m in models])
        except (ValueError, KeyError) as exc:
            raise ValueError(f"cannot project model into block {b.name}: {exc}") from exc
    weights = {}

    def experiment(name, blocks, injected=None, target=None):
        refs = injected or {}
        loglike = np.zeros(len(rows))
        for b in blocks:
            data = refs.get(b.name, b.y)
            loglike += np.array([b.loglike(yhat, data) for yhat in matrix[b.name]])
        result, weights[name] = summarize(loglike, families, prior, physical, rows, target)
        conditional = np.zeros_like(prior)
        for family in FAMILIES:
            selected = families == family
            p = np.log(prior[selected]) + loglike[selected]
            conditional[selected] = np.exp(p - logsumexp(p))
        # Preserve the conditional posterior even when global family probability underflows.
        weights[name + "_within_family"] = conditional
        result["blocks"] = [b.name for b in blocks]
        report["experiments"][name] = result
        return result

    obs_uv = experiment("observed_uv", uv)
    if ps:
        obs_joint = experiment("observed_uv_plus_ps", uv + ps)
        report["relative_width_reductions"]["observed_ps_given_observed_uv"] = compare_widths(obs_uv, obs_joint)
    if forecast:
        ft = get_truth(args.truth)
        fy = {b.name: b.project(ft) for b in forecast}
        fit = experiment("observed_uv_plus_forecast_ps", uv + forecast, fy)
        report["relative_width_reductions"]["forecast_ps_given_observed_uv"] = compare_widths(obs_uv, fit)
    if args.inject:
        inj = get_truth(args.inject)
        iv = derived(inj, args.baseline_z, args.target_z, history, args.sfe_proxy)
        if any(b.kind != "gaussian" for b in uv):
            raise ValueError("an Asimov UV injection requires Gaussian/split-normal UV estimates; "
                             "provide an injection dataset without censored UV bins")
        benchmarks = forecast or [b for b in ps if b.kind == "gaussian"]
        ivals = {b.name: b.project(inj) for b in uv + benchmarks}
        injected_uv = experiment("injected_uv", uv, ivals, iv)
        if benchmarks:
            ij = experiment("injected_uv_plus_ps", uv + benchmarks, ivals, iv)
            report["relative_width_reductions"]["injected_ps_given_injected_uv"] = compare_widths(injected_uv, ij)
    return report, rows, weights


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--observations", nargs="+", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="Directory for summary.json and weights.csv")
    ap.add_argument("--sfe-proxy", choices=list(SFE_KEYS), default="surviving",
                    help="Meraxes halo SFE proxy for reporting the posterior")
    ap.add_argument("--baseline-z", type=float, default=10)
    ap.add_argument("--target-z", type=float, default=15)
    ap.add_argument("--history-z", type=float, nargs="*", default=[])
    ap.add_argument("--forecast", type=Path, help="PS measurement design with explicit noise")
    ap.add_argument("--truth", help="Model ID or separate prediction file for an Asimov forecast PS")
    ap.add_argument("--inject", help="Model ID or separate prediction file for an Asimov UV/PS closure test")
    args = ap.parse_args(argv)
    report, rows, weights = run(args)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        tmp = Path(tmp)
        (tmp / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        with (tmp / "weights.csv").open("w", newline="", encoding="utf8") as stream:
            w = csv.writer(stream)
            w.writerow(["id", "family", *weights])
            for i, row in enumerate(rows):
                w.writerow([row["id"], row["family"], *(v[i] for v in weights.values())])
        for filename in ("weights.csv", "summary.json"):
            os.replace(tmp / filename, args.output / filename)


if __name__ == "__main__":
    main()
