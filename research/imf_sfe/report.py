#!/usr/bin/env python3
"""Posterior-predictive UVLF, 21-cm and host-emissivity figures for Meraxes."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from inference import FAMILIES, SFE_KEYS, bracket, interval, load_blocks, read_grid, read_json

COLORS = {"fixed": "#285b92", "evolving": "#b14428"}
NAMES = {"fixed": "Fixed IMF", "evolving": "Evolving IMF"}
Q = ("q16", "q50", "q84")


def weights_by_family(path, rows, families, experiment):
    with path.open(newline="", encoding="utf8") as stream:
        items = list(csv.DictReader(stream))
    entries = {r["id"]: r for r in items}
    if len(entries) != len(items) or set(entries) != {r["id"] for r in rows}:
        raise ValueError("posterior grid does not match the realization IDs in weights.csv")
    if any(r["family"] != entries[r["id"]]["family"] for r in rows):
        raise ValueError("weights and grid assign different IMF families to a realization")
    key = experiment + "_within_family" if experiment + "_within_family" in items[0] else experiment
    v = np.array([float(entries[r["id"]][key]) for r in rows])
    if not np.all(np.isfinite(v) & (v >= 0)):
        raise ValueError(f"invalid posterior weights for {experiment}")
    out = {}
    for f in FAMILIES:
        weights = np.where(families == f, v, 0)
        if weights.sum() <= 0:
            raise ValueError(f"no conditional {f} weights: regenerate the fit and weights.csv")
        out[f] = weights / weights.sum()
    return out


def weighted(values, w):
    finite = np.isfinite(values)
    support = float(w[finite].sum())
    # Missing predictions remain visible in the CSV; never select a subset of
    # the posterior implicitly because a particular grid output was absent.
    q = interval(values,w) if not np.any((w > 0) & ~finite) else None
    return support, [q[k] for k in Q] if q is not None else [np.nan]*3


def value_at(model, z, fn):
    if z < model.z[0] or z > model.z[-1]:
        return np.nan
    return model.at_z(z, lambda i: fn(model.snaps[i]))


def number(obj, key):
    v = obj.get(key)
    return float(v) if v is not None else np.nan


def points(model, obs, z, x):
    if z < model.z[0] or z > model.z[-1]:
        return np.nan
    for index,_ in bracket(model.z,z,"redshift"):
        axis = model.snaps[index].get("k" if obs == "ps" else "muv")
        if axis is None or not len(axis) or x < axis[0] or x > axis[-1]:
            return np.nan
    return model.measurement(obs,z,x)


def host_sum(snap, key, bin_count=None):
    vals = snap.get("host_emissivity",{}).get(key)
    if vals is None or not len(vals):
        return np.nan
    if bin_count is not None:
        vals = vals[:bin_count]
    return float(np.sum(vals))


def host_fraction(model, z, edges, threshold, field):
    if edges is None:
        return np.nan
    match = np.flatnonzero(np.isclose(edges,threshold,rtol=0,atol=1e-8))
    if len(match) != 1:
        raise ValueError("host mass threshold must coincide with a reported bin boundary")
    cutoff = int(match[0]) + 1  # includes first, open-ended underflow interval

    def selected_sum(snap,n=None):
        vals = snap.get("host_emissivity",{}).get(field)
        if vals is not None and len(vals) != len(edges)+1:
            raise ValueError("host-emissivity array and reported bin edges have inconsistent sizes")
        return host_sum(snap,field,n)
    all_hosts = value_at(model,z,selected_sum)
    return value_at(model,z,lambda s: selected_sum(s,cutoff)) / all_hosts if all_hosts > 0 else np.nan


def bandplot(ax, x, q, color, label, style="-"):
    q = np.asarray(q)
    ax.fill_between(x,q[:,0],q[:,2],color=color,alpha=.16 if style == "-" else .08,linewidth=0)
    ax.plot(x,q[:,1],color=color,label=label,ls=style,lw=1.8)


def short(v):
    return "unavailable" if v is None or not np.isfinite(v) else f"{v:.4g}"


def interval_text(q):
    if q is None or not np.isfinite([q[key] for key in Q]).all():
        return "unavailable"
    return f"{short(q['q50'])} [{short(q['q16'])}, {short(q['q84'])}]"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid",type=Path,required=True)
    ap.add_argument("--fit",type=Path,required=True,help="inference output with summary.json and weights.csv")
    ap.add_argument("--observations",type=Path,nargs="+",required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--experiment",help="e.g. observed_uv_plus_ps or observed_uv_plus_forecast_ps")
    ap.add_argument("--uv-z",type=float,nargs="+",help="UVLF observation redshifts to display")
    ap.add_argument("--k",type=float,nargs="+",default=[.1,.2,.5],help="comoving Mpc^-1")
    ap.add_argument("--host-threshold",type=float,default=10.,help="log10 halo mass in solar masses")
    args = ap.parse_args(argv)

    rows, families, _, models, _ = read_grid(args.grid)
    report = read_json(args.fit / "summary.json")
    blocks = load_blocks(args.observations)
    uv = [b for b in blocks if b.obs == "uvlf"]
    obs_names = {b.name for b in uv}
    if obs_names != set(report["experiments"]["observed_uv"]["blocks"]):
        raise ValueError("UVLF data blocks differ from those used in the fit")
    exp = args.experiment or ("observed_uv_plus_ps" if "observed_uv_plus_ps" in report["experiments"]
                              else "observed_uv")
    selected = report["experiments"][exp]
    baseline = "injected_uv" if exp.startswith("injected") else "observed_uv"
    keys = [baseline, exp] if baseline != exp else [exp]
    ws = {e: weights_by_family(args.fit/"weights.csv",rows,families,e) for e in keys}
    metadata = [m.host_edges for m in models]
    lo = max(p.z[0] for p in models)
    hi = min(p.z[-1] for p in models)
    common_z = sorted({float(z) for m in models for z in m.z if lo <= z <= hi})
    if not common_z or any(k <= 0 for k in args.k):
        raise ValueError("common redshift coverage and positive k are required")
    measured_z = sorted(set(float(z) for b in uv for z in b.z))
    show_z = args.uv_z or [measured_z[i] for i in np.unique(np.linspace(0,len(measured_z)-1,
                                  min(4,len(measured_z)),dtype=int))]
    if not set(show_z) <= set(measured_z):
        raise ValueError("--uv-z needs effective redshifts present in the observational input")
    args.output.mkdir(parents=True,exist_ok=True)
    output_rows = []
    diagnostics = {}

    def bands(key, z, getter, x=np.nan, e=exp):
        values = np.array([getter(m,i) for i,m in enumerate(models)])
        result = {}
        for f in FAMILIES:
            support,q = weighted(values,ws[e][f])
            result[f] = q
            output_rows.append([e,f,key,z,x,support,*q])
        return result

    def curves(ax, observable, getter, ylabel, e=exp, x=np.nan, style="-", legend_suffix=""):
        bs = [bands(observable,z,lambda m,i: getter(m,i,z),x,e) for z in common_z]
        for f in FAMILIES:
            q = [b[f] for b in bs]
            bandplot(ax,common_z,q,COLORS[f],NAMES[f]+legend_suffix,style)
        ax.set(xlabel="Redshift",ylabel=ylabel)
        ax.grid(axis="y",alpha=.18)
        return bs

    def save(pdf,fig):
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    with PdfPages(args.output/"posterior_predictive.pdf") as pdf:
        # UV data are observational measurements; on injected runs the curves
        # were fitted to an artificial sky and are shown against data for context.
        n = len(show_z)
        fig,axs = plt.subplots((n+1)//2,min(n,2),squeeze=False,figsize=(5.4*min(n,2),3.3*((n+1)//2)))
        for ax,z in zip(axs.flat,show_z):
            samples = [(b,np.isclose(b.z,z)) for b in uv if np.any(np.isclose(b.z,z))]
            xmin = min(b.x[mask].min() for b,mask in samples)
            xmax = max(b.x[mask].max() for b,mask in samples)
            xcoords = np.linspace(xmin-.6,xmax+.6,50)
            bs = [bands("phi_Mpc^-3_mag^-1",z,lambda m,i: points(m,"uvlf",z,x),x) for x in xcoords]
            for f in FAMILIES:
                bandplot(ax,xcoords,[b[f] for b in bs],COLORS[f],NAMES[f])
            for b,mask in samples:
                if b.kind == "upper":
                    ax.scatter(b.x[mask],b.y[mask],marker="v",c="black",s=22,label=b.name)
                    continue
                if b.chol is not None:
                    dy = np.sqrt(np.sum(b.chol**2,axis=1))
                else:
                    dy = b.sigma
                err = dy[mask] if dy is not None else np.stack((b.minus[mask],b.plus[mask]))
                ax.errorbar(b.x[mask],b.y[mask],yerr=err,fmt="o",ms=3,color="black",capsize=2,label=b.name)
            ax.set(title=f"z = {z:g}",xlabel=r"$M_{1500}$ [AB]",ylabel=r"$\phi$ [cMpc$^{-3}$ mag$^{-1}$]",
                   yscale="log")
            ax.legend(fontsize=8,frameon=False)
        for ax in list(axs.flat)[n:]:
            ax.set_visible(False)
        fig.suptitle("Dust-attenuated UV luminosity functions")
        save(pdf,fig)

        fig,axs = plt.subplots(2,1,figsize=(7.2,7.3),sharex=True)
        proxy = report["sfe_proxy"]
        val = lambda m,i,z: value_at(m,z,lambda s: number(s,SFE_KEYS[proxy]))
        if baseline != exp:
            curves(axs[0],"sfe",val,"Baryon conversion proxy",baseline,style="--",legend_suffix=" (UV only)")
        curves(axs[0],"sfe",val,"Baryon conversion proxy",legend_suffix=" (selected fit)")
        axs[0].set(title=rf"$\log_{{10}}(M_h/M_\odot)={models[0].mass:g}$")
        axs[0].legend(fontsize=8,ncol=2,frameon=False)
        curves(axs[1],"global_tb_mK",lambda m,i,z: value_at(m,z,lambda s:number(s,"global_tb_mK")),
               r"$\overline{\delta T_b}$ [mK]")
        axs[1].axhline(0,color="#777777",lw=.7)
        save(pdf,fig)

        fig,axs = plt.subplots(len(args.k),1,figsize=(7.2,2.8*len(args.k)),sharex=True,squeeze=False)
        for ax,k in zip(axs.flat,args.k):
            curves(ax,"delta2_mK2",lambda m,i,z: points(m,"ps",z,k),r"$\Delta^2_{21}$ [mK$^2$]",x=k)
            ax.set(title=rf"$k={k:g}\ \mathrm{{cMpc}}^{{-1}}$")
            ax.legend(fontsize=8,frameon=False)
        save(pdf,fig)

        fig,axs = plt.subplots(3,1,figsize=(7.2,8.3),sharex=True)
        def ratio(m,i,z):
            denominator = value_at(m,z,lambda s:number(s,"rho_uv_intrinsic"))
            return (value_at(m,z,lambda s:number(s,"epsilon_x_soft_escaping")) / denominator
                    if denominator > 0 else np.nan)
        diagnostics["Escaping soft X-ray / intrinsic UV emissivity (Hz)"] = curves(
            axs[0],"x_to_uv_Hz",ratio,r"$\epsilon_X^{\rm esc}/\rho_{1500}^{\rm int}$ [Hz]")
        for ax,key,label in [(axs[1],"epsilon_x_soft_escaping","Escaping soft X-rays"),
                             (axs[2],"rho_uv_intrinsic","Intrinsic UV")]:
            diagnostics[label+" fraction below host threshold"] = curves(ax,key+"_low_mass_fraction",
                lambda m,i,z: host_fraction(m,z,metadata[i],args.host_threshold,key),"Fraction")
            ax.set(title=rf"{label}, $M_h < 10^{{{args.host_threshold:g}}}\ M_\odot$",ylim=(-.03,1.03))
        axs[0].legend(fontsize=8,frameon=False)
        save(pdf,fig)

    with (args.output/"prediction_intervals.csv").open("w",newline="",encoding="utf8") as stream:
        w = csv.writer(stream)
        w.writerow(["experiment","family","observable","redshift","coordinate","posterior_coverage",*Q])
        for row in output_rows:
            w.writerow(["" if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v for v in row])
    text = ["# Pop II IMF and the inferred SFE rise","",f"Selected fit `{exp}`. Intervals are "
            "conditional on each IMF family and give the median [16th, 84th percentiles].","",
            f"Target host mass is log10(Mh/Msun) = {models[0].mass:g}. {report['sfe_definition']}.",
            "", "| Fit | IMF | SFE at z="+f"{report['baseline_z']:g} | SFE at z={report['target_z']:g} "
            "| log10 SFE rise (dex) | P(SFE rises) |","|---|---|---:|---:|---:|---:|"]
    for e in keys:
        for f in FAMILIES:
            q = report["experiments"][e][f]["credible_intervals"]
            text.append("| "+" | ".join([e,f,interval_text(q["sfe_baseline"]),interval_text(q["sfe_target"]),
                                          interval_text(q["log10_sfe_ratio"]),
                                          short(report["experiments"][e][f].get("probability_sfe_increases"))])+" |")
    text.extend(["", "The fixed-minus-evolving difference of the posterior median log rises is "
                 f"{short(selected['fixed_minus_evolving_median_log10_rise'])} dex for the selected fit."])
    relative = selected.get("median_log_rise_shift_as_fraction_of_fixed_log_rise")
    if relative is not None:
        text.append(f"This displacement is {100*relative:.3g}% of the fixed-family median log rise. "
                    "This percentage compares the model-conditional inferences on a log scale.")
    if baseline != exp:
        for f in FAMILIES:
            a,b = [report["experiments"][e][f]["credible_intervals"]["log10_sfe_ratio"] for e in keys]
            reduction = None if not a or not b or a["q84"]<=a["q16"] else 1 - (b["q84"]-b["q16"])/(a["q84"]-a["q16"])
            text.extend(["",f"{NAMES[f]} fractional 68% width reduction in the log rise: {short(reduction)}."])
    text.extend(["", "Effective posterior grid support (1 / sum of squared conditional weights): "
                 + ", ".join(f"{NAMES[f]} {short(selected[f]['effective_grid_rows'])}" for f in FAMILIES)
                 + ". A single-draw pilot cannot estimate a population posterior width."])
    text.extend(["",f"## Emissivity at the snapshot closest to z={report['target_z']:g}","",
                 "| Quantity | z | Fixed IMF | Evolving IMF |","|---|---:|---:|---:|"])
    iz = np.argmin(np.abs(np.asarray(common_z)-report["target_z"]))
    for label,bs in diagnostics.items():
        q = [bs[iz][f] for f in FAMILIES]
        text.append("| "+" | ".join([label,f"{common_z[iz]:g}",*(interval_text(dict(zip(Q,a))) for a in q)])+" |")
    text.extend(["",f"Host fractions use Mh < 10^{args.host_threshold:g} Msun. Missing values in the figure and "
                 "CSV identify epochs with insufficient predictive coverage. The observational input and survey "
                 "response, simulated sample variance, forecast assumptions, grid resolution and nuisance priors "
                 "determine the precision of this fit. See summary.json and the survey-design source.",""])
    (args.output/"research_summary.md").write_text("\n".join(text),encoding="utf8")


if __name__ == "__main__":
    main()
