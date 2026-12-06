"""Draw the coeval signal from an actual fixed/evolving Meraxes pair."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pair", type=Path, help="Directory with fixed/ and evolving/predictions.json")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "meraxes-imf-sfe"})
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), layout="constrained")
    gb, *power = axes.ravel()
    for family, mode, colour, style, label in (("fixed", 2, "#385c89", "-", "Fixed Salpeter"),
                                                 ("evolving", 1, "#aa4523", "--", "Evolving Pop II")):
        cat = json.loads((args.pair / family / "predictions.json").read_text())
        if cat["imf_transition_mode"] != mode:
            raise ValueError("Mislabeled IMF family")
        rows = sorted(cat["snapshots"], key=lambda r: -r["z"])
        gb.plot([r["z"] for r in rows], [r["global_tb_mK"] for r in rows], style, color=colour,
                linewidth=2, label=label)
        for z, ax in zip((20, 15, 10), power):
            r = min(rows, key=lambda x: abs(x["z"]-z))
            k, d = map(np.array, (r["k"], r["delta2"]))
            good = np.isfinite(d) & (d > 0)
            ax.loglog(k[good], d[good], style, color=colour, marker="o", ms=2.8, linewidth=1.6)
            ax.set(title=f"Power spectrum at z = {r['z']:.2f}", xlabel=r"$k$ [cMpc$^{-1}$]",
                   ylabel=r"$\Delta^2_{21}$ [mK$^2$]")
    gb.axhline(0, color="0.55", linewidth=.7)
    gb.invert_xaxis()
    gb.set(title="Global 21-cm signal", xlabel="Redshift", ylabel="Mean brightness temperature [mK]")
    gb.legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Genesis L10  •  Matched input parameters, before UVLF fitting", fontsize=14)
    fig.savefig(args.output, metadata={"Date": None})
    plt.close(fig)
    if args.output.suffix == ".svg":
        lines = args.output.read_text().splitlines()
        args.output.write_text("\n".join(line.rstrip() for line in lines) + "\n")


if __name__ == "__main__":
    main()
