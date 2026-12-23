"""Value-gap figure: value gap V(b_0) - V*_MDP(1) of the learned AC policies (report-noise sweep,
src/eval/eval_noise_sweep.py) and of the optimal POMDP policy (src/eval/vi_bound_curve.py).
Error bars: standard deviation across training seeds (AC) and range over the report samples
(optimal policy).  Reads saved CSVs only.

    python src/plots/plot_bound_validation.py --outdir outputs/sg_plots
"""
import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ac_glob", default="outputs/sg_rnoise/eval_e*_s*.csv")
    ap.add_argument("--vi_glob", default="outputs/sg_vi/bound_vi_s*.csv")
    ap.add_argument("--outdir", default="outputs/sg_plots")
    a = ap.parse_args()

    vi = pd.concat([pd.read_csv(f) for f in glob.glob(a.vi_glob)])
    v_mdp = float(vi.v_mdp.iloc[0])
    vi = vi.groupby("rho").gap.agg(["mean", "min", "max"]).reset_index()
    ac = pd.concat([pd.read_csv(f) for f in glob.glob(a.ac_glob)])
    ac = ac[np.isclose(ac.eps * 10, np.round(ac.eps * 10))]          # grid 0, 0.1, ..., 1
    ac = ac.assign(gap=ac.v_b0 - v_mdp).groupby("eps").gap.agg(["mean", "std"]).reset_index()
    print(f"V*_MDP(1) = {v_mdp:.1f}")
    print(ac.round(1).to_string(index=False))
    print(vi.round(1).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    eb = dict(elinewidth=1.2, capsize=3, capthick=1.2, alpha=0.7)
    ax.errorbar(ac.eps, ac["mean"], yerr=ac["std"], fmt="o-", color="#2166ac", lw=2.2, ms=6, zorder=3,
                label="Learned policy (AC)", **eb)
    ax.errorbar(vi.rho, vi["mean"], yerr=[vi["mean"] - vi["min"], vi["max"] - vi["mean"]], fmt="s--",
                color="#b2182b", lw=2.0, ms=6, zorder=3, label="Optimal POMDP policy", **eb)
    ax.set_ylabel(r"$V(b_0)-V^*_{\mathrm{MDP}}(1)$", fontsize=12)
    ax.set_xlabel(r"Report-noise probability $\rho$", fontsize=12)
    ax.set_ylim(bottom=-20)
    ax.axhline(0, color="#999999", lw=0.8, zorder=1)
    ax.legend(frameon=False, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(linestyle=":", alpha=0.4, zorder=0)
    plt.tight_layout()
    out = Path(a.outdir) / "bound_validation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
