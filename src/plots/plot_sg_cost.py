"""Create figures/sg_cost_main.png (cost figure of Case Study I) from sg_eval_{algo}/compare.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Run from the repo root after run_sg.sh: outputs/ and figures/ live there, not under src/.
ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "outputs"
FIG = ROOT / "figures"

ALGOS = ["AC", "PPO", "SAC"]
ALGO_DIR = {"AC": "ac", "PPO": "ppo", "SAC": "sac"}
CONDITIONS = [
    ("Informative", "informative_lang"),
    ("Vague", "vague_lang"),
    ("No language", "no_lang"),
]
COLORS = {
    "AC": "#1f4e79",
    "PPO": "#d47a00",
    "SAC": "#4c6f44",
}


def load_compare(algo: str) -> dict[str, dict[str, float]]:
    path = OUT / f"sg_eval_{ALGO_DIR[algo]}" / "compare.csv"
    with path.open(newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            rows[row["setting"]] = {
                "mean_total_cost": float(row["mean_total_cost"]),
                "std_total_cost": float(row["std_total_cost"]),
            }
    return rows


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    data = {algo: load_compare(algo) for algo in ALGOS}
    labels = [label for label, _ in CONDITIONS]
    keys = [key for _, key in CONDITIONS]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.labelsize": 14,
            "legend.fontsize": 13,
            "xtick.labelsize": 13,
            "ytick.labelsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.1), constrained_layout=True)
    x = np.arange(len(keys))
    width = 0.24
    offsets = np.linspace(-width, width, len(ALGOS))

    for offset, algo in zip(offsets, ALGOS):
        means = np.array([data[algo][key]["mean_total_cost"] for key in keys])
        stds = np.array([data[algo][key]["std_total_cost"] for key in keys])
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=3.5,
            color=COLORS[algo],
            edgecolor="white",
            linewidth=0.9,
            label=algo,
            alpha=0.96,
        )

    ax.set_ylabel("Mean total cost")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", alpha=0.24, linewidth=0.8)
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.14))

    out = FIG / "sg_cost_main.png"
    fig.savefig(out, dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
