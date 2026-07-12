"""Overlay training curves (policy loss, entropy) from multiple train_log.csv runs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def col(rows, key):
    return [float(r[key]) for r in rows if key in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dirs", nargs="+", required=True, help="run directories, each containing a train_log.csv"
    )
    ap.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="display label for each directory, same order as --dirs",
    )
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    if len(args.dirs) != len(args.labels):
        raise ValueError("--dirs and --labels must have the same length")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    runs = []
    for d, label in zip(args.dirs, args.labels):
        rows = read_csv(Path(d) / "train_log.csv")
        runs.append((label, rows))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, rows in runs:
        axes[0].plot(col(rows, "pi_loss"), label=label)
        if any("entropy" in r for r in rows):
            axes[1].plot(col(rows, "entropy"), label=label)

    axes[0].set_title("Policy Loss")
    axes[0].set_xlabel("training step")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Entropy")
    axes[1].set_xlabel("training step")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig_path = outdir / "train_curves_overview.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"saved: {fig_path}")


if __name__ == "__main__":
    main()
