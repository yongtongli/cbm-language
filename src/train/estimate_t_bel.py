"""Estimate T_bel by continuous-emission Baum-Welch from the ordered labeled trajectories
(state labels are not read) under a fitted emission model, and save it.

    python src/train/estimate_t_bel.py --labeled data/sg_trajectories.csv \
        --emission_model outputs/sg_model/student_em.joblib --out outputs/sg_model/t_bel.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse

import numpy as np

from env import compute_t_bel_from_unlabeled, save_t_bel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--emission_model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = compute_t_bel_from_unlabeled(Path(a.labeled), Path(a.emission_model))
    save_t_bel(t, Path(a.out))
    print(np.round(t, 3))


if __name__ == "__main__":
    main()
