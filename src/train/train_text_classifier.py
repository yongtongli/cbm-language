"""Train the Voyage-3 text classifier and estimate T_bel. Requires VOYAGE_API_KEY.

Accuracy/ECE are reported on a held-out split for diagnostics only; the saved
model is refit on all labeled data.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from text_voyage import TextVoyage, TYPE_ORDER

_DATASET = Path(__file__).resolve().parent.parent.parent / "data"
DEFAULT_LABELED = str(_DATASET / "sg_trajectories.csv")


def load_labeled(path: Path):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            txt = str(row.get("alarm_text", "")).strip()
            lbl = (
                str(row.get("state", row.get("type", "")))
                .strip()
                .lower()
                .replace(" ", "")
                .replace("_", "")
            )
            if txt and lbl in TYPE_ORDER:
                texts.append(txt)
                labels.append(lbl)
    return texts, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default=DEFAULT_LABELED)
    ap.add_argument(
        "--traj_csv",
        default=None,
        help="CSV with trajectory_id/step columns for T_bel estimation. "
        "Defaults to --labeled if not set.",
    )
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument(
        "--test_ratio",
        type=float,
        default=0.2,
        help="Fraction of data held out for diagnostic evaluation.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--voyage_model",
        default="voyage-3",
        help="Voyage embedding model name.",
    )
    args = ap.parse_args()

    texts, labels = load_labeled(Path(args.labeled))
    print(f"Loaded {len(texts)} samples from {args.labeled}")
    for lbl in TYPE_ORDER:
        print(f"  {lbl}: {labels.count(lbl)}")

    print(f"\n[Classifier] Voyage AI embedding  (model={args.voyage_model})")

    texts_train, texts_test, labels_train, labels_test = train_test_split(
        texts,
        labels,
        test_size=args.test_ratio,
        stratify=labels,
        random_state=args.seed,
    )
    print(f"\nDiagnostic split: {len(texts_train)} train / {len(texts_test)} test")

    def _make_model():
        return TextVoyage(voyage_model=args.voyage_model, clf_C=args.C)

    diag_model = _make_model()
    diag_model.fit(texts_train, labels_train)
    acc = diag_model.accuracy(texts_test, labels_test)
    ece, ece_per = diag_model.expected_calibration_error(texts_test, labels_test)
    print(f"  Accuracy : {acc*100:.1f}%")
    print(f"  ECE (macro): {ece:.4f}")
    for lbl, v in ece_per.items():
        print(f"    {lbl}: {v:.4f}")

    print("\n--- Final model (all data) ---")
    final_model = _make_model()
    final_model.fit(texts, labels)
    print("  Trained on all data.")

    examples = [
        ("Motion profile executed as programmed; sensor states consistent.", "type1"),
        ("Axis current draw elevated compared to recent operating window.", "type2"),
        ("Chuck extension sequence incomplete after command execution.", "type3"),
        ("Lost communication with motion controller; operation stopped.", "type4"),
    ]
    print("\nSanity check:")
    for text, true_lbl in examples:
        p = final_model.predict_proba(text)
        pred = final_model.predict(text)
        mark = "✓" if pred == true_lbl else "✗"
        print(
            f"  {mark} [{true_lbl}] pred={pred}  "
            f"p1={p['type1']:.2f} p2={p['type2']:.2f} "
            f"p3={p['type3']:.2f} p4={p['type4']:.2f}"
        )

    save_path = Path(args.outdir) / "text_voyage_model.joblib"
    final_model.save(save_path)
    print(f"\nSaved: {save_path}")

    traj_csv = args.traj_csv if args.traj_csv else args.labeled
    print(f"\nEstimating T_bel (classifier soft counts, labels ignored): {traj_csv}")
    from env import compute_t_bel_from_unlabeled, save_t_bel

    t_bel = compute_t_bel_from_unlabeled(Path(traj_csv), save_path)
    t_bel_path = Path(args.outdir) / "t_bel_run.csv"
    save_t_bel(t_bel, t_bel_path)
    print(f"Saved T_bel: {t_bel_path}")


if __name__ == "__main__":
    main()
