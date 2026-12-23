"""Fit the generative text-emission model p(x | state) on labeled reports."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import csv

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from text_emission import EMISSIONS, TYPE_ORDER, TextEmissionModel, normalize_label


ROOT_DATASET = Path(__file__).resolve().parent.parent.parent / "data"


def load_labeled(path: Path):
    texts, labels, groups = [], [], []
    with path.open(newline="", encoding="utf-8") as handle:
        for row_idx, row in enumerate(csv.DictReader(handle)):
            text = str(row.get("alarm_text", "")).strip()
            raw_label = row.get("state", row.get("type", ""))
            try:
                label = normalize_label(raw_label)
            except ValueError:
                continue
            if not text:
                continue
            texts.append(text)
            labels.append(label)
            groups.append(str(row.get("trajectory_id", f"row-{row_idx}")))
    return texts, labels, groups


def load_pool_texts(paths):
    texts = []
    for path in paths:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                text = str(row.get("alarm_text", "")).strip()
                if text:
                    texts.append(text)
    return list(dict.fromkeys(texts))


def stratified_subsample(texts, labels, n, seed):
    """Keep n labelled observations, stratified by state (labelled-sample-size study)."""
    if n is None or n >= len(texts):
        return texts, labels
    from sklearn.model_selection import train_test_split

    idx, _ = train_test_split(
        np.arange(len(texts)), train_size=n, stratify=labels, random_state=seed
    )
    return [texts[i] for i in idx], [labels[i] for i in idx]


def make_model(args) -> TextEmissionModel:
    model = TextEmissionModel(
        emission=args.emission,
        nu=args.nu,
        fit_method=args.fit,
        state_scale=args.state_scale and args.emission == "tied_student" and args.fit == "em",
        state_nu=args.state_nu,
        voyage_model=args.voyage_model,
        pca_dim=args.pca_dim,
        n_components=args.components,
        covariance_type=args.covariance_type,
        reg_covar=args.reg_covar,
        random_state=args.seed,
    )
    if args.embedding_cache and Path(args.embedding_cache).exists():
        count = model.import_embedding_cache(Path(args.embedding_cache))
        print(f"Imported {count:,} cached embeddings from {args.embedding_cache}")
    return model


def diagnostics(model: TextEmissionModel, texts, labels) -> None:
    y = np.asarray([TYPE_ORDER.index(label) for label in labels])
    log_lik = model.log_likelihood_batch(texts)
    posterior = model.posterior_batch(texts)
    prediction = posterior.argmax(axis=1)
    accuracy = float(np.mean(prediction == y))
    nll = float(-np.mean(np.log(np.maximum(posterior[np.arange(len(y)), y], 1e-300))))
    one_hot = np.eye(4)[y]
    brier = float(np.mean(np.sum((posterior - one_hot) ** 2, axis=1)))
    conditional_nll = float(-np.mean(log_lik[np.arange(len(y)), y]))
    print(f"  accuracy        : {accuracy * 100:.2f}%")
    print(f"  posterior NLL   : {nll:.6f}")
    print(f"  Brier score     : {brier:.6f}")
    print(f"  conditional NLL : {conditional_nll:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labeled", default=str(ROOT_DATASET / "sg_trajectories.csv"))
    parser.add_argument("--output", default="outputs/text_emission_model.joblib")
    parser.add_argument(
        "--embedding_cache", default="outputs/embedding_cache_voyage3.joblib"
    )
    parser.add_argument(
        "--precache_csv",
        action="append",
        default=[],
        help="additional rollout-pool CSV to embed and store in the final artifact; repeatable",
    )
    parser.add_argument("--emission", choices=EMISSIONS, default="tied_student")
    parser.add_argument("--voyage_model", default="voyage-3")
    parser.add_argument("--pca_dim", type=int, default=64)
    parser.add_argument("--nu", type=float, default=20.0, help="tied_student only")
    parser.add_argument(
        "--fit",
        choices=["moment", "em"],
        default="em",
        help="tied_student only: moment estimates or EM (MLE with shrinkage)",
    )
    parser.add_argument(
        "--state_scale",
        action="store_true",
        default=True,
        help="tied_student + em only: per-state scale Sigma_s = c_s Sigma (default; ignored otherwise)",
    )
    parser.add_argument(
        "--no_state_scale", dest="state_scale", action="store_false",
        help="common scale for all states (c_s = 1)",
    )
    parser.add_argument(
        "--state_nu",
        action="store_true",
        help="tied_student EM only: estimate nu per state (ECME); --nu is the start value",
    )
    parser.add_argument("--components", type=int, default=4, help="gmm only")
    parser.add_argument(
        "--covariance_type",
        choices=["full", "tied", "diag", "spherical"],
        default="diag",
        help="gmm only",
    )
    parser.add_argument("--reg_covar", type=float, default=1e-4, help="gmm only")
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n_labeled",
        type=int,
        default=None,
        help="fit on a stratified subsample of this many labelled texts",
    )
    parser.add_argument("--subsample_seed", type=int, default=0)
    parser.add_argument("--skip_diagnostics", action="store_true")
    args = parser.parse_args()

    texts, labels, groups = load_labeled(Path(args.labeled))
    print(f"Loaded {len(texts):,} observations from {args.labeled}")
    for label in TYPE_ORDER:
        print(f"  {label}: {labels.count(label):,}")

    if not args.skip_diagnostics:
        split = GroupShuffleSplit(
            n_splits=1, test_size=args.test_ratio, random_state=args.seed
        )
        train_idx, test_idx = next(split.split(texts, labels, groups))
        train_texts = [texts[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        test_texts = [texts[i] for i in test_idx]
        test_labels = [labels[i] for i in test_idx]

        print(
            f"\nTrajectory-grouped diagnostic split: {len(train_idx)} train / {len(test_idx)} test"
        )
        diagnostic_model = make_model(args).fit(train_texts, train_labels)
        diagnostics(diagnostic_model, test_texts, test_labels)

    texts, labels = stratified_subsample(
        texts, labels, args.n_labeled, args.subsample_seed
    )
    print(f"\nFitting final emission model on {len(texts):,} observations...")
    final_model = make_model(args).fit(texts, labels)
    if args.precache_csv:
        pool_texts = load_pool_texts(args.precache_csv)
        print(f"Pre-caching {len(pool_texts):,} rollout texts...")
        final_model.preload_cache(pool_texts)
    final_model.save(Path(args.output))
    print(f"Saved {args.emission} emission model: {args.output}")


if __name__ == "__main__":
    main()
