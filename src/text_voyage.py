"""
Voyage AI embedding + LogisticRegression text classifier.

Requires VOYAGE_API_KEY and `pip install voyageai`.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

TYPE_ORDER = ["type1", "type2", "type3", "type4"]
_BATCH_SIZE = 128  # max texts per Voyage API call


def _normalize_label(label: str) -> str:
    s = str(label).strip().lower().replace(" ", "").replace("_", "")
    if s in TYPE_ORDER:
        return s
    raise ValueError(f"unsupported label: {label}")


class TextVoyage:
    def __init__(self, voyage_model: str = "voyage-3", clf_C: float = 1.0, cv: int = 5):
        self.voyage_model = voyage_model
        self.clf_C = clf_C
        self.cv = cv
        self.labels = TYPE_ORDER.copy()
        self._clf = None
        self._cache: Dict[str, np.ndarray] = {}
        self._vo = None
        self.fitted = False

    def _client(self):
        if self._vo is None:
            try:
                import voyageai
            except ImportError:
                raise ImportError("Run: pip install -U voyageai")
            api_key = os.environ.get("VOYAGE_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "Set VOYAGE_API_KEY environment variable before using TextVoyage."
                )
            self._vo = voyageai.Client(api_key=api_key)
        return self._vo

    def _embed_batch(self, texts: List[str]) -> np.ndarray:
        missing_idx = [i for i, t in enumerate(texts) if t not in self._cache]
        missing_texts = [texts[i] for i in missing_idx]

        if missing_texts:
            vo = self._client()
            embeddings = []
            for start in range(0, len(missing_texts), _BATCH_SIZE):
                chunk = missing_texts[start : start + _BATCH_SIZE]
                res = vo.embed(chunk, model=self.voyage_model, input_type="document")
                embeddings.extend(res.embeddings)
            for i, emb in zip(missing_idx, embeddings):
                self._cache[texts[i]] = np.array(emb, dtype=np.float32)

        return np.stack([self._cache[t] for t in texts], axis=0).astype(np.float32)

    def _embed_one(self, text: str) -> np.ndarray:
        if text not in self._cache:
            self._embed_batch([text])
        return self._cache[text]

    def preload_cache(self, texts: List[str]) -> None:
        """Embed all texts up front so RL rollouts never trigger API calls."""
        uncached = [t for t in texts if t not in self._cache]
        if uncached:
            print(
                f"[TextVoyage] Pre-embedding {len(uncached)} texts "
                f"({len(texts) - len(uncached)} already cached)…"
            )
            self._embed_batch(uncached)
            print(f"[TextVoyage] Cache size: {len(self._cache)}")

    def fit(
        self,
        texts: List[str],
        labels: List[str],
        cal_texts: Optional[List[str]] = None,
        cal_labels: Optional[List[str]] = None,
    ) -> "TextVoyage":
        """cal_texts/cal_labels are currently unused."""
        print(f"[TextVoyage] Embedding {len(texts)} training texts…")
        X_train = self._embed_batch(texts)
        y_train = [_normalize_label(l) for l in labels]

        self._clf = LogisticRegression(
            C=self.clf_C, max_iter=2000, multi_class="multinomial", solver="lbfgs"
        )
        self._clf.fit(X_train, y_train)

        self.fitted = True
        return self

    def predict_proba(self, text: str) -> Dict[str, float]:
        if not self.fitted:
            raise RuntimeError("model is not fitted")
        emb = self._embed_one(text).reshape(1, -1)
        proba = self._clf.predict_proba(emb)[0]
        cls = list(self._clf.classes_)
        p = {c: float(proba[i]) for i, c in enumerate(cls)}
        return {lbl: p.get(lbl, 0.0) for lbl in self.labels}

    def predict(self, text: str) -> str:
        p = self.predict_proba(text)
        return max(self.labels, key=lambda k: p[k])

    def expected_calibration_error(
        self,
        texts: List[str],
        labels: List[str],
        n_bins: int = 10,
    ) -> Tuple[float, Dict[str, float]]:
        """Macro-averaged Expected Calibration Error (ECE)."""
        if not self.fitted:
            raise RuntimeError("model is not fitted")
        X = self._embed_batch(texts)
        proba_mat = self._clf.predict_proba(X)
        cls_order = list(self._clf.classes_)
        y_true = np.array([_normalize_label(l) for l in labels])

        ece_per_class = {}
        for lbl in TYPE_ORDER:
            if lbl not in cls_order:
                ece_per_class[lbl] = 0.0
                continue
            idx = cls_order.index(lbl)
            conf = proba_mat[:, idx]
            binary_y = (y_true == lbl).astype(float)
            bins = np.linspace(0.0, 1.0, n_bins + 1)
            ece = 0.0
            n = len(conf)
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (conf >= lo) & (conf < hi)
                if mask.sum() == 0:
                    continue
                ece += (mask.sum() / n) * abs(binary_y[mask].mean() - conf[mask].mean())
            ece_per_class[lbl] = float(ece)

        ece_macro = float(np.mean(list(ece_per_class.values())))
        return ece_macro, ece_per_class

    def accuracy(self, texts: List[str], labels: List[str]) -> float:
        preds = [self.predict(t) for t in texts]
        y = [_normalize_label(l) for l in labels]
        return float(np.mean([p == t for p, t in zip(preds, y)]))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "clf": self._clf,
                "cache": self._cache,
                "voyage_model": self.voyage_model,
                "clf_C": self.clf_C,
                "cv": self.cv,
                "fitted": self.fitted,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "TextVoyage":
        payload = joblib.load(Path(path))
        m = cls(
            voyage_model=payload["voyage_model"],
            clf_C=payload["clf_C"],
            cv=payload.get("cv", 5),
        )
        m._clf = payload["clf"]
        m._cache = payload.get("cache", {})
        m.fitted = payload["fitted"]
        return m
