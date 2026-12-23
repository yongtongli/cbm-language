"""State-conditional emission models p(x | s) for text reports.

A report o is embedded with Voyage and projected by PCA, x = PCA(f(o)). The belief filter
uses log p(x | s) for the four degradation states. Three model families are available.

tied_student (main method)
    Multivariate Student-t with state means mu_s and a shared shape matrix Sigma. With
    state_scale=True (EM only), state s has scale matrix c_s Sigma, with the c_s
    normalized to geometric mean 1. The heavy tails keep the filter from becoming
    overconfident on reports far from every state.

tied_gaussian (baseline)
    N(mu_s, Sigma) with one covariance for all states, estimated with Ledoit-Wolf shrinkage.

gmm (baseline)
    A separate Gaussian mixture for each state.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import joblib
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


TYPE_ORDER = ["type1", "type2", "type3", "type4"]
EMISSIONS = ("tied_gaussian", "tied_student", "gmm")
_BATCH_SIZE = 128
_MODEL_TYPE = "text_emission_v2"
_LEGACY_GMM_TYPE = "text_gmm_emission_v1"


def normalize_label(label: str) -> str:
    value = str(label).strip().lower().replace(" ", "").replace("_", "")
    if value not in TYPE_ORDER:
        raise ValueError(f"unsupported state label: {label}")
    return value


class TextEmissionModel:
    """Frozen Voyage embeddings + global PCA + state-conditional density."""

    def __init__(
        self,
        emission: str = "tied_gaussian",
        voyage_model: str = "voyage-3",
        pca_dim: int = 128,
        n_components: int = 4,
        covariance_type: str = "diag",
        reg_covar: float = 1e-4,
        random_state: int = 42,
        nu: float = 5.0,
        fit_method: str = "moment",
        state_scale: bool = False,
        state_nu: bool = False,
    ):
        if emission not in EMISSIONS:
            raise ValueError(f"unsupported emission: {emission}")
        if covariance_type not in {"full", "tied", "diag", "spherical"}:
            raise ValueError(f"unsupported covariance_type: {covariance_type}")
        self.emission = emission
        self.voyage_model = voyage_model
        self.pca_dim = int(pca_dim)
        self.n_components = int(n_components)  # gmm only
        self.covariance_type = covariance_type  # gmm only
        self.reg_covar = float(reg_covar)  # gmm only
        self.random_state = int(random_state)
        self.nu = float(nu)  # tied_student only
        if fit_method not in ("moment", "em"):
            raise ValueError(f"unsupported fit_method: {fit_method}")
        self.fit_method = fit_method  # tied_student only
        if state_scale and not (emission == "tied_student" and fit_method == "em"):
            raise ValueError(
                "state_scale requires emission='tied_student' and fit_method='em'"
            )
        self.state_scale = bool(state_scale)  # Sigma_s = c_s Sigma
        if state_nu and not (emission == "tied_student" and fit_method == "em"):
            raise ValueError(
                "state_nu requires emission='tied_student' and fit_method='em'"
            )
        self.state_nu = bool(state_nu)  # per-state nu, fitted by ECME
        self.labels = TYPE_ORDER.copy()

        self._cache: Dict[str, np.ndarray] = {}
        self._client_obj = None
        self._pca: Optional[PCA] = None
        self._gmms: List[GaussianMixture] = []  # gmm
        self._means: Optional[np.ndarray] = None  # tied_gaussian, (4, d)
        self._cov: Optional[np.ndarray] = None  # tied_gaussian, (d, d)
        self._scale = np.ones(len(TYPE_ORDER))  # c_s (all 1 unless state_scale)
        self._nu = np.full(len(TYPE_ORDER), self.nu)  # nu_s (all nu unless state_nu)
        self._chol = None
        self._logdet = 0.0
        self.fitted = False

    # ---- embeddings ---------------------------------------------------------

    def import_embedding_cache(self, path: Path) -> int:
        """Import only embeddings from a cache or a fitted artifact."""
        payload = joblib.load(Path(path))
        cache = payload.get("cache", {})
        for text, embedding in cache.items():
            self._cache[str(text)] = np.asarray(embedding, dtype=np.float32)
        if payload.get("voyage_model"):
            self.voyage_model = str(payload["voyage_model"])
        return len(cache)

    def _client(self):
        if self._client_obj is None:
            try:
                import voyageai
            except ImportError as exc:
                raise ImportError("Install voyageai to embed uncached text") from exc
            api_key = os.environ.get("VOYAGE_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "Text is missing from the embedding cache and VOYAGE_API_KEY is not set."
                )
            self._client_obj = voyageai.Client(api_key=api_key)
        return self._client_obj

    def _embed_batch(self, texts: Iterable[str]) -> np.ndarray:
        texts = [str(text) for text in texts]
        missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
        if missing:
            client = self._client()
            for start in range(0, len(missing), _BATCH_SIZE):
                chunk = missing[start : start + _BATCH_SIZE]
                response = client.embed(
                    chunk, model=self.voyage_model, input_type="document"
                )
                for text, embedding in zip(chunk, response.embeddings):
                    self._cache[text] = np.asarray(embedding, dtype=np.float32)
        if not texts:
            raise ValueError("cannot embed an empty text collection")
        return np.stack([self._cache[text] for text in texts]).astype(np.float64)

    def preload_cache(self, texts: Iterable[str]) -> None:
        texts = list(texts)
        if texts:
            self._embed_batch(texts)

    def has_cached_embedding(self, text: str) -> bool:
        """Whether inference can run for ``text`` without an API request."""
        return str(text) in self._cache

    # ---- fitting ------------------------------------------------------------

    def fit(self, texts: List[str], labels: List[str]) -> "TextEmissionModel":
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty and have equal length")
        y = np.asarray([TYPE_ORDER.index(normalize_label(label)) for label in labels])
        if set(y.tolist()) != set(range(len(TYPE_ORDER))):
            raise ValueError("training data must contain all four states")

        embeddings = self._embed_batch(texts)
        max_dim = min(embeddings.shape[0] - 1, embeddings.shape[1])
        actual_dim = min(self.pca_dim, max_dim)
        if actual_dim < 1:
            raise ValueError("not enough observations to fit PCA")
        self._pca = PCA(n_components=actual_dim, random_state=self.random_state)
        projected = self._pca.fit_transform(embeddings)

        if self.emission in ("tied_gaussian", "tied_student"):
            self._fit_tied_gaussian(projected, y)
        else:
            self._fit_gmm(projected, y)
        self.fitted = True
        return self

    def _fit_tied_gaussian(self, x: np.ndarray, y: np.ndarray) -> None:
        self._scale = np.ones(len(TYPE_ORDER))
        self._means = np.stack([x[y == s].mean(axis=0) for s in range(len(TYPE_ORDER))])
        residuals = x - self._means[y]
        self._cov = LedoitWolf(assume_centered=True).fit(residuals).covariance_
        if self.emission == "tied_student" and self.fit_method == "em":
            self._fit_student_em(x, y)
        self._factorize()

    @staticmethod
    def _fit_nu(q: np.ndarray, d: int, lo: float = 0.5, hi: float = 1000.0) -> float:
        """ML degrees of freedom of a d-variate t given q_i = (z_i - mu)'(c Sigma)^{-1}(z_i - mu)."""
        n = len(q)

        def nll(log_nu):
            nu = np.exp(log_nu)
            return -(
                n * (gammaln((nu + d) / 2.0) - gammaln(nu / 2.0) - 0.5 * d * np.log(nu))
                - 0.5 * (nu + d) * np.sum(np.log1p(q / nu))
            )

        return float(
            np.exp(
                minimize_scalar(
                    nll,
                    bounds=(np.log(lo), np.log(hi)),
                    method="bounded",
                    options={"xatol": 1e-6},
                ).x
            )
        )

    def _fit_student_em(
        self, x: np.ndarray, y: np.ndarray, max_iter: int = 2000, tol: float = 1e-9
    ) -> None:
        """EM for the tied Student-t, started from the moment estimates.

        E-step: w_i = (nu + d) / (nu + m_i / c_{y_i}), where m_i is the squared Mahalanobis
        distance of z_i to its state mean under Sigma.
        M-step: weighted state means, then c_s = mean_{i in s}(w_i m_i) / d rescaled to
        geometric mean 1 (only with state_scale), then Sigma from the weighted within-state
        scatter with Ledoit-Wolf shrinkage. With state_nu, an ECME step also refits each
        nu_s (Liu and Rubin, 1995).
        """
        d, K = x.shape[1], len(TYPE_ORDER)
        mu, cov, c, nu = self._means, self._cov, np.ones(K), np.full(K, self.nu)
        for _ in range(max_iter):
            inv = np.linalg.inv(cov)
            r = x - mu[y]
            w = (nu[y] + d) / (nu[y] + np.einsum("ij,jk,ik->i", r, inv, r) / c[y])
            mu_new = np.stack(
                [
                    (w[y == s, None] * x[y == s]).sum(0) / w[y == s].sum()
                    for s in range(K)
                ]
            )
            r = x - mu_new[y]
            c_new = c
            if self.state_scale:
                m0 = np.einsum("ij,jk,ik->i", r, inv, r)
                c_new = np.array(
                    [np.mean(w[y == s] * m0[y == s]) / d for s in range(K)]
                )
                c_new = c_new / np.exp(np.log(c_new).mean())
            weighted = r * np.sqrt(w / c_new[y])[:, None]
            cov_new = LedoitWolf(assume_centered=True).fit(weighted).covariance_
            nu_new = nu
            if self.state_nu:
                q = np.einsum("ij,jk,ik->i", r, np.linalg.inv(cov_new), r) / c_new[y]
                nu_new = np.array([self._fit_nu(q[y == s], d) for s in range(K)])
            done = (
                max(
                    np.abs(mu_new - mu).max(),
                    np.abs(cov_new - cov).max(),
                    np.abs(c_new - c).max(),
                )
                < tol
                and np.abs(np.log(nu_new / nu)).max() < 1e-5
            )
            mu, cov, c, nu = mu_new, cov_new, c_new, nu_new
            if done:
                break
        self._means, self._cov, self._scale, self._nu = mu, cov, c, nu

    def _factorize(self) -> None:
        self._chol = cho_factor(self._cov, lower=True)
        self._logdet = 2.0 * float(np.sum(np.log(np.diag(self._chol[0]))))

    def _fit_gmm(self, x: np.ndarray, y: np.ndarray) -> None:
        self._gmms = []
        for state_idx, state_name in enumerate(TYPE_ORDER):
            state_x = x[y == state_idx]
            components = min(self.n_components, len(state_x))
            if components < 1:
                raise ValueError(f"no training observations for {state_name}")
            gmm = GaussianMixture(
                n_components=components,
                covariance_type=self.covariance_type,
                reg_covar=self.reg_covar,
                n_init=3,
                max_iter=300,
                random_state=self.random_state + state_idx,
            )
            gmm.fit(state_x)
            self._gmms.append(gmm)

    # ---- inference ----------------------------------------------------------

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        if not self.fitted or self._pca is None:
            raise RuntimeError("emission model is not fitted")
        return self._pca.transform(self._embed_batch(texts))

    def log_likelihood_batch(self, texts: Iterable[str]) -> np.ndarray:
        """Return log p(x | state) with shape (n_texts, 4)."""
        x = self.transform(texts)
        if self.emission == "gmm":
            return np.column_stack([gmm.score_samples(x) for gmm in self._gmms])
        d = x.shape[1]
        out = np.empty((len(x), len(TYPE_ORDER)), dtype=np.float64)
        for s, mean in enumerate(self._means):
            diff = x - mean
            out[:, s] = np.sum(diff * cho_solve(self._chol, diff.T).T, axis=1)
        if self.emission == "tied_student":
            nu, c = self._nu, self._scale
            const = (
                gammaln((nu + d) / 2.0)
                - gammaln(nu / 2.0)
                - 0.5 * d * np.log(nu * np.pi)
                - 0.5 * self._logdet
                - 0.5 * d * np.log(c)
            )  # log det(c_s Sigma)
            return const - 0.5 * (nu + d) * np.log1p(out / (nu * c))
        return -0.5 * (d * np.log(2.0 * np.pi) + self._logdet) - 0.5 * out

    def log_likelihood(self, text: str) -> np.ndarray:
        # Cached per text, since rollouts draw from a finite pool.
        memo = self.__dict__.setdefault("_memo", {})
        if text not in memo:
            memo[text] = self.log_likelihood_batch([text])[0]
        return memo[text]

    def posterior_batch(
        self, texts: Iterable[str], prior: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Posterior under a given prior, for diagnostics. The filter uses log_likelihood."""
        log_lik = self.log_likelihood_batch(texts)
        if prior is None:
            prior = np.ones(4, dtype=np.float64) / 4.0
        prior = np.asarray(prior, dtype=np.float64)
        if prior.shape != (4,) or np.any(prior < 0) or prior.sum() <= 0:
            raise ValueError("prior must be a non-negative length-four vector")
        log_joint = log_lik + np.log(np.maximum(prior / prior.sum(), 1e-300))
        log_joint -= log_joint.max(axis=1, keepdims=True)
        posterior = np.exp(log_joint)
        return posterior / posterior.sum(axis=1, keepdims=True)

    def mahalanobis(self, x: np.ndarray, states: np.ndarray) -> np.ndarray:
        """(z - mu_s)' (c_s Sigma)^{-1} (z - mu_s) for projected x and state indices."""
        diff = x - self._means[states]
        return (
            np.sum(diff * cho_solve(self._chol, diff.T).T, axis=1) / self._scale[states]
        )

    def predict(self, text: str) -> str:
        return TYPE_ORDER[int(np.argmax(self.log_likelihood(text)))]

    # ---- persistence --------------------------------------------------------

    def save(self, path: Path) -> None:
        if not self.fitted:
            raise RuntimeError("emission model is not fitted")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_type": _MODEL_TYPE,
                "emission": self.emission,
                "voyage_model": self.voyage_model,
                "pca_dim": self.pca_dim,
                "n_components": self.n_components,
                "covariance_type": self.covariance_type,
                "reg_covar": self.reg_covar,
                "random_state": self.random_state,
                "nu": self.nu,
                "fit_method": self.fit_method,
                "state_scale": self.state_scale,
                "scale": self._scale,
                "state_nu": self.state_nu,
                "nu_s": self._nu,
                "pca": self._pca,
                "gmms": self._gmms,
                "means": self._means,
                "cov": self._cov,
                "cache": self._cache,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "TextEmissionModel":
        payload = joblib.load(Path(path))
        model_type = payload.get("model_type")
        if model_type not in {_MODEL_TYPE, _LEGACY_GMM_TYPE}:
            raise ValueError(f"not a text-emission artifact: {path}")
        model = cls(
            emission=payload.get("emission", "gmm"),
            voyage_model=payload["voyage_model"],
            pca_dim=payload["pca_dim"],
            n_components=payload["n_components"],
            covariance_type=payload["covariance_type"],
            reg_covar=payload["reg_covar"],
            random_state=payload["random_state"],
            nu=payload.get("nu", 5.0),
            fit_method=payload.get("fit_method", "moment"),
            state_scale=payload.get("state_scale", False),
            state_nu=payload.get("state_nu", False),
        )
        model._scale = np.asarray(
            payload.get("scale", np.ones(len(TYPE_ORDER))), dtype=np.float64
        )
        model._nu = np.asarray(
            payload.get("nu_s", np.full(len(TYPE_ORDER), model.nu)), dtype=np.float64
        )
        model._pca = payload["pca"]
        model._gmms = payload.get("gmms", [])
        if model.emission in ("tied_gaussian", "tied_student"):
            model._means = payload["means"]
            model._cov = payload["cov"]
            model._factorize()
        model._cache = {
            str(text): np.asarray(embedding, dtype=np.float32)
            for text, embedding in payload.get("cache", {}).items()
        }
        model.fitted = True
        return model
