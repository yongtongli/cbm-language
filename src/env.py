"""POMDP simulator and Bayesian belief filter.

The observation model is a generative emission density p(x | latent state), where x is the
PCA-projected Voyage embedding of a report (text_emission.py; tied Student-t in the main
method, with Gaussian and GMM baselines).
  obs = [b(4), τ(1)]  →  obs_dim = 5

Two distinct transition matrices:
  T_sim  — ground-truth run-action matrix from the labeled trajectories.
            Used ONLY by the simulator (HandlerOnlineEnv) to generate
            trajectories.
  T_bel  — estimated run-action matrix via full Baum-Welch EM.
            Used ONLY by BeliefEnv for the prediction step of
            the Bayesian belief filter.
"""

import csv
import os
from pathlib import Path

import numpy as np

from text_emission import TextEmissionModel


def load_text_model(path):
    """Load a fitted generative emission model."""
    return TextEmissionModel.load(Path(path))


# ---------------------------------------------------------------------------
# Simulation environment
# ---------------------------------------------------------------------------


def normalize_prob(x: np.ndarray):
    s = float(np.sum(x))
    if s <= 1e-12:
        return np.ones_like(x) / len(x)
    return x / s


def _build_transition_tensor(t_run: np.ndarray):
    t = np.zeros((2, 4, 4), dtype=np.float32)
    t[0] = t_run
    t[1] = np.array(
        [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32
    )
    return t


def load_text_pools_from_expert(expert_csv: Path):
    _type_to_idx = {"type1": 0, "type2": 1, "type3": 2, "type4": 3}
    pools = {0: [], 1: [], 2: [], 3: []}
    with expert_csv.open(newline="", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            txt = str(row.get("alarm_text", "")).strip()
            typ = (
                str(row.get("state", row.get("type", "")))
                .strip()
                .lower()
                .replace(" ", "")
                .replace("_", "")
            )
            if txt and typ in _type_to_idx:
                pools[_type_to_idx[typ]].append(txt)
    defaults = {
        0: ["system healthy and stable"],
        1: ["minor warning signs observed"],
        2: ["degradation clearly visible"],
        3: ["critical failure risk high"],
    }
    for i in range(4):
        if not pools[i]:
            pools[i] = defaults[i]
    return pools


def failure_persists_default() -> bool:
    """Failure model, set for a whole run by the environment variable CBM_FAILURE_MODEL:
    "detected" (default): a failure is charged c_f once, detected, and the system restored;
    "persist": the failure state persists, charging c_f per period, until maintenance, and
    is observed only through the reports."""
    model = os.environ.get("CBM_FAILURE_MODEL", "detected")
    if model not in ("detected", "persist"):
        raise ValueError(f"CBM_FAILURE_MODEL={model!r}")
    return model == "persist"


class HandlerOnlineEnv:
    def __init__(
        self,
        t_run,
        text_pools,
        c_maintenance=100.0,
        c_failure=500.0,
        seed=42,
        failure_persists=None,
        report_noise=0.0,
    ):
        self.rng = np.random.default_rng(seed)
        # report_noise: with this probability a report is drawn from the pool of a uniformly
        # chosen non-failure state, independently of the true state (BeliefEnv then uses the
        # matching mixture likelihood).
        self.report_noise = float(report_noise)
        self.failure_persists = (
            failure_persists_default()
            if failure_persists is None
            else bool(failure_persists)
        )
        self.t_run = np.array(t_run, dtype=np.float32)
        self.T = _build_transition_tensor(self.t_run)
        self.text_pools = text_pools
        self.c_maintenance = float(c_maintenance)
        self.c_failure = float(c_failure)
        self.state = 0

    def _sample_text(self, state):
        if self.report_noise > 0 and self.rng.random() < self.report_noise:
            state = int(self.rng.integers(0, 3))
        pool = self.text_pools[int(state)]
        return pool[int(self.rng.integers(0, len(pool)))]

    def reset(self, init_state=0):
        self.state = int(init_state)
        return self.state, self._sample_text(self.state)

    def step(self, action):
        action = int(action)
        if self.failure_persists:
            # C(s, a) = c_f in the failure state for either action; only maintenance
            # restores the system.
            cost = (
                self.c_failure
                if self.state == 3
                else self.c_maintenance if action == 1 else 0.0
            )
            if action == 1:
                next_state = 0
            elif self.state == 3:
                next_state = 3
            else:
                next_state = int(self.rng.choice(4, p=self.t_run[self.state]))
        elif self.state == 3:
            cost, next_state = self.c_failure, 0
        elif action == 1:
            cost, next_state = self.c_maintenance, 0
        else:
            cost = 0.0
            next_state = int(self.rng.choice(4, p=self.t_run[self.state]))
        self.state = next_state
        return next_state, self._sample_text(next_state), cost, False


# ---------------------------------------------------------------------------
# Default data paths
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATASET = _REPO_ROOT / "data"
DEFAULT_LABELED = str(_DATASET / "sg_trajectories.csv")
DEFAULT_UNLABELED = str(_DATASET / "sg_trajectories.csv")
DEFAULT_EXPERT = str(_DATASET / "sg_informative.csv")
DEFAULT_VAGUE_POOL = str(_DATASET / "sg_vague.csv")
DEFAULT_EMISSION_MODEL = str(_REPO_ROOT / "outputs/sg_model/student_em.joblib")
DEFAULT_T_BEL = str(_REPO_ROOT / "outputs/sg_model/t_bel.csv")
# The vague condition reuses the main emission model and T_bel on an unseen text pool.
DEFAULT_VAGUE_EMISSION = DEFAULT_EMISSION_MODEL
DEFAULT_VAGUE_T_BEL = DEFAULT_T_BEL

TYPE_TO_IDX = {"type1": 0, "type2": 1, "type3": 2, "type4": 3}


# ---------------------------------------------------------------------------
# Ground-truth transition matrix from labeled data
# ---------------------------------------------------------------------------
def compute_transition_from_labeled(labeled_csv: Path) -> np.ndarray:
    """
    Compute the run-action (action=0) transition matrix directly from
    ground-truth state labels in the labeled trajectories.

    Each trajectory records the natural degradation sequence (no maintenance).
    Consecutive (state_i → state_{i+1}) pairs within a trajectory are counted
    and normalized to give T[i, j] = P(next=j | current=i, action=run).
    """
    # group rows by trajectory, sort by step
    trajs = {}
    with open(labeled_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tid = row["trajectory_id"]
            step = int(row["step"])
            typ = (
                row.get("state", row.get("type", ""))
                .strip()
                .lower()
                .replace(" ", "")
                .replace("_", "")
            )
            if typ not in TYPE_TO_IDX:
                continue
            trajs.setdefault(tid, []).append((step, TYPE_TO_IDX[typ]))

    counts = np.zeros((4, 4), dtype=np.float64)
    for steps in trajs.values():
        steps.sort()
        for (_, s0), (_, s1) in zip(steps, steps[1:]):
            counts[s0, s1] += 1

    # normalize rows; rows with zero counts get uniform distribution
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    t_run = (counts / row_sums).astype(np.float32)

    # failure state (index 3) is absorbing under run action by definition
    t_run[3, :] = 0.0
    t_run[3, 3] = 1.0

    print("Ground-truth transition matrix (run action):")
    print(np.round(t_run, 3))
    return t_run


# ---------------------------------------------------------------------------
# T_bel: estimated belief transition matrix from unlabeled data
# ---------------------------------------------------------------------------
def compute_t_bel_from_unlabeled(
    labeled_csv: Path,
    emission_model_path: Path,
    n_iter: int = 100,
    failure_indicator: bool = False,
) -> np.ndarray:
    """Estimate T_bel with continuous-emission Baum-Welch.

    Despite the historical argument name, state labels in the CSV are never
    read here.  The E-step consumes only the emission log likelihoods p(x_t | s_t)
    and the trajectory ordering; the M-step updates the constrained run-action
    transition matrix.

    failure_indicator=True uses the observed failure indicator as the filter does: the
    emission is 1[s=K] in failure periods and 1[s<K] p(x|s) otherwise.  Only the failure flag
    (state column == type4) is read, never the non-failure labels.
    """
    model = load_text_model(emission_model_path)
    trajectories = {}
    with open(labeled_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            trajectory_id = str(row.get("trajectory_id", "")).strip()
            step = str(row.get("step", "")).strip()
            text = str(row.get("alarm_text", "")).strip()
            failed = str(row.get("type", row.get("state", ""))).strip().endswith("4")
            if trajectory_id and step and text:
                trajectories.setdefault(trajectory_id, []).append(
                    (int(step), text, failed)
                )
    if not trajectories:
        raise ValueError(f"no ordered text trajectories found in {labeled_csv}")

    sequences = []
    for items in trajectories.values():
        items.sort()
        log_emission = model.log_likelihood_batch([text for _, text, _ in items])
        # A per-time common shift cancels in forward-backward and prevents
        # underflow when converting high-dimensional log densities to weights.
        log_emission -= log_emission.max(axis=1, keepdims=True)
        emission = np.exp(log_emission)
        if failure_indicator:
            failed = np.array([f for _, _, f in items])
            emission[failed] = [0.0, 0.0, 0.0, 1.0]
            emission[~failed, 3] = 0.0
        sequences.append(emission)

    transition = np.array(
        [
            [0.85, 0.15, 0.00, 0.00],
            [0.00, 0.85, 0.15, 0.00],
            [0.00, 0.00, 0.85, 0.15],
            [0.00, 0.00, 0.00, 1.00],
        ],
        dtype=np.float64,
    )
    start = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for iteration in range(n_iter):
        counts = np.zeros((4, 4), dtype=np.float64)
        for emission in sequences:
            length = len(emission)
            if length < 2:
                continue
            alpha = np.zeros((length, 4), dtype=np.float64)
            scales = np.ones(length, dtype=np.float64)
            alpha[0] = start * emission[0]
            scales[0] = max(alpha[0].sum(), 1e-300)
            alpha[0] /= scales[0]
            for t in range(1, length):
                alpha[t] = (alpha[t - 1] @ transition) * emission[t]
                scales[t] = max(alpha[t].sum(), 1e-300)
                alpha[t] /= scales[t]

            beta = np.ones((length, 4), dtype=np.float64)
            for t in range(length - 2, -1, -1):
                beta[t] = transition @ (emission[t + 1] * beta[t + 1])
                beta[t] /= scales[t + 1]

            for t in range(length - 1):
                xi = (
                    alpha[t][:, None]
                    * transition
                    * (emission[t + 1] * beta[t + 1])[None, :]
                )
                total = xi.sum()
                if total > 1e-300:
                    counts += xi / total

        # Weak pseudocounts keep allowed transitions numerically alive.
        counts += np.triu(np.ones((4, 4), dtype=np.float64)) * 1e-3
        for state in range(4):
            counts[state, :state] = 0.0
        counts[3] = np.array([0.0, 0.0, 0.0, max(counts[3, 3], 1.0)])
        updated = counts / counts.sum(axis=1, keepdims=True)
        delta = float(np.max(np.abs(updated - transition)))
        transition = updated
        if delta < 1e-7:
            print(
                f"Continuous-emission Baum-Welch converged in {iteration + 1} iterations"
            )
            break

    result = transition.astype(np.float32)
    print("Estimated T_bel (generative-emission Baum-Welch):")
    print(np.round(result, 3))
    return result


def load_t_bel(t_bel_csv: Path) -> np.ndarray:
    """Load a previously saved T_bel from CSV."""
    rows = []
    with open(t_bel_csv, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)  # skip header
        for row in r:
            rows.append([float(x) for x in row[1:5]])
    t = np.array(rows, dtype=np.float32)
    rs = t.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return t / rs


def save_t_bel(t_bel: np.ndarray, path: Path) -> None:
    """Save T_bel to CSV (same format as transition_soft_T.csv)."""
    types = ["type1", "type2", "type3", "type4"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["from/to"] + types)
        for i, lbl in enumerate(types):
            w.writerow([lbl] + [float(x) for x in t_bel[i]])


def load_env_and_model(
    labeled_csv=DEFAULT_LABELED,
    expert_csv=DEFAULT_EXPERT,
    emission_model=DEFAULT_EMISSION_MODEL,
    t_bel_csv=DEFAULT_T_BEL,
    seed: int = 42,
    c_maintenance: float = 100.0,
    c_failure: float = 500.0,
    allow_partial_pool: bool = False,
):
    """
    Returns ``(env, emission_model, t_bel_run, None)``.

    T_sim (ground truth from labeled data) is used by the simulator.
    T_bel is estimated from ordered text trajectories with continuous-emission
    Baum-Welch.  The fourth return value is always ``None`` (kept for the call signature).
    If t_bel_csv exists it is loaded directly; otherwise computed and saved.
    Rollout texts without a cached embedding are an error unless
    ``allow_partial_pool`` is set (smoke tests only: it changes p(text | state)).
    """
    t_run = compute_transition_from_labeled(Path(labeled_csv))
    pools = load_text_pools_from_expert(Path(expert_csv))
    env = HandlerOnlineEnv(
        t_run=t_run,
        text_pools=pools,
        seed=seed,
        c_maintenance=c_maintenance,
        c_failure=c_failure,
    )
    tmodel = load_text_model(Path(emission_model))

    # Pre-warm embeddings so RL rollouts never trigger API calls.  Pool texts are
    # embedded by train_text_emission.py --precache_csv (requires a Voyage API key).
    all_texts = [text for state_pool in pools.values() for text in state_pool]
    try:
        tmodel.preload_cache(all_texts)
    except (ImportError, EnvironmentError) as exc:
        if not allow_partial_pool:
            missing = sum(not tmodel.has_cached_embedding(t) for t in all_texts)
            raise RuntimeError(
                f"{missing} rollout texts in {expert_csv} have no cached embedding. "
                "Set VOYAGE_API_KEY and rerun train_text_emission.py --precache_csv "
                f"{expert_csv}, or pass allow_partial_pool=True for a smoke test."
            ) from exc
        filtered = {
            state: [text for text in state_pool if tmodel.has_cached_embedding(text)]
            for state, state_pool in pools.items()
        }
        if any(not state_pool for state_pool in filtered.values()):
            raise RuntimeError(
                "The emission artifact does not cover the rollout text pool. "
                "Install voyageai, set VOYAGE_API_KEY, and retrain/pre-cache it."
            ) from exc
        removed = sum(len(pools[state]) - len(filtered[state]) for state in pools)
        pools = filtered
        env.text_pools = pools
        print(
            f"Warning: excluded {removed} rollout texts missing from the migrated "
            "embedding cache. Set VOYAGE_API_KEY and retrain to restore the full pool."
        )

    t_bel_path = Path(t_bel_csv)
    if t_bel_path.exists():
        t_bel = load_t_bel(t_bel_path)
        print(f"Loaded T_bel from {t_bel_path}")
    else:
        print("T_bel not found, running continuous-emission Baum-Welch …")
        t_bel = compute_t_bel_from_unlabeled(Path(labeled_csv), Path(emission_model))
        save_t_bel(t_bel, t_bel_path)
        print(f"Saved T_bel to {t_bel_path}")
    if hasattr(tmodel, "set_prior_from_T"):
        tmodel.set_prior_from_T(t_bel)

    return env, tmodel, t_bel, None


# ---------------------------------------------------------------------------
# BeliefEnv: wraps raw env + handles belief/tau internally
# ---------------------------------------------------------------------------
def failure_risk(b, risk_col):
    """Predicted probability of failure in the next period under continued operation,
    sum_s b(s) T(s, K); zero when b = e_K, since the system is restored after a failure.
    Works on a single belief (4,) or a batch (..., 4)."""
    b = np.asarray(b, dtype=np.float64)
    r = b[..., :4] @ np.asarray(risk_col, dtype=np.float64)
    return np.where(b[..., 3] > 1 - 1e-9, 0.0, r)


class BeliefEnv:
    """
    Version 6 Bayesian filter with direct generative language emissions and
    Bayes-Adaptive T_bel via Dirichlet posterior + Thompson sampling:
       obs = [b(4), τ(1)]  →  obs_dim = 5  (no Fourier embedding)
       T_bel is treated as a random variable with a Dirichlet prior seeded
       from the initial Baum-Welch estimate.  At each episode reset, a new
       T is sampled (Thompson sampling).  After each episode, the Dirichlet
       hyperparameters α_ij are updated with full Baum-Welch ξ counts
       (forward belief × backward pass) computed per run-streak.

    Parameters
    ----------
    t_bel_run : np.ndarray, shape (4, 4)
        Initial point estimate of the run-action transition matrix (T_bel),
        used to seed the Dirichlet prior: α_ij = t_bel_run_ij * alpha_scale.
    alpha_scale : float
        Effective number of prior observations for the Dirichlet.
        Higher → tighter prior; lower → more Thompson exploration.
    """

    def __init__(
        self,
        env: HandlerOnlineEnv,
        text_model: TextEmissionModel,
        use_language: bool,
        t_bel_run: np.ndarray = None,
        class_prior: np.ndarray = None,
        use_tau: bool = True,
        tau_max: int = 80,
        alpha_scale: float = 50.0,
        eval_mode: bool = False,
        lang_alpha: float = 1.0,
        failure_reset: bool = True,
        failure_visible: bool = True,
        risk_feature: bool = False,
        obs_noise: float = 0.0,
    ):
        self.env = env
        self.text_model = text_model
        self.use_language = use_language
        self.lang_alpha = float(lang_alpha)  # likelihood temperature
        self.use_tau = use_tau
        self.tau_max = tau_max
        self.eval_mode = eval_mode  # True → use Dirichlet mean T; no sampling
        # A failure is detected when it occurs (the failure cost is charged) and the
        # system is restored, so the predictive belief is reset to the healthy state as
        # after maintenance.  False reproduces the earlier filter, which ignored it.
        self.failure_reset = failure_reset
        # failure_visible: the failure state is observed at the decision epoch at which
        # it occurs.  The belief is e_K in that epoch and excludes K otherwise; the next
        # predictive belief after a failure is e_1.
        self.failure_visible = failure_visible
        if getattr(env, "failure_persists", False):
            # The failure is not detected: it is inferred from the reports, and the
            # Bayes filter over all K states is exact.
            self.failure_visible = False
            self.failure_reset = False
        self._failed = False
        # risk_feature: append the predicted next-period failure probability
        # r = sum_s b(s) T_bel(s, K) (0 after a failure, when the system is restored)
        # to the policy input, after b and before tau.
        self.risk_feature = risk_feature
        # obs_noise: with this probability a report's likelihood is replaced by the
        # uninformative (uniform) likelihood, as in the language-informativeness sweep.
        self.obs_noise = float(obs_noise)
        if self.obs_noise > 0:
            self._noise_rng = np.random.default_rng(int(env.rng.integers(2**31)))
        # class_prior is accepted for the call signature but unused: p(z|s) is a likelihood.

        t_bel = t_bel_run if t_bel_run is not None else env.T[0]
        self._risk_col = np.asarray(t_bel, dtype=np.float64)[:, 3].copy()
        # Dirichlet hyperparameters α_ij seeded from point-estimate T_bel.
        self._alpha = (t_bel * alpha_scale).astype(np.float64)
        # Enforce degradation-only constraint (lower-triangular = 0).
        for i in range(4):
            for j in range(i):
                self._alpha[i, j] = 0.0

        self._t_bel_episode = self._mean_t_from_alpha()  # start from mean
        self._episode_counts = np.zeros((4, 4), dtype=np.float64)
        self._run_buf = []  # current run-streak: list of (b_f64, lik_f64)
        self._run_segs = []  # completed run-streaks (flushed on maintain)
        self.b = np.ones(4, dtype=np.float32) / 4
        self.tau = 0

    # ---- public interface --------------------------------------------------

    def reset(self, init_state: int = 0) -> np.ndarray:
        if init_state not in range(4):
            raise ValueError("init_state must be one of 0, 1, 2, or 3")
        if self.eval_mode:
            self._run_buf = []
            self._run_segs = []
            self._t_bel_episode = self._mean_t_from_alpha()
        else:
            # Finalize last run-streak, run full backward pass.
            if self._run_buf:
                self._run_segs.append(self._run_buf)
                self._run_buf = []
            self._episode_counts += self._compute_bw_counts()
            self._run_segs = []
            # Update Dirichlet posterior, then Thompson-sample new T.
            if self._episode_counts.sum() > 1e-6:
                self._alpha += self._episode_counts
                for i in range(4):
                    for j in range(i):
                        self._alpha[i, j] = 0.0
            self._t_bel_episode = self._sample_t_from_alpha()
        self._episode_counts = np.zeros((4, 4), dtype=np.float64)
        _, obs_text = self.env.reset(init_state=init_state)
        self.b = np.zeros(4, dtype=np.float32)
        self.b[init_state] = 1.0
        self.tau = 0
        self._failed = self.failure_visible and init_state == 3
        if self.use_language and not self._failed:
            self.b = self._text_update(self.b, obs_text)
        return self._obs()

    def step(self, action: int):
        """Returns (next_obs, cost, next_state)."""
        next_state, next_text, cost, _ = self.env.step(action)
        if self.failure_visible:
            self.b = self._visible_step(self.b, action, next_text, next_state)
        else:
            failed = self.failure_reset and cost >= self.env.c_failure
            self.b = self._belief_step(self.b, action, next_text, failed)
        self.tau = self._tau_step(self.tau, action, next_state, cost)
        return self._obs(), float(cost), next_state

    @property
    def obs_dim(self) -> int:
        # b(4) + tau(1) = 5; without tau = 4
        return (5 if self.use_tau else 4) + int(self.risk_feature)

    @property
    def c_failure(self) -> float:
        return self.env.c_failure

    # ---- internals ---------------------------------------------------------

    def _mean_t_from_alpha(self) -> np.ndarray:
        """Compute the row-wise Dirichlet mean: E[T_ij] = α_ij / Σ_j α_ij."""
        T = np.zeros((4, 4), dtype=np.float32)
        for i in range(4):
            row = self._alpha[i].copy()
            s = row.sum()
            if s > 1e-9:
                T[i] = (row / s).astype(np.float32)
            else:
                T[i, i] = 1.0
        return T

    def _sample_t_from_alpha(self) -> np.ndarray:
        """Sample one transition matrix from the row-wise Dirichlet posterior."""
        T = np.zeros((4, 4), dtype=np.float32)
        for i in range(4):
            row_alpha = self._alpha[i].copy()
            valid = np.where(row_alpha > 1e-9)[0]
            if len(valid) == 0:
                T[i, i] = 1.0
            elif len(valid) == 1:
                T[i, valid[0]] = 1.0
            else:
                T[i, valid] = np.random.dirichlet(row_alpha[valid]).astype(np.float32)
        return T

    def _obs(self) -> np.ndarray:
        obs = self.b.copy()
        if self.risk_feature:
            obs = np.append(obs, failure_risk(obs, self._risk_col))
        if not self.use_tau:
            return obs.astype(np.float32)
        tau_norm = min(self.tau, self.tau_max) / self.tau_max
        return np.append(obs, tau_norm).astype(np.float32)

    def _emission_likelihood(self, text: str) -> np.ndarray:
        """Return stable relative likelihoods from log p(embedding | state).

        ``lang_alpha`` tempers log-likelihood ratios.  alpha=0 produces
        uninformative uniform evidence and alpha=1 uses the learned emission.
        A state-independent scale cancels in every Bayesian normalization.
        """
        log_lik = np.asarray(self.text_model.log_likelihood(text), dtype=np.float64)
        if log_lik.shape != (4,) or not np.all(np.isfinite(log_lik)):
            raise ValueError("emission model must return four finite log likelihoods")
        if self.obs_noise > 0 and self._noise_rng.random() < self.obs_noise:
            return np.ones(4)
        centered = log_lik - np.max(log_lik)
        lik = np.exp(self.lang_alpha * centered)
        eps = getattr(self.env, "report_noise", 0.0)
        if eps > 0:
            # p_eps(z|s) = (1 - eps) p(z|s) + eps * mean_{j<K} p(z|j) for the non-failure states
            lik[:3] = (1 - eps) * lik[:3] + eps * lik[:3].mean()
        return lik

    def _belief_step(self, b, action, next_text, failed=False):
        if action == 0 and not failed:
            b_pred = self._t_bel_episode.T @ b
            if self.use_language:
                lik = self._emission_likelihood(next_text)
                if self.lang_alpha > 0:
                    # Store for end-of-episode full backward pass.
                    self._run_buf.append(
                        (b.copy().astype(np.float64), lik.copy().astype(np.float64))
                    )
                else:
                    # α=0: uniform lik → β≡1, backward = forward; use outer directly.
                    counts = np.outer(b, b_pred)
                    for i in range(4):
                        counts[i, :i] = 0.0
                    self._episode_counts += counts
                b_next = normalize_prob(b_pred * lik)
            else:
                counts = np.outer(b, b_pred)
                for i in range(4):
                    counts[i, :i] = 0.0
                self._episode_counts += counts
                b_next = normalize_prob(b_pred)
            return b_next
        else:
            # Maintain or detected failure: flush the current run-streak so the
            # backward pass stays contiguous, then reset to the healthy state.
            if self._run_buf:
                self._run_segs.append(self._run_buf)
                self._run_buf = []
            b_pred = self.env.T[1].T @ b  # deterministic reset
            if self.use_language:
                return self._text_update(b_pred, next_text)
            return normalize_prob(b_pred)

    def _visible_step(self, b, action, next_text, next_state):
        """Filter with the failure indicator 1[s_{t+1} = K] observed at each epoch."""
        if action == 1 or self._failed:
            b_pred = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            b_pred = self._t_bel_episode.T.astype(np.float64) @ b
        self._failed = next_state == 3
        if self._failed:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        b_pred[3] = 0.0  # no failure observed
        if self.use_language:
            b_pred = b_pred * self._emission_likelihood(next_text)
        return normalize_prob(b_pred).astype(np.float32)

    def _compute_bw_counts(self) -> np.ndarray:
        """
        Full Baum-Welch ξ computation using forward beliefs + backward pass.

        For each run-streak (consecutive steps between resets/maintains):
            β_{t+1}(i) = Σ_j T(i,j) · lik_{t+1}(j) · β_{t+2}(j)   [backward]
            ξ_t(i,j)   ∝ b_t(i) · T(i,j) · lik_{t+1}(j) · β_{t+1}(j)  [normalized]

        Returns the sum of ξ over all steps and streaks (Dirichlet update counts).
        """
        T = self._t_bel_episode.astype(np.float64)
        counts = np.zeros((4, 4), dtype=np.float64)
        for seg in self._run_segs:
            if not seg:
                continue
            H = len(seg)
            # Backward pass: beta_list[t] holds β_{t+1}
            beta = np.ones(4, dtype=np.float64)  # β_H = 1 (terminal)
            beta_list = [None] * H
            for t in range(H - 1, -1, -1):
                beta_list[t] = beta.copy()
                _, lik = seg[t]
                b_new = T @ (lik * beta)
                s = b_new.sum()
                beta = b_new / s if s > 1e-12 else beta
            # Accumulate ξ normalized per step
            for t in range(H):
                b_t, lik_t1 = seg[t]
                xi = b_t[:, None] * T * (lik_t1 * beta_list[t])[None, :]
                for i in range(4):
                    xi[i, :i] = 0.0  # degradation-only constraint
                s = xi.sum()
                if s > 1e-12:
                    counts += xi / s
        return counts

    def _text_update(self, b_pred, text):
        lik = self._emission_likelihood(text)
        return normalize_prob(b_pred * lik)

    def _tau_step(self, tau, action, next_state, cost):
        if getattr(self.env, "failure_persists", False):
            return 0 if action == 1 else tau + 1
        if action == 1 or (next_state == 0 and cost >= self.env.c_failure):
            return 0
        return tau + 1
