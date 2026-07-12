"""POMDP simulator and Bayesian belief filter for the SG maintenance benchmark.

Two transition matrices are used:
  T_sim - ground-truth run-action matrix estimated from labeled trajectories,
          used only by the simulator to generate rollouts.
  T_bel - run-action matrix estimated via Baum-Welch EM on classifier outputs,
          used only by BeliefEnv for the belief filter's prediction step.
"""

import csv
from pathlib import Path

import numpy as np

from text_voyage import TextVoyage


def load_text_model(path):
    """Load a TextVoyage classifier from a .joblib file."""
    return TextVoyage.load(Path(path))


def normalize_prob(x: np.ndarray):
    s = float(np.sum(x))
    if s <= 1e-12:
        return np.ones_like(x) / len(x)
    return x / s


def _build_transition_tensor(t_run: np.ndarray):
    t = np.zeros((2, 4, 4), dtype=np.float32)
    t[0] = t_run
    t[1] = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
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


class SimEnv:
    def __init__(self, t_run, text_pools, c_maintenance=100.0, c_failure=500.0, seed=42):
        self.rng = np.random.default_rng(seed)
        self.t_run = np.array(t_run, dtype=np.float32)
        self.T = _build_transition_tensor(self.t_run)
        self.text_pools = text_pools
        self.c_maintenance = float(c_maintenance)
        self.c_failure = float(c_failure)
        self.state = 0

    def _sample_text(self, state):
        pool = self.text_pools[int(state)]
        return pool[int(self.rng.integers(0, len(pool)))]

    def reset(self, init_state=0):
        self.state = int(init_state)
        return self.state, self._sample_text(self.state)

    def step(self, action):
        action = int(action)
        if self.state == 3:
            cost, next_state = self.c_failure, 0
        elif action == 1:
            cost, next_state = self.c_maintenance, 0
        else:
            cost = 0.0
            next_state = int(self.rng.choice(4, p=self.t_run[self.state]))
        self.state = next_state
        return next_state, self._sample_text(next_state), cost, False


_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATASET = _REPO_ROOT / "data"
DEFAULT_LABELED = str(_DATASET / "sg_trajectories.csv")
DEFAULT_UNLABELED = str(_DATASET / "sg_trajectories.csv")
DEFAULT_EXPERT = str(_DATASET / "sg_informative.csv")
DEFAULT_VAGUE_POOL = str(_DATASET / "sg_vague.csv")
# These match the outputs/ layout run_sg.sh writes when run from the repo root.
DEFAULT_SVM_MODEL = str(_REPO_ROOT / "outputs/sg_svm/text_voyage_model.joblib")
DEFAULT_T_BEL = str(_REPO_ROOT / "outputs/sg_svm/t_bel_run.csv")

TYPE_TO_IDX = {"type1": 0, "type2": 1, "type3": 2, "type4": 3}


def compute_class_prior_from_T(t_bel: np.ndarray, horizon: int = 200) -> np.ndarray:
    """Time-averaged marginal p(s) = (1/H) sum_t [pi_0 T^t](s), pi_0 = normal state.

    Used for the classifier's prior correction: Omega(o|s) ~ P(s|o) / p(s).
    """
    pi = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    total = np.zeros(4, dtype=np.float64)
    for _ in range(horizon):
        pi = pi @ t_bel
        total += pi
    prior = (total / horizon).astype(np.float32)
    return prior


def compute_transition_from_labeled(labeled_csv: Path) -> np.ndarray:
    """Estimate the run-action transition matrix from labeled degradation trajectories."""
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

    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    t_run = (counts / row_sums).astype(np.float32)

    t_run[3, :] = 0.0
    t_run[3, 3] = 1.0

    print("Ground-truth transition matrix (run action):")
    print(np.round(t_run, 3))
    return t_run


def compute_t_bel_from_unlabeled(labeled_csv: Path, svm_model_path: Path) -> np.ndarray:
    """Estimate T_bel via Baum-Welch EM over classifier predictions (labels unused)."""
    from hmmlearn import hmm

    model = load_text_model(svm_model_path)

    trajs: dict = {}
    with open(labeled_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tid = str(row.get("trajectory_id", "")).strip()
            step = row.get("step", "")
            txt = str(row.get("alarm_text", "")).strip()
            if not tid or not step or not txt:
                continue
            trajs.setdefault(tid, []).append((int(step), txt))

    if hasattr(model, "preload_cache"):
        all_texts = [txt for items in trajs.values() for _, txt in items]
        model.preload_cache(all_texts)

    obs_list = []
    lengths = []
    soft_counts = np.zeros((4, 4), dtype=np.float64)

    for items in trajs.values():
        items.sort()
        probs = []
        obs_seq = []
        for _, txt in items:
            p = model.predict_proba(txt)
            pv = np.array([p["type1"], p["type2"], p["type3"], p["type4"]], dtype=np.float64)
            probs.append(pv)
            obs_seq.append(int(np.argmax(pv)))
        for p_t, p_next in zip(probs, probs[1:]):
            soft_counts += np.outer(p_t, p_next)
        obs_list.append(np.array(obs_seq).reshape(-1, 1))
        lengths.append(len(obs_seq))

    sc = soft_counts.copy()
    for i in range(4):
        sc[i, :i] = 0.0
    rs = sc.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    t_init = sc / rs

    true_labels, pred_labels = [], []
    with open(labeled_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            txt = str(row.get("alarm_text", "")).strip()
            typ = (
                str(row.get("state", row.get("type", "")))
                .strip()
                .lower()
                .replace(" ", "")
                .replace("_", "")
            )
            if txt and typ in TYPE_TO_IDX:
                true_labels.append(TYPE_TO_IDX[typ])
                pred_labels.append(
                    int(
                        np.argmax(
                            [
                                model.predict_proba(txt)[k]
                                for k in ["type1", "type2", "type3", "type4"]
                            ]
                        )
                    )
                )
    conf = np.zeros((4, 4), dtype=np.float64)
    for t, p in zip(true_labels, pred_labels):
        conf[t, p] += 1
    row_s = conf.sum(axis=1, keepdims=True)
    row_s[row_s == 0] = 1.0
    emit = conf / row_s
    emit = emit + 1e-3
    emit /= emit.sum(axis=1, keepdims=True)
    emit = emit.astype(np.float64)
    print(f"Emission matrix B (from confusion matrix):\n{np.round(emit, 3)}")

    hmm_model = hmm.CategoricalHMM(
        n_components=4,
        n_iter=200,
        random_state=42,
        params="t",
        init_params="",
    )
    hmm_model.startprob_ = np.array([1.0, 0.0, 0.0, 0.0])
    hmm_model.transmat_ = t_init
    hmm_model.emissionprob_ = emit
    hmm_model.fit(np.vstack(obs_list), lengths)

    t_bel = hmm_model.transmat_.copy()
    for i in range(4):
        t_bel[i, :i] = 0.0
    rs = t_bel.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    t_bel = (t_bel / rs).astype(np.float32)

    print("Estimated T_bel (Baum-Welch EM, upper-triangular projected):")
    print(np.round(t_bel, 3))
    return t_bel


def load_t_bel(t_bel_csv: Path) -> np.ndarray:
    rows = []
    with open(t_bel_csv, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            rows.append([float(x) for x in row[1:5]])
    t = np.array(rows, dtype=np.float32)
    rs = t.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return t / rs


def save_t_bel(t_bel: np.ndarray, path: Path) -> None:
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
    svm_model=DEFAULT_SVM_MODEL,
    t_bel_csv=DEFAULT_T_BEL,
    seed: int = 42,
    c_maintenance: float = 100.0,
    c_failure: float = 500.0,
):
    """Build (env, text_model, t_bel_run, class_prior).

    T_sim is estimated from labeled trajectories and used by the simulator.
    T_bel is estimated from the same trajectories but with labels hidden,
    using the classifier's soft predictions. Loaded from t_bel_csv if present.
    """
    t_run = compute_transition_from_labeled(Path(labeled_csv))
    pools = load_text_pools_from_expert(Path(expert_csv))
    env = SimEnv(
        t_run=t_run, text_pools=pools, seed=seed, c_maintenance=c_maintenance, c_failure=c_failure
    )
    tmodel = load_text_model(Path(svm_model))

    if hasattr(tmodel, "preload_cache"):
        all_texts = [t for ts in pools.values() for t in ts]
        tmodel.preload_cache(all_texts)

    t_bel_path = Path(t_bel_csv)
    if t_bel_path.exists():
        t_bel = load_t_bel(t_bel_path)
        print(f"Loaded T_bel from {t_bel_path}")
    else:
        print("T_bel not found, computing from labeled data (labels ignored) …")
        t_bel = compute_t_bel_from_unlabeled(Path(labeled_csv), Path(svm_model))
        save_t_bel(t_bel, t_bel_path)
        print(f"Saved T_bel to {t_bel_path}")

    class_prior = compute_class_prior_from_T(t_bel, horizon=200)
    return env, tmodel, t_bel, class_prior


class BeliefEnv:
    """Bayesian belief filter wrapping SimEnv.

    Prior correction: Omega(o|s) ~ P_svm(s|o) / p(s), with p(s) the time-averaged
    marginal of T_bel. The observation returned to the RL agent is [b(4), tau(1)].

    T_bel itself is treated as uncertain: a Dirichlet posterior over each row is
    seeded from the point estimate, sampled once per episode (Thompson sampling),
    and updated at episode end from Baum-Welch xi-counts over that episode's
    run-streaks.

    Parameters
    ----------
    t_bel_run : np.ndarray, shape (4, 4)
        Point estimate of the run-action transition matrix, used to seed the
        Dirichlet prior as alpha_ij = t_bel_run_ij * alpha_scale.
    class_prior : np.ndarray, shape (4,)
        Time-averaged marginal p(s) used for the classifier's prior correction.
    alpha_scale : float
        Effective prior sample size for the Dirichlet; higher = tighter prior,
        lower = more Thompson-sampling exploration.
    """

    def __init__(
        self,
        env: SimEnv,
        text_model: TextVoyage,
        use_language: bool,
        t_bel_run: np.ndarray = None,
        class_prior: np.ndarray = None,
        use_tau: bool = True,
        tau_max: int = 80,
        alpha_scale: float = 50.0,
        eval_mode: bool = False,
        lang_alpha: float = 1.0,
    ):
        self.env = env
        self.text_model = text_model
        self.use_language = use_language
        self.lang_alpha = float(lang_alpha)
        self.use_tau = use_tau
        self.tau_max = tau_max
        self.eval_mode = eval_mode
        self._class_prior = (
            class_prior if class_prior is not None else np.ones(4, dtype=np.float32) / 4
        )

        t_bel = t_bel_run if t_bel_run is not None else env.T[0]
        self._alpha = (t_bel * alpha_scale).astype(np.float64)
        for i in range(4):
            for j in range(i):
                self._alpha[i, j] = 0.0

        self._t_bel_episode = self._mean_t_from_alpha()
        self._episode_counts = np.zeros((4, 4), dtype=np.float64)
        self._run_buf = []
        self._run_segs = []
        self.b = np.ones(4, dtype=np.float32) / 4
        self.tau = 0

    def reset(self) -> np.ndarray:
        if self.eval_mode:
            self._run_buf = []
            self._run_segs = []
            self._t_bel_episode = self._mean_t_from_alpha()
        else:
            if self._run_buf:
                self._run_segs.append(self._run_buf)
                self._run_buf = []
            self._episode_counts += self._compute_bw_counts()
            self._run_segs = []
            if self._episode_counts.sum() > 1e-6:
                self._alpha += self._episode_counts
                for i in range(4):
                    for j in range(i):
                        self._alpha[i, j] = 0.0
            self._t_bel_episode = self._sample_t_from_alpha()
        self._episode_counts = np.zeros((4, 4), dtype=np.float64)
        self._class_prior = compute_class_prior_from_T(self._t_bel_episode, horizon=200)

        _, obs_text = self.env.reset(init_state=0)
        self.b = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.tau = 0
        if self.use_language:
            self.b = self._text_update(self.b, obs_text)
        return self._obs()

    def step(self, action: int):
        """Returns (next_obs, cost, next_state)."""
        next_state, next_text, cost, _ = self.env.step(action)
        self.b = self._belief_step(self.b, action, next_text)
        self.tau = self._tau_step(self.tau, action, next_state, cost)
        return self._obs(), float(cost), next_state

    @property
    def obs_dim(self) -> int:
        return 5 if self.use_tau else 4

    @property
    def c_failure(self) -> float:
        return self.env.c_failure

    def _mean_t_from_alpha(self) -> np.ndarray:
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
        if not self.use_tau:
            return obs.astype(np.float32)
        tau_norm = min(self.tau, self.tau_max) / self.tau_max
        return np.append(obs, tau_norm).astype(np.float32)

    def _mix_lik(self, lik_svm: np.ndarray) -> np.ndarray:
        """Blend classifier likelihood toward top-2 uniform by lang_alpha (1=informative, 0=vague)."""
        if self.lang_alpha >= 1.0:
            return lik_svm
        top2 = np.argsort(lik_svm)[-2:]
        top2_lik = np.zeros(4, dtype=np.float32)
        top2_lik[top2] = 0.5
        return self.lang_alpha * lik_svm + (1.0 - self.lang_alpha) * top2_lik

    def _belief_step(self, b, action, next_text):
        if action == 0:
            b_pred = self._t_bel_episode.T @ b
            if self.use_language:
                p = self.text_model.predict_proba(next_text)
                lik = np.array([p["type1"], p["type2"], p["type3"], p["type4"]], dtype=np.float32)
                lik = self.lang_alpha * lik + (1.0 - self.lang_alpha) * 0.25
                if self.lang_alpha > 0:
                    lik = lik / self._class_prior
                    self._run_buf.append(
                        (b.copy().astype(np.float64), lik.copy().astype(np.float64))
                    )
                else:
                    # uniform likelihood collapses the backward pass to the forward one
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
            if self._run_buf:
                self._run_segs.append(self._run_buf)
                self._run_buf = []
            b_pred = self.env.T[action].T @ b
            if self.use_language:
                return self._text_update(b_pred, next_text)
            return normalize_prob(b_pred)

    def _compute_bw_counts(self) -> np.ndarray:
        """Baum-Welch xi-counts over each run-streak, using forward beliefs + a backward pass."""
        T = self._t_bel_episode.astype(np.float64)
        counts = np.zeros((4, 4), dtype=np.float64)
        for seg in self._run_segs:
            if not seg:
                continue
            H = len(seg)
            beta = np.ones(4, dtype=np.float64)
            beta_list = [None] * H
            for t in range(H - 1, -1, -1):
                beta_list[t] = beta.copy()
                _, lik = seg[t]
                b_new = T @ (lik * beta)
                s = b_new.sum()
                beta = b_new / s if s > 1e-12 else beta
            for t in range(H):
                b_t, lik_t1 = seg[t]
                xi = b_t[:, None] * T * (lik_t1 * beta_list[t])[None, :]
                for i in range(4):
                    xi[i, :i] = 0.0
                s = xi.sum()
                if s > 1e-12:
                    counts += xi / s
        return counts

    def _text_update(self, b_pred, text):
        p = self.text_model.predict_proba(text)
        lik = np.array([p["type1"], p["type2"], p["type3"], p["type4"]], dtype=np.float32)
        lik = self.lang_alpha * lik + (1.0 - self.lang_alpha) * 0.25
        if self.lang_alpha > 0:
            lik = lik / self._class_prior
        return normalize_prob(b_pred * lik)

    def _tau_step(self, tau, action, next_state, cost):
        if action == 1 or (next_state == 0 and cost >= self.env.c_failure):
            return 0
        return tau + 1
