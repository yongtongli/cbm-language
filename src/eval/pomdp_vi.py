"""Model-based benchmarks for the learned policies (Case Study I).

  vi        : grid value iteration on the belief simplex of the non-failure states (Kuhn
              triangulation, step 1/N), with the estimated T_bel, the report pool of the setting as
              the report distribution and the fitted Student-t likelihoods in the filter.  The greedy
              one-step-lookahead policy is then rolled out in the simulator as in eval.py.
  threshold : belief-threshold rule "maintain when b(K-1) + b(K) > c", c selected on the validation
              rollouts from {0.005, 0.010, ..., 0.995}, then evaluated on the test rollouts.

Seeds follow eval.py: informative test seed 20000+s / validation 10042+s, no language s+1 / 10043+s,
vague s+2 / 10044+s; 500 test and 100 validation episodes of H = 200.  One CSV row per run.

    python src/eval/pomdp_vi.py --setting informative --method vi --seed 42 \
        --out_csv outputs/sg_vi/informative_vi_cf500_s42.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import contextlib
import io

import numpy as np
import scipy.sparse as sp

from env import BeliefEnv, HandlerOnlineEnv, load_env_and_model

SEED_OFF = {"informative": 0, "no_lang": 1, "vague": 2}


def load(a, setting, seed):
    pool = a.vague_csv if setting == "vague" else a.informative_csv
    with contextlib.redirect_stdout(io.StringIO()):
        raw, tm, tb, _ = load_env_and_model(labeled_csv=a.labeled_csv, expert_csv=pool,
                                            emission_model=a.emission_model, t_bel_csv=a.t_bel,
                                            seed=seed, c_maintenance=a.c_m, c_failure=a.c_f)
    cache = {}
    orig = tm.log_likelihood

    def ll(text):                       # memoised: rollouts revisit the same pool sentences
        if text not in cache:
            cache[text] = np.asarray(orig(text), dtype=np.float64)
        return cache[text]
    tm.log_likelihood = ll
    return raw, tm, np.asarray(tb, dtype=np.float64)


def make_env(raw, tm, tb, use_language, seed):
    r = HandlerOnlineEnv(t_run=raw.t_run, text_pools=raw.text_pools, c_maintenance=raw.c_maintenance,
                         c_failure=raw.c_failure, seed=seed)
    return BeliefEnv(r, tm, use_language=use_language, t_bel_run=tb, eval_mode=True)


def rollout(env, policy, n_episodes, horizon):
    costs, hits = [], []
    for _ in range(n_episodes):
        env.reset()
        ep = h = 0.0
        for _ in range(horizon):
            _, cost, ns = env.step(policy(env.b))
            ep += cost
            h += ns == 3
        costs.append(ep)
        hits.append(h)
    return float(np.mean(costs)), float(np.std(costs)), float(np.mean(hits) / horizon * 100)


class Grid:
    """Grid of resolution N on the simplex of (b1, b2, b3) with Kuhn-triangulation interpolation."""

    def __init__(self, N):
        self.N = N
        ij = [(i, j) for i in range(N + 1) for j in range(N + 1 - i)]
        self.idx = -np.ones((N + 2, N + 2), dtype=np.int64)
        for k, (i, j) in enumerate(ij):
            self.idx[i, j] = k
        self.pts = np.array([[1 - (i + j) / N, i / N, j / N] for i, j in ij])
        self.G = len(ij)
        self.e1 = int(self.idx[0, 0])

    def weights(self, B):
        """B (n, 3) on the simplex -> vertex indices (n, 3) and barycentric weights (n, 3)."""
        N = self.N
        x = np.clip(B[:, 1] * N, 0, N)
        y = np.clip(B[:, 2] * N, 0, N)
        fi = np.minimum(np.floor(x), N).astype(int)
        fj = np.minimum(np.floor(y), N).astype(int)
        dx, dy = x - fi, y - fj
        low = dx + dy <= 1
        I = np.where(low[:, None], np.stack([fi, fi + 1, fi], 1), np.stack([fi + 1, fi, fi + 1], 1))
        J = np.where(low[:, None], np.stack([fj, fj, fj + 1], 1), np.stack([fj + 1, fj + 1, fj], 1))
        W = np.where(low[:, None], np.stack([1 - dx - dy, dx, dy], 1), np.stack([dx + dy - 1, 1 - dx, 1 - dy], 1))
        W = np.clip(W, 0, None)
        k = self.idx[np.minimum(I, N + 1), np.minimum(J, N + 1)]
        W = np.where(k < 0, 0.0, W)
        k = np.where(k < 0, self.e1, k)
        W = W / W.sum(1, keepdims=True)
        return k, W


def report_table(raw, tm, use_language):
    """Distinct reports per state with their probabilities and 3-state likelihoods."""
    rows = []
    for s in range(3):
        texts, counts = np.unique(raw.text_pools[s], return_counts=True)
        for t, n in zip(texts, counts):
            if use_language:
                ll = tm.log_likelihood(t)[:3]
                lik = np.exp(ll - ll.max())
            else:
                lik = np.ones(3)
            rows.append((s, n / counts.sum(), lik))
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
            np.array([r[2] for r in rows]))


def successors(B, tb, S, P, L):
    """For beliefs B (n, 3): failure prob (n,), successor beliefs (n, R, 3), weights (n, R)."""
    B4 = np.concatenate([B, np.zeros((len(B), 1))], 1)
    pred = B4 @ tb
    pf = pred[:, 3]
    post = pred[:, None, :3] * L[None]
    post = post / np.maximum(post.sum(2, keepdims=True), 1e-300)
    w = pred[:, S] * P[None]                          # P(s' = S_r) * P(report r | S_r)
    return pf, post, w


def solve_vi(raw, tm, tb, use_language, gamma, N, tol=1e-7):
    g = Grid(N)
    S, P, L = report_table(raw, tm, use_language)
    pf, post, w = successors(g.pts, tb, S, P, L)
    k, W = g.weights(post.reshape(-1, 3))
    R = len(S)
    rows = np.repeat(np.arange(g.G), R * 3)
    A = sp.csr_matrix(((w[:, :, None] * W.reshape(g.G, R, 3)).ravel(), (rows, k.ravel())), shape=(g.G, g.G))
    c_m, c_f = raw.c_maintenance, raw.c_failure
    V = np.zeros(g.G)
    for it in range(20000):
        Vn = np.minimum(gamma * (pf * (c_f + gamma * V[g.e1]) + A @ V), c_m + gamma * V[g.e1])
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn
            break
        V = Vn
    return dict(g=g, V=V, S=S, P=P, L=L, iters=it, gamma=gamma, c_m=c_m, c_f=c_f, tb=tb)


def vi_policy(sol):
    g, V, gamma = sol["g"], sol["V"], sol["gamma"]
    VF = sol["c_f"] + gamma * V[g.e1]
    Qm = sol["c_m"] + gamma * V[g.e1]

    def act(b):
        b = np.asarray(b, dtype=np.float64)
        if b[3] > 0.5:
            return 0
        pf, post, w = successors(b[None, :3] / b[:3].sum(), sol["tb"], sol["S"], sol["P"], sol["L"])
        k, W = g.weights(post.reshape(-1, 3))
        Qr = gamma * (pf[0] * VF + float(w[0] @ (W * V[k]).sum(1)))
        return int(Qm < Qr)
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=list(SEED_OFF), required=True)
    ap.add_argument("--method", choices=["vi", "threshold"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inf_test_seed_offset", type=int, default=20000,
                    help="informative test env seed = seed + offset (as eval.py)")
    ap.add_argument("--c_m", type=float, default=100.0)
    ap.add_argument("--c_f", type=float, default=500.0)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--n_episodes", type=int, default=500)
    ap.add_argument("--val_episodes", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--labeled_csv", default="data/sg_trajectories.csv")
    ap.add_argument("--informative_csv", default="data/sg_informative.csv")
    ap.add_argument("--vague_csv", default="data/sg_vague.csv")
    ap.add_argument("--emission_model", default="outputs/sg_model/student_em.joblib")
    ap.add_argument("--t_bel", default="outputs/sg_model/t_bel.csv")
    ap.add_argument("--out_csv", required=True)
    a = ap.parse_args()

    off = SEED_OFF[a.setting]
    lang = a.setting != "no_lang"
    raw, tm, tb = load(a, a.setting, a.seed + off)
    if a.method == "vi":
        sol = solve_vi(raw, tm, tb, lang, a.gamma, a.grid)
        pol = vi_policy(sol)
        extra = f"{float(sol['V'][sol['g'].e1]):.3f},{sol['iters']},"
        param = float("nan")
    else:
        best = (np.inf, None)
        for c in np.round(np.arange(0.005, 1.0, 0.005), 3):
            pol_c = lambda b, c=c: int(b[2] + b[3] > c)
            m, _, _ = rollout(make_env(raw, tm, tb, lang, 10042 + a.seed + off), pol_c, a.val_episodes, a.horizon)
            if m < best[0]:
                best = (m, c)
        param = best[1]
        pol = lambda b, c=param: int(b[2] + b[3] > c)
        extra = ",,"
    test_off = a.inf_test_seed_offset if a.setting == "informative" else 0
    mean, sd, hit = rollout(make_env(raw, tm, tb, lang, a.seed + off + test_off), pol, a.n_episodes, a.horizon)
    out = Path(a.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("setting,method,seed,c_m,c_f,param,mean_total_cost,std_total_cost,"
                   "type4_hit_rate_pct,vi_value_e1,vi_iters,grid\n"
                   f"{a.setting},{a.method},{a.seed},{a.c_m},{a.c_f},{param},{mean:.2f},{sd:.2f},"
                   f"{hit:.4f},{extra}{a.grid}\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
