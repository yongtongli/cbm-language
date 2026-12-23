"""Optimal-POMDP value gap for the Case I report-noise sweep (optimal-policy curve of the value-gap figure).

For each rho, solves by grid value iteration the POMDP whose reports follow the fitted Student-t
p_theta(z|s) mixed with report noise, p_rho(z|s) = (1 - rho) p_theta(z|s) + rho mean_{j<K} p_theta(z|j),
and whose filter uses the same p_rho, so V*_theta(b_0) is the quantity bounded by the theorem.
Reports are represented by M samples per state drawn from the fitted Student-t in PCA space
(--reports sample) or by the empirical pool (--reports pool). Dynamics: true T (--dynamics true,
the simulator's) or the estimated T_bel (--dynamics est). Finite horizon H = 200 (as the AC curve)
from V = 0; the MDP baseline is the H-step optimum of the fully observed MDP with the same dynamics.

    python src/eval/vi_bound_curve.py --sample_seed 0 --out_csv outputs/sg_vi/bound_vi_s0.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import contextlib
import io

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_solve
from scipy.special import gammaln

from env import load_env_and_model
from pomdp_vi import Grid

K = 4


def loglik_z(tm, z):
    """log p_theta(z | s), s < 3, for PCA-space points z (n, d) under the tied Student-t."""
    d = z.shape[1]
    m = np.empty((len(z), 3))
    for s in range(3):
        diff = z - tm._means[s]
        m[:, s] = np.sum(diff * cho_solve(tm._chol, diff.T).T, axis=1)
    nu, c = tm._nu[:3], tm._scale[:3]
    const = (gammaln((nu + d) / 2.0) - gammaln(nu / 2.0) - 0.5 * d * np.log(nu * np.pi)
             - 0.5 * tm._logdet - 0.5 * d * np.log(c))
    return const - 0.5 * (nu + d) * np.log1p(m / (nu * c))


def sample_t(tm, s, M, rng):
    d = tm._means.shape[1]
    Lc = np.linalg.cholesky(tm._cov)
    g = rng.standard_normal((M, d)) @ Lc.T * np.sqrt(tm._scale[s])
    u = rng.chisquare(tm._nu[s], size=M) / tm._nu[s]
    return tm._means[s] + g / np.sqrt(u)[:, None]


def report_table(raw, tm, mode, M, rho, rng):
    """Rows r: Pz (R, 3) = P(report r | s'), L (R, 3) = filter likelihood p_rho(z_r | .) (rescaled)."""
    src, ll = [], []
    if mode == "sample":
        for s in range(3):
            z = sample_t(tm, s, M, rng)
            ll.append(loglik_z(tm, z))
            src.append(np.full(M, s))
        ll, src = np.vstack(ll), np.concatenate(src)
        own = np.full(len(src), 1.0 / M)                 # P(sample | its own state's component)
    else:
        rows = []
        for s in range(3):
            texts, counts = np.unique(raw.text_pools[s], return_counts=True)
            for t, n in zip(texts, counts):
                rows.append((s, n / counts.sum(), np.asarray(tm.log_likelihood(t))[:3]))
        src = np.array([r[0] for r in rows])
        own = np.array([r[1] for r in rows])
        ll = np.array([r[2] for r in rows])
    lik = np.exp(ll - ll.max(1, keepdims=True))
    L = (1 - rho) * lik + rho * lik.mean(1, keepdims=True)
    onehot = np.eye(3)[src]
    Pz = own[:, None] * ((1 - rho) * onehot + rho / 3.0)   # report state = true w.p. 1-rho, else uniform
    return Pz, L


def solve(tb, Pz, L, c_m, c_f, gamma, N, horizon, chunk=200):
    g = Grid(N)
    R = len(Pz)
    B4 = np.concatenate([g.pts, np.zeros((g.G, 1))], 1)
    pred = B4 @ tb
    pf = pred[:, 3]
    W_all = pred[:, :3] @ Pz.T                             # (G, R)
    data, cols, rows = [], [], []
    for a in range(0, g.G, chunk):
        b = slice(a, min(a + chunk, g.G))
        post = pred[b, None, :3] * L[None]
        post /= np.maximum(post.sum(2, keepdims=True), 1e-300)
        k, W = g.weights(post.reshape(-1, 3))
        n = b.stop - b.start
        data.append((W_all[b][:, :, None] * W.reshape(n, R, 3)).ravel())
        cols.append(k.ravel())
        rows.append(np.repeat(np.arange(b.start, b.stop), R * 3))
    A = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(g.G, g.G))
    V = np.zeros(g.G)
    for _ in range(horizon):
        V = np.minimum(gamma * (pf * (c_f + gamma * V[g.e1]) + A @ V), c_m + gamma * V[g.e1])
    return float(V[g.e1])


def mdp_value(t, c_m, c_f, gamma, horizon):
    V = np.zeros(K)
    for _ in range(horizon):
        Q = np.zeros((K, 2))
        Q[K - 1, :] = c_f + gamma * V[0]
        for s in range(K - 1):
            Q[s, 0] = gamma * t[s] @ V
            Q[s, 1] = c_m + gamma * V[0]
        V = Q.min(1)
    return float(V[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", choices=["sample", "pool"], default="sample")
    ap.add_argument("--dynamics", choices=["true", "est"], default="true")
    ap.add_argument("--rhos", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    ap.add_argument("--M", type=int, default=1000)
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--labeled_csv", default="data/sg_trajectories.csv")
    ap.add_argument("--informative_csv", default="data/sg_informative.csv")
    ap.add_argument("--emission_model", default="outputs/sg_model/student_em.joblib")
    ap.add_argument("--t_bel", default="outputs/sg_model/t_bel.csv")
    ap.add_argument("--out_csv", required=True)
    a = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        raw, tm, tb, _ = load_env_and_model(labeled_csv=a.labeled_csv, expert_csv=a.informative_csv,
                                            emission_model=a.emission_model, t_bel_csv=a.t_bel, seed=42)
    tb = np.asarray(tb, dtype=np.float64)
    t = np.asarray(raw.t_run, dtype=np.float64) if a.dynamics == "true" else tb
    t = t / t.sum(1, keepdims=True)
    v_mdp = mdp_value(t, raw.c_maintenance, raw.c_failure, a.gamma, a.horizon)
    out = Path(a.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["reports,dynamics,M,sample_seed,grid,rho,v_pomdp,v_mdp,gap"]
    for rho in [float(x) for x in a.rhos.split(",")]:
        rng = np.random.default_rng(a.sample_seed)          # common random numbers across rho
        Pz, L = report_table(raw, tm, a.reports, a.M, rho, rng)
        v = solve(t, Pz, L, raw.c_maintenance, raw.c_failure, a.gamma, a.grid, a.horizon)
        lines.append(f"{a.reports},{a.dynamics},{a.M},{a.sample_seed},{a.grid},{rho},{v:.3f},{v_mdp:.3f},{v - v_mdp:.3f}")
        print(lines[-1], flush=True)
        out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
