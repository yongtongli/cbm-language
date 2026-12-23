"""Diagnostic for the Case I report-noise sweep (the value-gap figure itself: src/plots/plot_bound_validation.py).

Plots the empirical value gap V^pi_eps(e_1) - V*_MDP(1) of the AC policies of the report-noise
sweep (mean and std over training seeds).  The printed table also gives the observation-error
term of the POMDP-to-MDP value bound, gamma M / (1 - gamma) * eps(theta_eps),
where M is computed from the fully observed SG MDP and eps(theta_eps) is the attribution error
of the noisy observation model p_eps(z|s) = (1 - eps) p(z|s) + eps mean_{j<K} p(z|j), evaluated
on the SG expert pool (reports of state s are drawn from pool s with probability 1 - eps and
from a uniformly chosen non-failure pool otherwise).

    python src/eval/validate_bound.py --outdir outputs/sg_plots
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import contextlib
import glob
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from env import load_env_and_model, load_text_model, load_text_pools_from_expert

K = 4


def advantage_constant(t_run, c_m, c_f, gamma, iters=5000):
    """M = max_{s,a} [Q*(s,a) - V*(s)] of the fully observed MDP (failure: cost c_f, restored)."""
    V = np.zeros(K)
    for _ in range(iters):
        Q = np.zeros((K, 2))
        for s in range(K):
            if s == K - 1:
                Q[s, :] = c_f + gamma * V[0]
            else:
                Q[s, 0] = gamma * t_run[s] @ V
                Q[s, 1] = c_m + gamma * V[0]
        V = Q.min(1)
    return float((Q - V[:, None]).max()), Q


def mdp_value(t_run, c_m, c_f, gamma, horizon=200):
    """Optimal expected discounted cost of the fully observed MDP over the evaluation horizon."""
    V = np.zeros(K)
    for _ in range(horizon):
        Q = np.zeros((K, 2))
        for s in range(K):
            if s == K - 1:
                Q[s, :] = c_f + gamma * V[0]
            else:
                Q[s, 0] = gamma * t_run[s] @ V
                Q[s, 1] = c_m + gamma * V[0]
        V = Q.min(1)
    return V


def attribution_error(tm, pools, eps):
    """max_s E[1 - r_eps(s|z)] with z ~ p_eps(.|s), r_eps the uniform-prior posterior of the
    mixture model over the non-failure states."""
    post = {}
    for j in range(K - 1):
        ll = tm.log_likelihood_batch(pools[j])[:, : K - 1]
        lik = np.exp(ll - ll.max(1, keepdims=True))
        lik = (1 - eps) * lik + eps * lik.mean(1, keepdims=True)
        post[j] = lik / lik.sum(1, keepdims=True)
    errs = []
    for s in range(K - 1):
        own = np.mean(1 - post[s][:, s])
        other = np.mean([np.mean(1 - post[j][:, s]) for j in range(K - 1)])
        errs.append((1 - eps) * own + eps * other)
    return float(max(errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--labeled_csv", default="data/sg_trajectories.csv")
    ap.add_argument("--expert_csv", default="data/sg_informative.csv")
    ap.add_argument("--emission_model", default="outputs/sg_model/student_em.joblib")
    ap.add_argument("--t_bel", default="outputs/sg_model/t_bel.csv")
    ap.add_argument("--rnoise_dir", default="outputs/sg_rnoise")
    ap.add_argument("--outdir", default="outputs/sg_plots")
    a = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        raw, _, _, _ = load_env_and_model(
            labeled_csv=a.labeled_csv,
            expert_csv=a.expert_csv,
            emission_model=a.emission_model,
            t_bel_csv=a.t_bel,
        )
    A, Q = advantage_constant(raw.t_run, raw.c_maintenance, raw.c_failure, a.gamma)
    tm = load_text_model(a.emission_model)
    pools = load_text_pools_from_expert(Path(a.expert_csv))

    result_files = glob.glob(f"{a.rnoise_dir}/eval_e*_s*.csv")
    if not result_files:
        raise FileNotFoundError(f"no noise-sweep results found in {a.rnoise_dir}")
    df = pd.concat([pd.read_csv(path) for path in result_files], ignore_index=True)
    df = df[np.isclose(df.eps * 10, np.round(df.eps * 10))]  # uniform grid 0, 0.1, ..., 1
    v_mdp = mdp_value(raw.t_run, raw.c_maintenance, raw.c_failure, a.gamma)[0]
    df = df.assign(gap=lambda d: d.v_b0 - v_mdp)  # V^pi_eps(b_0) - V*_MDP(1), b_0 = e_1
    g = df.groupby("eps").gap.agg(["mean", "std"]).reset_index()
    eps_grid = g.eps.values
    attr = np.array([attribution_error(tm, pools, e) for e in eps_grid])
    rhs = a.gamma * A / (1 - a.gamma) * attr
    print(
        f"M = {A:.1f}; V*_MDP(1) = {v_mdp:.1f}; attribution error at eps = 0: {attr[0]:.4f}"
    )
    print(
        pd.DataFrame(
            {
                "eps": eps_grid,
                "gap": g["mean"].round(1),
                "gap_sd": g["std"].round(1),
                "bound_term": rhs.round(0),
            }
        ).to_string(index=False)
    )

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(
        eps_grid,
        g["mean"],
        "o-",
        color="#2166ac",
        linewidth=2.2,
        markersize=6,
        zorder=3,
    )
    ax1.set_ylabel(r"$V^\pi(b_0)-V^*_{\mathrm{MDP}}(1)$", fontsize=12)
    ax1.set_ylim(bottom=0)
    ax1.set_xlabel(r"Report-noise probability $\rho$", fontsize=12)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(linestyle=":", alpha=0.4, zorder=0)
    plt.tight_layout()
    out = Path(a.outdir) / "bound_validation_ac.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
