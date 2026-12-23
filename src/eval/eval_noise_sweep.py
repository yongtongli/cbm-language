"""Evaluate one AC policy of the Case I language-informativeness sweep (Figures 5 and 6).

The policy trained with noise probability eps is evaluated in the
SG simulator with the same noise.  --noise report (default): with probability eps a report is
drawn independently of the state and the filter uses the mixture likelihood; --noise uniform:
with probability eps the filter replaces the likelihood by the uniform one.  The P(maintain) threshold is selected on
validation rollouts (env seed val_seed + seed); test rollouts with env seed 20000 + seed give the
mean total cost, and rollouts with env seed seed + 1 the mean discounted cost from the initial
belief, V(b_0).  The offline training data use env seed = seed.

    python src/eval/eval_noise_sweep.py --eps 0.25 --seed 42 --ckpt outputs/sg_rnoise/ac_e0.25_s42/policy_net.pt \
        --out_csv outputs/sg_rnoise/eval_e0.25_s42.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import contextlib
import csv
import io

import numpy as np
import torch

from env import BeliefEnv, HandlerOnlineEnv, load_env_and_model
from eval import evaluate, select_action, tune_action_threshold
from models import PolicyNet


@torch.no_grad()
def discounted_value(model, env, threshold, n_episodes, horizon, gamma):
    vals = np.zeros(n_episodes)
    for e in range(n_episodes):
        obs = env.reset()
        for t in range(horizon):
            obs, cost, _ = env.step(select_action(model, obs, "ac", threshold))
            vals[e] += gamma**t * cost
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--noise", choices=["report", "uniform"], default="report")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_episodes", type=int, default=500)
    ap.add_argument("--val_episodes", type=int, default=100)
    ap.add_argument("--val_seed", type=int, default=10042)
    ap.add_argument("--test_seed_offset", type=int, default=20000,
                    help="cost test env seed = seed + offset; the offline data use env seed = seed")
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument(
        "--ckpt", required=True, help="AC policy trained with noise probability eps"
    )
    ap.add_argument("--labeled_csv", default="data/sg_trajectories.csv")
    ap.add_argument("--expert_csv", default="data/sg_informative.csv")
    ap.add_argument("--emission_model", default="outputs/sg_model/student_em.joblib")
    ap.add_argument("--t_bel", default="outputs/sg_model/t_bel.csv")
    ap.add_argument("--out_csv", required=True)
    a = ap.parse_args()
    if not 0.0 <= a.eps <= 1.0:
        ap.error("--eps must be between 0 and 1")
    torch.manual_seed(a.seed)

    with contextlib.redirect_stdout(io.StringIO()):
        raw, tm, t_bel, _ = load_env_and_model(
            labeled_csv=a.labeled_csv,
            expert_csv=a.expert_csv,
            emission_model=a.emission_model,
            t_bel_csv=a.t_bel,
            seed=a.seed,
        )

    def make_env(seed):
        env = HandlerOnlineEnv(
            t_run=raw.t_run,
            text_pools=raw.text_pools,
            c_maintenance=raw.c_maintenance,
            c_failure=raw.c_failure,
            seed=seed,
            report_noise=a.eps if a.noise == "report" else 0.0,
        )
        return BeliefEnv(
            env,
            tm,
            use_language=True,
            t_bel_run=t_bel,
            use_tau=True,
            tau_max=80,
            eval_mode=True,
            obs_noise=a.eps if a.noise == "uniform" else 0.0,
        )

    model = PolicyNet(5, 2, hidden=128)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()
    threshold, _ = tune_action_threshold(
        model,
        "ac",
        lambda: make_env(a.val_seed + a.seed),
        np.linspace(0.05, 0.95, 181),  # step 0.005
        a.val_episodes,
        a.horizon,
    )
    r = evaluate(model, "ac", make_env(a.seed + a.test_seed_offset), a.n_episodes, a.horizon, threshold)
    v = discounted_value(
        model, make_env(a.seed + 1), threshold, a.n_episodes, a.horizon, a.gamma
    )

    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "eps",
                "seed",
                "threshold",
                "mean_total_cost",
                "std_total_cost",
                "type4_hit_rate_pct",
                "v_b0",
                "v_b0_se",
            ]
        )
        w.writerow(
            [
                a.eps,
                a.seed,
                threshold,
                r["mean_total_cost"],
                r["std_total_cost"],
                r["type4_hit_rate_pct"],
                v.mean(),
                v.std(ddof=1) / np.sqrt(len(v)),
            ]
        )
    print(
        f"eps={a.eps} seed={a.seed} thr={threshold} cost={r['mean_total_cost']:.1f} V(b0)={v.mean():.1f}"
    )


if __name__ == "__main__":
    main()
