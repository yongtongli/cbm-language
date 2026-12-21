"""
Offline dataset generation for belief-RL.

Runs BeliefEnv with a mixed behavior policy (random + stochastic threshold)
and saves belief-state trajectories to disk.  Training scripts load this
fixed dataset instead of interacting with the environment.

Behavior policy
---------------
With probability eps_behavior, take a uniform-random action (coverage).
Otherwise, use a threshold rule: maintain if P(degraded) = b[2]+b[3] > delta,
where delta is drawn once per episode from Uniform(delta_lo, delta_hi).
Varying delta across episodes ensures the dataset contains maintenance
demonstrations across a wide range of belief states, improving coverage
for offline RL.
The behavior log-probability is stored so that PPO's importance ratio is
well-defined at training time.

Output: data/dataset_{lang|nolang}.npz  with arrays
    obs       (N, H, obs_dim)  float32  — belief states fed to policy
    actions   (N, H)           int32
    costs     (N, H)           float32
    next_obs  (N, H, obs_dim)  float32
    logp_b    (N, H)           float32  — log π_behavior(a|s)

Usage
-----
    python generate_dataset.py --lang --episodes 3000 --outdir data/
    python generate_dataset.py        --episodes 3000 --outdir data/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import numpy as np

from env import BeliefEnv, DEFAULT_EXPERT, DEFAULT_VAGUE_POOL, load_env_and_model


def behavior_action(obs: np.ndarray, eps: float, threshold: float):
    """Mixed behavior: random w.p. eps, threshold otherwise.

    threshold is sampled once per episode from Uniform(delta_lo, delta_hi).
    Returns (action, log_prob_of_action_under_behavior).
    """
    b_deg = float(obs[2] + obs[3])  # b(s_{K-1}) + b(s_K): degraded + failure
    if np.random.rand() < eps:
        action = int(np.random.randint(0, 2))
    else:
        action = 1 if b_deg > threshold else 0
    # Marginal probability under this episode's behavior policy
    p_maintain = eps * 0.5 + (1.0 - eps) * (1.0 if b_deg > threshold else 0.0)
    p_act = p_maintain if action == 1 else (1.0 - p_maintain)
    logp = float(np.log(p_act + 1e-8))
    return action, logp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lang",
        action="store_true",
        help="use generative language-emission belief updates",
    )
    ap.add_argument(
        "--vague",
        action="store_true",
        help="use vague text pool instead of expert pool",
    )
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument(
        "--eps_behavior",
        type=float,
        default=0.2,
        help="fraction of random actions in behavior policy",
    )
    ap.add_argument(
        "--delta_lo",
        type=float,
        default=0.0,
        help="lower bound of per-episode threshold Uniform(delta_lo, delta_hi)",
    )
    ap.add_argument(
        "--delta_hi",
        type=float,
        default=0.5,
        help="upper bound of per-episode threshold",
    )
    ap.add_argument("--use_tau", action="store_true", default=True)
    ap.add_argument("--no_use_tau", action="store_false", dest="use_tau")
    ap.add_argument("--tau_max", type=int, default=80)
    ap.add_argument("--lang_alpha", type=float, default=1.0)
    ap.add_argument(
        "--report_noise",
        type=float,
        default=0.0,
        help="probability that a report is drawn independently of the state",
    )
    ap.add_argument(
        "--obs_noise",
        type=float,
        default=0.0,
        help="probability that a report's likelihood is replaced by the uniform one",
    )
    ap.add_argument("--c_maintenance", type=float, default=100.0)
    ap.add_argument("--c_failure", type=float, default=500.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="data")
    ap.add_argument(
        "--labeled_csv",
        type=str,
        default=None,
        help="override labeled CSV for T_sim/T_bel (default: env.py DEFAULT_LABELED)",
    )
    ap.add_argument(
        "--expert_csv",
        type=str,
        default=None,
        help="override informative text pool CSV",
    )
    ap.add_argument(
        "--vague_csv", type=str, default=None, help="override vague text pool CSV"
    )
    ap.add_argument(
        "--emission_model",
        type=str,
        default=None,
        help="override generative text-emission model path",
    )
    ap.add_argument("--t_bel", type=str, default=None, help="override T_bel CSV path")
    ap.add_argument(
        "--allow_partial_pool",
        action="store_true",
        help="smoke tests only: drop rollout texts missing from the embedding cache",
    )
    ap.add_argument(
        "--rand_init",
        action="store_true",
        help="randomise initial state each episode (covers full belief space)",
    )
    args = ap.parse_args()

    np.random.seed(args.seed)

    default_vague = args.vague_csv if args.vague_csv else DEFAULT_VAGUE_POOL
    default_expert = args.expert_csv if args.expert_csv else DEFAULT_EXPERT
    expert_csv = default_vague if args.vague else default_expert

    load_kwargs = dict(
        seed=args.seed,
        c_maintenance=args.c_maintenance,
        c_failure=args.c_failure,
        allow_partial_pool=args.allow_partial_pool,
    )
    if args.labeled_csv:
        load_kwargs["labeled_csv"] = args.labeled_csv
    if args.emission_model:
        load_kwargs["emission_model"] = args.emission_model
    if args.t_bel:
        load_kwargs["t_bel_csv"] = args.t_bel
    raw_env, text_model, t_bel, _ = load_env_and_model(
        expert_csv=expert_csv, **load_kwargs
    )
    raw_env.report_noise = args.report_noise
    env = BeliefEnv(
        raw_env,
        text_model,
        use_language=(args.lang or args.vague),
        t_bel_run=t_bel,
        use_tau=args.use_tau,
        tau_max=args.tau_max,
        lang_alpha=args.lang_alpha,
        obs_noise=args.obs_noise,
        eval_mode=True,
    )  # fixed T_bel (mean), no Thompson sampling

    obs_dim = env.obs_dim
    N, H = args.episodes, args.horizon
    all_obs = np.zeros((N, H, obs_dim), dtype=np.float32)
    all_acts = np.zeros((N, H), dtype=np.int32)
    all_costs = np.zeros((N, H), dtype=np.float32)
    all_next_obs = np.zeros((N, H, obs_dim), dtype=np.float32)
    all_logp_b = np.zeros((N, H), dtype=np.float32)

    for ep in range(N):
        threshold = np.random.uniform(args.delta_lo, args.delta_hi)
        init_state = (
            int(np.random.choice(4, p=[0.5, 0.3, 0.15, 0.05])) if args.rand_init else 0
        )
        obs = env.reset(init_state=init_state)
        for t in range(H):
            action, logp = behavior_action(obs, args.eps_behavior, threshold)
            obs_next, cost, _ = env.step(action)

            all_obs[ep, t] = obs
            all_acts[ep, t] = action
            all_costs[ep, t] = cost
            all_next_obs[ep, t] = obs_next
            all_logp_b[ep, t] = logp
            obs = obs_next

        if (ep + 1) % 500 == 0:
            print(f"  collected {ep + 1}/{N} episodes")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = "lang" if (args.lang or args.vague) else "nolang"
    out_path = outdir / f"dataset_{tag}.npz"
    np.savez_compressed(
        str(out_path),
        obs=all_obs,
        actions=all_acts,
        costs=all_costs,
        next_obs=all_next_obs,
        logp_b=all_logp_b,
    )
    print(f"Saved {N} episodes × {H} steps → {out_path}")
    print(f"  obs_dim={obs_dim}, total transitions={N * H:,}")


if __name__ == "__main__":
    main()
