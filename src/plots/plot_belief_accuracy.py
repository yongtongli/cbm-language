"""Belief-state matching rate for informative/vague/no-language, Case Study I.

Over many always-run rollouts, reports the fraction of time steps where
argmax_s b_t(s) matches the simulated latent state s_t.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env import (
    load_env_and_model,
    BeliefEnv,
    DEFAULT_LABELED,
    DEFAULT_EXPERT,
    DEFAULT_VAGUE_POOL,
)

# Run from the repo root after run_sg.sh so these match its outputs/ layout.
SG_LABELED = DEFAULT_LABELED
SG_EXPERT = DEFAULT_EXPERT
SG_VAGUE = DEFAULT_VAGUE_POOL
EMISSION_MODEL = "outputs/sg_model/student_em.joblib"
T_BEL = "outputs/sg_model/t_bel.csv"

CONDITIONS = ["Informative\nlanguage", "Vague\nlanguage", "No\nlanguage"]
COND_KEYS = ["lang", "vague", "nolang"]
COLORS = ["#2f78bd", "#7aa6d6", "#b8c0cc"]


def make_env(cond: str, seed: int) -> BeliefEnv:
    use_lang = cond in ("lang", "vague")
    expert_csv = SG_VAGUE if cond == "vague" else SG_EXPERT
    raw_env, text_model, t_bel, class_prior = load_env_and_model(
        labeled_csv=SG_LABELED,
        expert_csv=expert_csv,
        emission_model=EMISSION_MODEL,
        t_bel_csv=T_BEL,
        seed=seed,
    )
    return BeliefEnv(
        raw_env,
        text_model,
        use_language=use_lang,
        t_bel_run=t_bel,
        class_prior=class_prior,
        use_tau=True,
        tau_max=80,
        eval_mode=True,
        lang_alpha=1.0,
    )


def run_episode(env: BeliefEnv, max_horizon: int):
    """Always-run until failure or max_horizon. Returns beliefs (T×4), states (T,)."""
    obs = env.reset()
    beliefs = [obs[:4].copy()]
    true_states = [0]
    for _ in range(max_horizon - 1):
        obs, _, true_state = env.step(0)
        beliefs.append(obs[:4].copy())
        true_states.append(int(true_state))
        if true_state == 3:
            break
    return np.array(beliefs, dtype=np.float32), np.array(true_states)


def matching_rate(cond: str, n_episodes: int, max_horizon: int, seed: int) -> float:
    hits, total = 0, 0
    for i in range(n_episodes):
        env = make_env(cond, seed + i)
        beliefs, true_states = run_episode(env, max_horizon)
        hits += int((beliefs.argmax(axis=1) == true_states).sum())
        total += len(true_states)
    return 100.0 * hits / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=500)
    ap.add_argument("--max_horizon", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="figures")
    args = ap.parse_args()

    values = [
        matching_rate(c, args.n_episodes, args.max_horizon, args.seed)
        for c in COND_KEYS
    ]

    out = Path(args.outdir) / "sg_belief_accuracy.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    x = np.arange(len(CONDITIONS))
    bars = ax.bar(
        x, values, color=COLORS, width=0.58, edgecolor="#222222", linewidth=0.7
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Belief-state matching rate (%)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(CONDITIONS, fontsize=11)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="y", color="#d9dde5", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="#222222",
        )

    fig.tight_layout(pad=1.1)
    fig.savefig(out, dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
    for cond, val in zip(COND_KEYS, values):
        print(f"  {cond}: {val:.1f}%")


if __name__ == "__main__":
    main()
