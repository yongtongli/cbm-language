"""Belief heatmaps for the informative, vague and no-language conditions (Case I).

Each panel shows b_t(s) for states 1-4 over time, with the true state as a red line. The
three panels share the simulator seed, so the state path is the same and only the reports
differ.

    python src/plots/plot_belief_heatmap.py --outdir outputs/sg_plots
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap

from env import load_env_and_model, BeliefEnv

SG_LABELED = "data/sg_trajectories.csv"
SG_EXPERT = "data/sg_informative.csv"
SG_VAGUE = "data/sg_vague.csv"
EMISSION_MODEL = "outputs/sg_model/student_em.joblib"
T_BEL = "outputs/sg_model/t_bel.csv"

STATE_LABELS = [r"$s_1$ healthy", r"$s_2$ degrading", r"$s_3$ issue", r"$s_4$ failure"]
COND_TITLES = ["Informative", "Vague", "No language"]
COND_KEYS = ["lang", "vague", "nolang"]

CMAP = LinearSegmentedColormap.from_list("belief", ["#ffffff", "#08519c"], N=256)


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


def collect(seed: int, max_horizon: int):
    results = {}
    for cond in COND_KEYS:
        env = make_env(cond, seed)
        b, s = run_episode(env, max_horizon)
        results[cond] = (b, s)
    min_T = min(len(results[c][0]) for c in COND_KEYS)
    for c in COND_KEYS:
        b, s = results[c]
        results[c] = (b[:min_T], s[:min_T])
    return results


def plot_panel(
    ax, beliefs: np.ndarray, true_states: np.ndarray, title: str, show_yticks: bool
):
    data = beliefs.T  # 4 × T
    T = data.shape[1]
    im = ax.imshow(
        data,
        aspect="auto",
        origin="upper",
        cmap=CMAP,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax.plot(
        np.arange(T), true_states, color="#c7362f", linewidth=2.0, alpha=0.95, zorder=5
    )
    ax.scatter(np.arange(T), true_states, s=18, color="#c7362f", zorder=6, linewidths=0)
    ax.set_xlim(-0.5, T - 0.5)
    ax.set_ylim(3.5, -0.5)
    ax.set_xlabel("Time step $t$", fontsize=14)
    ax.set_title(title, fontsize=17, fontweight="bold", pad=9)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(STATE_LABELS if show_yticks else [], fontsize=15)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=16))
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=15, pad=5)
    for y in [0.5, 1.5, 2.5]:
        ax.axhline(y, color="white", linewidth=0.7, alpha=0.6)
    return im


def main():
    ap = argparse.ArgumentParser()
    # Seed 33 is the episode (among seeds 0-279 that reach state 4 through states 1-3 in 12-30
    # steps) whose match rates are closest to the 500-episode means.
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--max_horizon", type=int, default=120)
    ap.add_argument("--n_episodes", type=int, default=1)
    ap.add_argument("--outdir", type=str, default="outputs")
    args = ap.parse_args()

    if args.n_episodes == 1:
        results = collect(args.seed, args.max_horizon)
    else:
        agg = {c: [] for c in COND_KEYS}
        ref_s = None
        for i in range(args.n_episodes):
            r = collect(args.seed + i, args.max_horizon)
            min_T = min(len(r[c][0]) for c in COND_KEYS)
            for c in COND_KEYS:
                agg[c].append(r[c][0][:min_T])
            if ref_s is None:
                ref_s = r["lang"][1][:min_T]
        min_T = min(a.shape[0] for c in COND_KEYS for a in agg[c])
        results = {
            c: (np.stack([a[:min_T] for a in agg[c]]).mean(0), ref_s[:min_T])
            for c in COND_KEYS
        }

    plt.rcParams.update(
        {
            "axes.spines.top": True,
            "axes.spines.right": True,
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(20.0, 4.3), gridspec_kw={"wspace": 0.05})

    for ci, cond in enumerate(COND_KEYS):
        beliefs, true_states = results[cond]
        plot_panel(
            axes[ci], beliefs, true_states, title=COND_TITLES[ci], show_yticks=(ci == 0)
        )

    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(
        sm, ax=axes.tolist(), orientation="vertical", fraction=0.012, pad=0.012
    )
    cbar.set_label(r"Belief $b_t(s_i)$", fontsize=13)
    cbar.ax.tick_params(labelsize=12)

    out = Path(args.outdir) / "belief_heatmap_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=320, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved: {out}  (T={len(results['lang'][0])} steps, seed={args.seed})")


if __name__ == "__main__":
    main()
