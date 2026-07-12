"""Policy alpha-sweep map (informativeness alpha = 1.0..0.0) for AC/PPO/SAC on the SG benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models import PolicyNet
from env import load_env_and_model, BeliefEnv, DEFAULT_LABELED, DEFAULT_EXPERT

# Run from the repo root after run_sg.sh so these match its outputs/ layout.
SG_LABELED = DEFAULT_LABELED
SG_EXPERT = DEFAULT_EXPERT
SVM_MODEL = "outputs/sg_svm/text_voyage_model.joblib"
T_BEL = "outputs/sg_svm/t_bel_run.csv"

OBS_DIM = 5
N_ACTIONS = 2
HIDDEN = 128
TAU_MAX = 80

ALGOS = ["ac", "ppo", "sac"]
DEFAULT_ALPHAS = [1.0, 0.75, 0.5, 0.25, 0.0]

C_RUN = "#2f78bd"
C_MAINTAIN = "#c43c32"

CORNER_XY = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
CORNER_COLORS = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]


def ckpt_path(algo: str, alpha: float) -> str:
    if alpha == 1.0:
        return f"outputs/sg_{algo}_lang/policy_net.pt"
    elif alpha == 0.0:
        return f"outputs/sg_{algo}_nolang/policy_net.pt"
    else:
        return f"outputs/sg_{algo}_alpha{alpha}/policy_net.pt"


def load_policy(path: str) -> PolicyNet:
    net = PolicyNet(OBS_DIM, N_ACTIONS, HIDDEN)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    return net


def sample_beliefs(n: int, rng: np.random.Generator) -> np.ndarray:
    n_uni = int(n * 0.40)
    n_edge = int(n * 0.30)
    n_spike = n - n_uni - n_edge
    uni = rng.dirichlet([1.0] * 4, size=n_uni)
    edge = rng.dirichlet([0.3] * 4, size=n_edge)
    per_corner = n_spike // 4
    spikes = []
    for i in range(4):
        a = [1.0] * 4
        a[i] = 8.0
        spikes.append(rng.dirichlet(a, size=per_corner))
    beliefs = np.vstack([uni, edge, *spikes]).astype(np.float32)
    rng.shuffle(beliefs)
    return beliefs


def project_barycentric(beliefs: np.ndarray):
    return beliefs[:, 1] + beliefs[:, 2], beliefs[:, 2] + beliefs[:, 3]


def greedy_action(net: PolicyNet, beliefs: np.ndarray, tau_norm: float) -> np.ndarray:
    tau_col = np.full((len(beliefs), 1), tau_norm, dtype=np.float32)
    obs = np.hstack([beliefs, tau_col])
    with torch.no_grad():
        logits = net(torch.from_numpy(obs))
    return logits.argmax(dim=-1).numpy()


def collect_trajectory(net: PolicyNet, alpha: float, n_episodes: int, horizon: int, seed: int = 0):
    use_lang = alpha > 0.0
    raw_env, text_model, t_bel, class_prior = load_env_and_model(
        labeled_csv=SG_LABELED,
        expert_csv=SG_EXPERT,
        svm_model=SVM_MODEL,
        t_bel_csv=T_BEL,
        seed=seed,
    )
    benv = BeliefEnv(
        raw_env,
        text_model,
        use_language=use_lang,
        t_bel_run=t_bel,
        class_prior=class_prior,
        use_tau=True,
        tau_max=TAU_MAX,
        eval_mode=True,
        lang_alpha=alpha,
    )

    all_b, all_a, all_tau = [], [], []
    for _ in range(n_episodes):
        obs = benv.reset()
        for _ in range(horizon):
            all_b.append(obs[:4].copy())
            with torch.no_grad():
                action = net(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax(-1).item()
            all_a.append(action)
            all_tau.append(obs[4])
            obs, _, _ = benv.step(action)

    beliefs_t = np.array(all_b, dtype=np.float32)
    actions_t = np.array(all_a, dtype=np.int32)
    taus_t = np.array(all_tau, dtype=np.float32)
    xv, yv = project_barycentric(beliefs_t)
    return xv, yv, actions_t, taus_t


def draw_panel(
    ax,
    net,
    beliefs,
    x,
    y,
    traj_xv,
    traj_yv,
    traj_actions,
    traj_taus,
    is_bottom_row,
    is_left_col,
    show_bg=True,
    bg_tau_norm=0.0,
):
    if show_bg:
        bg_a = greedy_action(net, beliefs, tau_norm=bg_tau_norm)
        run_bg = bg_a == 0
        ax.scatter(
            x[run_bg],
            y[run_bg],
            s=2.2,
            c=C_RUN,
            alpha=0.12,
            linewidths=0,
            zorder=2,
            rasterized=True,
        )
        ax.scatter(
            x[~run_bg],
            y[~run_bg],
            s=2.2,
            c=C_MAINTAIN,
            alpha=0.12,
            linewidths=0,
            zorder=2,
            rasterized=True,
        )

    sizes = 4.8 + traj_taus * 9.5
    run_m = traj_actions == 0
    ax.scatter(
        traj_xv[run_m],
        traj_yv[run_m],
        s=sizes[run_m],
        c=C_RUN,
        alpha=0.62,
        linewidths=0,
        zorder=6,
        rasterized=True,
    )
    ax.scatter(
        traj_xv[~run_m],
        traj_yv[~run_m],
        s=sizes[~run_m],
        c=C_MAINTAIN,
        alpha=0.62,
        linewidths=0,
        zorder=6,
        rasterized=True,
    )

    ax.plot([0, 1], [1, 0], "k--", lw=0.7, alpha=0.4)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])

    if is_bottom_row:
        ax.set_xlabel(r"$x = b_2 + b_3$", fontsize=8, labelpad=3)
    if is_left_col:
        ax.set_ylabel(r"$y = b_3 + b_4$", fontsize=8, labelpad=3)

    for (cx, cy), cc in zip(CORNER_XY, CORNER_COLORS):
        ax.scatter(cx, cy, s=70, c=cc, edgecolors="k", linewidths=0.6, zorder=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--algo",
        type=str,
        default=None,
        choices=["ac", "ppo", "sac"],
        help="single algo; omit for all three rows",
    )
    ap.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    ap.add_argument("--n_samples", type=int, default=25_000)
    ap.add_argument("--n_traj_ep", type=int, default=30)
    ap.add_argument("--traj_horizon", type=int, default=200)
    ap.add_argument("--no_bg", action="store_true")
    ap.add_argument("--bg_tau", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    algos = [args.algo] if args.algo else ALGOS
    alphas = args.alphas

    rng = np.random.default_rng(args.seed)
    beliefs = sample_beliefs(args.n_samples, rng)
    x, y = project_barycentric(beliefs)
    bg_tau_norm = args.bg_tau / TAU_MAX

    # load nets + trajectories
    nets = {}
    traj_data = {}
    for algo in algos:
        print(f"\nLoading {algo.upper()} …")
        for alpha in alphas:
            key = (algo, alpha)
            path = ckpt_path(algo, alpha)
            if not Path(path).exists():
                print(f"  [skip] {path}")
                nets[key] = traj_data[key] = None
                continue
            net = load_policy(path)
            nets[key] = net
            td = collect_trajectory(
                net, alpha, n_episodes=args.n_traj_ep, horizon=args.traj_horizon, seed=args.seed
            )
            traj_data[key] = td
            print(f"  α={alpha}: maintain={td[2].mean()*100:.1f}%")

    n_rows = len(algos)
    n_cols = len(alphas)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.85 * n_cols + 1.0, 4.15 * n_rows + 0.5), squeeze=False
    )
    fig.subplots_adjust(left=0.10, right=0.97, top=0.94, bottom=0.07, wspace=0.34, hspace=0.35)

    # Column labels report effective observation error epsilon = 1 - alpha.
    for ci, alpha in enumerate(alphas):
        eps = 1.0 - alpha
        col_label = r"$\varepsilon$" + f" = {eps:g}"
        axes[0][ci].set_title(col_label, fontsize=16, fontweight="bold", pad=5)

    # algo row labels — positioned close to the left edge of the subplot area
    top, bot = 0.94, 0.07
    for ri, algo in enumerate(algos):
        y_top = top - ri * (top - bot) / n_rows
        y_bot = top - (ri + 1) * (top - bot) / n_rows
        fig.text(
            0.072,
            (y_top + y_bot) / 2,
            algo.upper(),
            fontsize=18,
            fontweight="bold",
            ha="center",
            va="center",
            rotation=90,
            color="#222222",
        )

    for ri, algo in enumerate(algos):
        for ci, alpha in enumerate(alphas):
            ax = axes[ri][ci]
            key = (algo, alpha)

            if nets[key] is None:
                ax.text(
                    0.5,
                    0.5,
                    "checkpoint\nnot found",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="grey",
                )
                ax.set_xlim(-0.02, 1.02)
                ax.set_ylim(-0.02, 1.02)
                ax.set_aspect("equal")
                continue

            xv, yv, ta, taus = traj_data[key]
            draw_panel(
                ax,
                nets[key],
                beliefs,
                x,
                y,
                xv,
                yv,
                ta,
                taus,
                is_bottom_row=(ri == n_rows - 1),
                is_left_col=(ci == 0),
                show_bg=not args.no_bg,
                bg_tau_norm=bg_tau_norm,
            )

    run_patch = mpatches.Patch(color=C_RUN, label="run  (a = 0)")
    mnt_patch = mpatches.Patch(color=C_MAINTAIN, label="maintain  (a = 1)")
    corner_patches = [
        mpatches.Patch(color=CORNER_COLORS[0], label=r"$s_1$ healthy"),
        mpatches.Patch(color=CORNER_COLORS[1], label=r"$s_2$ degrading"),
        mpatches.Patch(color=CORNER_COLORS[2], label=r"$s_3$ issues"),
        mpatches.Patch(color=CORNER_COLORS[3], label=r"$s_4$ failure"),
    ]
    fig.legend(
        handles=[run_patch, mnt_patch] + corner_patches,
        loc="lower center",
        ncol=6,
        fontsize=18,
        bbox_to_anchor=(0.53, 0.0),
        framealpha=0.9,
    )

    tag = args.algo if args.algo else "all"
    suffix = "_nobg" if args.no_bg else f"_tau{args.bg_tau}"
    out = Path(args.outdir) / f"sg_alpha_sweep_{tag}{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
