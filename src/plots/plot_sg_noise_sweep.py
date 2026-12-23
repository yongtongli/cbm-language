"""
Case I language-informativeness sweep (policy-map figure): AC policy maps for report-noise probability eps
(with probability eps a report is drawn independently of the state; the filter uses the
mixture likelihood).

Columns: eps = 0, 0.25, 0.5, 0.75, 1 (training seed 42).  Policies come from the noise
sweep in run_sg.sh; actions use the validation-tuned P(maintain) threshold stored by
eval_noise_sweep.py.

    python src/plots/plot_sg_noise_sweep.py --algo ac --outdir outputs/sg_plots
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from models import PolicyNet
from env import load_env_and_model, BeliefEnv

# ── SG paths ──────────────────────────────────────────────────────────────────
SG_LABELED = "data/sg_trajectories.csv"
SG_EXPERT = "data/sg_informative.csv"
EMISSION_MODEL = "outputs/sg_model/student_em.joblib"
T_BEL = "outputs/sg_model/t_bel.csv"
RNOISE = "outputs/sg_rnoise"
CKPT_SEED = 42

# ── constants ─────────────────────────────────────────────────────────────────
OBS_DIM = 5
N_ACTIONS = 2
HIDDEN = 128
TAU_MAX = 80

ALGOS = ["ac", "ppo", "sac"]
DEFAULT_NOISE_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
THRESH = {}

C_RUN = "#2f78bd"
C_MAINTAIN = "#c43c32"

# Beliefs without a detected failure have b_4 = 0 and lie in the triangle of states 1-3.
CORNER_XY = [(0.0, 0.0), (1.0, 0.0), (0.5, np.sqrt(3) / 2)]
CORNER_COLORS = ["#2ca02c", "#ff7f0e", "#d62728"]


def ckpt_path(algo: str, eps: float) -> str:
    import csv

    path = f"{RNOISE}/{algo}_e{eps:g}_s{CKPT_SEED}/policy_net.pt"
    with open(f"{RNOISE}/eval_e{eps:g}_s{CKPT_SEED}.csv") as fh:
        THRESH[eps] = float(next(csv.DictReader(fh))["threshold"])
    return path


def thresholded(net, obs, eps):
    with torch.no_grad():
        p = torch.softmax(
            net(torch.as_tensor(obs, dtype=torch.float32).reshape(-1, OBS_DIM)), -1
        )[:, 1]
    return (p > THRESH[eps]).long().numpy()


def load_policy(path: str) -> PolicyNet:
    net = PolicyNet(OBS_DIM, N_ACTIONS, HIDDEN)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    return net


def sample_beliefs(n: int, rng: np.random.Generator) -> np.ndarray:
    """Beliefs the filter can reach without a detected failure: b_4 = 0 (so y <= x)."""
    n_uni = int(n * 0.40)
    n_edge = int(n * 0.30)
    n_spike = n - n_uni - n_edge
    uni = rng.dirichlet([1.0] * 3, size=n_uni)
    edge = rng.dirichlet([0.3] * 3, size=n_edge)
    per_corner = n_spike // 3
    spikes = []
    for i in range(3):
        a = [1.0] * 3
        a[i] = 8.0
        spikes.append(rng.dirichlet(a, size=per_corner))
    b3 = np.vstack([uni, edge, *spikes])
    beliefs = np.hstack([b3, np.zeros((len(b3), 1))]).astype(np.float32)
    rng.shuffle(beliefs)
    return beliefs


def project_barycentric(beliefs: np.ndarray):
    """Barycentric coordinates in the triangle with vertices s1 (0,0), s2 (1,0), s3 (1/2, sqrt3/2)."""
    return beliefs[:, 1] + 0.5 * beliefs[:, 2], np.sqrt(3) / 2 * beliefs[:, 2]


def greedy_action(
    net: PolicyNet, beliefs: np.ndarray, tau_norm: float, eps: float = 0.0
) -> np.ndarray:
    tau_col = np.full((len(beliefs), 1), tau_norm, dtype=np.float32)
    obs = np.hstack([beliefs, tau_col])
    return thresholded(net, obs, eps)


def collect_trajectory(
    net: PolicyNet, eps: float, n_episodes: int, horizon: int, seed: int = 0
):
    raw_env, text_model, t_bel, class_prior = load_env_and_model(
        labeled_csv=SG_LABELED,
        expert_csv=SG_EXPERT,
        emission_model=EMISSION_MODEL,
        t_bel_csv=T_BEL,
        seed=seed,
    )
    raw_env.report_noise = eps
    benv = BeliefEnv(
        raw_env,
        text_model,
        use_language=True,
        t_bel_run=t_bel,
        class_prior=class_prior,
        use_tau=True,
        tau_max=TAU_MAX,
        eval_mode=True,
    )

    all_b, all_a, all_tau = [], [], []
    for _ in range(n_episodes):
        obs = benv.reset()
        for _ in range(horizon):
            all_b.append(obs[:4].copy())
            action = int(thresholded(net, obs, eps)[0])
            all_a.append(action)
            all_tau.append(obs[4])
            obs, _, _ = benv.step(action)

    beliefs_t = np.array(all_b, dtype=np.float32)
    actions_t = np.array(all_a, dtype=np.int32)
    taus_t = np.array(all_tau, dtype=np.float32)
    keep = beliefs_t[:, 3] < 0.5  # beliefs at detected failures (b = e_4) are not shown
    beliefs_t, actions_t, taus_t = beliefs_t[keep], actions_t[keep], taus_t[keep]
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
    eps=0.0,
):
    if show_bg:
        bg_a = greedy_action(net, beliefs, tau_norm=bg_tau_norm, eps=eps)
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

    tri = np.array(CORNER_XY + [CORNER_XY[0]])
    ax.plot(tri[:, 0], tri[:, 1], color="#444444", lw=0.9, zorder=3)
    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.06, np.sqrt(3) / 2 + 0.06)
    ax.set_aspect("equal")
    ax.axis("off")
    for (cx, cy), cc in zip(CORNER_XY, CORNER_COLORS):
        ax.scatter(cx, cy, s=70, c=cc, edgecolors="k", linewidths=0.6, zorder=10)


# ── main ──────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--algo",
        type=str,
        default=None,
        choices=["ac", "ppo", "sac"],
        help="single algo; omit for all three rows",
    )
    ap.add_argument(
        "--noise_levels", type=float, nargs="+", default=DEFAULT_NOISE_LEVELS
    )
    ap.add_argument("--n_samples", type=int, default=25_000)
    ap.add_argument("--n_traj_ep", type=int, default=30)
    ap.add_argument("--traj_horizon", type=int, default=200)
    ap.add_argument("--no_bg", action="store_true")
    ap.add_argument("--bg_tau", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    algos = [args.algo] if args.algo else ALGOS
    noise_levels = args.noise_levels

    rng = np.random.default_rng(args.seed)
    beliefs = sample_beliefs(args.n_samples, rng)
    x, y = project_barycentric(beliefs)
    bg_tau_norm = args.bg_tau / TAU_MAX

    # load nets + trajectories
    nets = {}
    traj_data = {}
    for algo in algos:
        print(f"\nLoading {algo.upper()} …")
        for eps in noise_levels:
            key = (algo, eps)
            path = ckpt_path(algo, eps)
            if not Path(path).exists():
                print(f"  [skip] {path}")
                nets[key] = traj_data[key] = None
                continue
            net = load_policy(path)
            nets[key] = net
            td = collect_trajectory(
                net,
                eps,
                n_episodes=args.n_traj_ep,
                horizon=args.traj_horizon,
                seed=args.seed,
            )
            traj_data[key] = td
            print(f"  rho={eps:g}: maintain={td[2].mean()*100:.1f}%")

    n_rows = len(algos)
    n_cols = len(noise_levels)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.25 * n_cols + 0.8, 3.0 * n_rows + 0.9), squeeze=False
    )
    fig.subplots_adjust(
        left=0.02, right=0.985, top=0.86, bottom=0.2, wspace=0.28, hspace=0.34
    )

    for ci, eps in enumerate(noise_levels):
        col_label = r"$\rho$" + f" = {eps:g}"
        axes[0][ci].set_title(col_label, fontsize=20, fontweight="bold", pad=5)

    # algo row labels — positioned close to the left edge of the subplot area
    top, bot = 0.94, 0.07
    if n_rows > 1:
        for ri, algo in enumerate(algos):
            y_top = top - ri * (top - bot) / n_rows
            y_bot = top - (ri + 1) * (top - bot) / n_rows
            fig.text(
                0.045,
                (y_top + y_bot) / 2,
                algo.upper(),
                fontsize=20,
                fontweight="bold",
                ha="center",
                va="center",
                rotation=90,
                color="#222222",
            )

    for ri, algo in enumerate(algos):
        for ci, eps in enumerate(noise_levels):
            ax = axes[ri][ci]
            key = (algo, eps)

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
                eps=eps,
            )

    run_patch = mpatches.Patch(color=C_RUN, label="run  (a = 0)")
    mnt_patch = mpatches.Patch(color=C_MAINTAIN, label="maintain  (a = 1)")
    corner_patches = [
        mpatches.Patch(color=CORNER_COLORS[0], label=r"$s_1$ healthy"),
        mpatches.Patch(color=CORNER_COLORS[1], label=r"$s_2$ degrading"),
        mpatches.Patch(color=CORNER_COLORS[2], label=r"$s_3$ issues"),
    ]
    legend_cols = 5
    fig.legend(
        handles=[run_patch, mnt_patch] + corner_patches,
        loc="lower center",
        ncol=legend_cols,
        fontsize=17,
        bbox_to_anchor=(0.53, 0.025),
        framealpha=0.92,
    )

    tag = args.algo if args.algo else "all"
    suffix = "_nobg" if args.no_bg else f"_tau{args.bg_tau}"
    out = Path(args.outdir) / f"sg_noise_sweep_{tag}{suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
