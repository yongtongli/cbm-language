"""
Unified evaluation for all algorithms.

Usage:
    python eval.py --algo dqn --with_ckpt outputs/dqn_lang/q_net.pt \
                              --without_ckpt outputs/dqn_nolang/q_net.pt \
                              --outdir outputs/eval_dqn

    python eval.py --algo ppo --with_ckpt outputs/ppo_lang/policy_net.pt \
                              --without_ckpt outputs/ppo_nolang/policy_net.pt \
                              --outdir outputs/eval_ppo

Same for --algo ac and --algo sac.

For DQN  : model is QNet,    greedy = argmin Q
For others: model is PolicyNet, greedy = argmax logits
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import csv
import contextlib
import io

import numpy as np
import torch

from env import (
    BeliefEnv,
    HandlerOnlineEnv,
    load_env_and_model,
    DEFAULT_EXPERT,
    DEFAULT_VAGUE_POOL,
)
from models import PolicyNet, QNet


# ---------------------------------------------------------------------------
# Greedy action selection
# ---------------------------------------------------------------------------
@torch.no_grad()
def select_action(model, obs: np.ndarray, algo: str, action_threshold=None) -> int:
    x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    out = model(x)
    if algo == "dqn":
        return int(out.argmin(1).item())
    if action_threshold is not None:
        prob_maintain = torch.softmax(out, dim=1)[0, 1].item()
        return int(prob_maintain > action_threshold)
    return int(out.argmax(1).item())


# ---------------------------------------------------------------------------
# Rollout evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model,
    algo: str,
    env: BeliefEnv,
    n_episodes: int,
    horizon: int,
    action_threshold=None,
):
    total_costs, type4_hits, maint_costs, fail_costs = [], [], [], []
    c_m, c_f = env.env.c_maintenance, env.env.c_failure

    for _ in range(n_episodes):
        obs = env.reset()
        ep_cost = hit4 = ep_maint = ep_fail = 0

        for _ in range(horizon):
            action = select_action(model, obs, algo, action_threshold)
            obs, cost, next_state = env.step(action)
            ep_cost += cost
            ep_maint += cost if cost == c_m else 0.0
            ep_fail += cost if cost == c_f else 0.0
            if next_state == 3:
                hit4 += 1

        total_costs.append(ep_cost)
        type4_hits.append(hit4)
        maint_costs.append(ep_maint)
        fail_costs.append(ep_fail)

    costs = np.array(total_costs, dtype=np.float64)
    hits = np.array(type4_hits, dtype=np.float64)
    return {
        "mean_total_cost": float(costs.mean()),
        "std_total_cost": float(costs.std()),
        "avg_step_cost": float(costs.mean() / horizon),
        "mean_type4_hits": float(hits.mean()),
        "type4_hit_rate_pct": float(hits.mean() / horizon * 100),
        "mean_maintenance_cost": float(np.mean(maint_costs)),
        "mean_failure_cost": float(np.mean(fail_costs)),
        "episode_costs": costs,
    }


def tune_action_threshold(
    model, algo: str, env_factory, thresholds, n_episodes: int, horizon: int
):
    """Select the deployment threshold with the lowest validation cost."""
    if algo == "dqn":
        return None, evaluate(model, algo, env_factory(), n_episodes, horizon)

    best_threshold = None
    best_result = None
    best_cost = float("inf")
    for threshold in thresholds:
        with contextlib.redirect_stdout(io.StringIO()):
            env = env_factory()
        result = evaluate(
            model, algo, env, n_episodes, horizon, action_threshold=float(threshold)
        )
        cost = result["mean_total_cost"]
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)
            best_result = result
    return best_threshold, best_result


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def maybe_plot(result_csv: Path, fig_path: Path, algo: str, horizon: int):
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
    except Exception:
        print("plot skipped: install pandas + matplotlib")
        return

    df = pd.read_csv(result_csv)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    bars = axes[0].bar(
        df["setting"], df["mean_total_cost"], yerr=df["std_total_cost"], capsize=6
    )
    axes[0].set_title(f"{algo.upper()} Mean Total Cost (horizon={horizon})")
    axes[0].grid(axis="y", alpha=0.3)
    for b, v in zip(bars, df["mean_total_cost"]):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars1 = axes[1].bar(df["setting"], df["avg_step_cost"], color="#1f77b4")
    axes[1].set_title("Avg Step Cost")
    axes[1].grid(axis="y", alpha=0.3)
    for b, v in zip(bars1, df["avg_step_cost"]):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars2 = axes[2].bar(df["setting"], df["type4_hit_rate_pct"], color="#d62728")
    axes[2].set_title("Type-4 Hit Rate (%)")
    axes[2].set_ylabel("%")
    axes[2].grid(axis="y", alpha=0.3)
    for b, v in zip(bars2, df["type4_hit_rate_pct"]):
        axes[2].text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle(f"Language Quality Comparison — {algo.upper()}", fontsize=13)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"saved plot: {fig_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["dqn", "ppo", "ac", "sac"])
    ap.add_argument(
        "--with_ckpt",
        required=True,
        help="checkpoint trained WITH informative language",
    )
    ap.add_argument(
        "--without_ckpt", required=True, help="checkpoint trained WITHOUT language"
    )
    ap.add_argument(
        "--vague_ckpt",
        default=None,
        help="checkpoint trained WITH vague language (optional)",
    )
    ap.add_argument("--n_episodes", type=int, default=500)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--use_tau", action="store_true", default=True)
    ap.add_argument("--no_use_tau", action="store_false", dest="use_tau")
    ap.add_argument("--tau_max", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="outputs/eval")
    ap.add_argument("--no_plot", action="store_true")
    ap.add_argument(
        "--action_threshold",
        type=float,
        default=None,
        help="optional deployment threshold for P(a=maintain); "
        "if omitted, uses argmax logits",
    )
    ap.add_argument(
        "--tune_thresholds",
        action="store_true",
        help="tune a separate deployment threshold for each "
        "information setting on validation rollouts",
    )
    ap.add_argument("--threshold_min", type=float, default=0.05)
    ap.add_argument("--threshold_max", type=float, default=0.95)
    ap.add_argument("--threshold_steps", type=int, default=181)  # step 0.005
    ap.add_argument("--val_episodes", type=int, default=100)
    ap.add_argument("--val_seed", type=int, default=10042)
    ap.add_argument("--inf_test_seed_offset", type=int, default=20000,
                    help="informative test env seed = seed + offset; the offline data use env seed = seed")
    ap.add_argument(
        "--risk_feature",
        action="store_true",
        help="policy input includes the predicted next-period failure probability",
    )
    ap.add_argument(
        "--thresholds_from",
        type=str,
        default=None,
        help="compare.csv whose action_threshold per setting is reused "
        "instead of tuning (e.g. English thresholds for drift pools)",
    )
    ap.add_argument(
        "--labeled_csv",
        type=str,
        default=None,
        help="override labeled CSV (for T_sim/T_bel)",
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
        help="override the fitted text-emission model path",
    )
    ap.add_argument("--t_bel", type=str, default=None, help="override T_bel CSV path")
    ap.add_argument(
        "--lang_alpha_informative",
        type=float,
        default=1.0,
        help="calibrated likelihood temperature for the informative pool",
    )
    ap.add_argument(
        "--lang_alpha_vague",
        type=float,
        default=1.0,
        help="calibrated likelihood temperature for the vague pool",
    )
    ap.add_argument("--c_maintenance", type=float, default=100.0)
    ap.add_argument("--c_failure", type=float, default=500.0)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    expert_csv = args.expert_csv if args.expert_csv else DEFAULT_EXPERT
    vague_csv = args.vague_csv if args.vague_csv else DEFAULT_VAGUE_POOL

    load_kwargs = {"c_maintenance": args.c_maintenance, "c_failure": args.c_failure}
    if args.labeled_csv:
        load_kwargs["labeled_csv"] = args.labeled_csv
    if args.emission_model:
        load_kwargs["emission_model"] = args.emission_model
    if args.t_bel:
        load_kwargs["t_bel_csv"] = args.t_bel

    def load_bundle(expert_pool, seed):
        raw, tm, tb, prior = load_env_and_model(
            expert_csv=expert_pool, seed=seed, **load_kwargs
        )
        return {
            "t_run": raw.t_run,
            "text_pools": raw.text_pools,
            "c_maintenance": raw.c_maintenance,
            "c_failure": raw.c_failure,
            "text_model": tm,
            "t_bel": tb,
            "class_prior": prior,
        }

    informative_bundle = load_bundle(expert_csv, args.seed)
    vague_bundle = load_bundle(vague_csv, args.seed + 2) if args.vague_ckpt else None

    _tmp_raw = HandlerOnlineEnv(
        t_run=informative_bundle["t_run"],
        text_pools=informative_bundle["text_pools"],
        c_maintenance=informative_bundle["c_maintenance"],
        c_failure=informative_bundle["c_failure"],
        seed=args.seed,
    )
    _tmp_env = BeliefEnv(
        _tmp_raw,
        informative_bundle["text_model"],
        use_language=True,
        t_bel_run=informative_bundle["t_bel"],
        class_prior=informative_bundle["class_prior"],
        use_tau=args.use_tau,
        tau_max=args.tau_max,
        risk_feature=args.risk_feature,
    )
    in_dim = _tmp_env.obs_dim

    def load_model(ckpt_path):
        if args.algo == "dqn":
            m = QNet(in_dim, 2, hidden=args.hidden)
        else:
            m = PolicyNet(in_dim, 2, hidden=args.hidden)
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        m.eval()
        return m

    model_with = load_model(args.with_ckpt)
    model_without = load_model(args.without_ckpt)

    model_vague = load_model(args.vague_ckpt) if args.vague_ckpt else None

    def make_env(bundle, use_language, seed, lang_alpha=1.0):
        raw = HandlerOnlineEnv(
            t_run=bundle["t_run"],
            text_pools=bundle["text_pools"],
            c_maintenance=bundle["c_maintenance"],
            c_failure=bundle["c_failure"],
            seed=seed,
        )
        return BeliefEnv(
            raw,
            bundle["text_model"],
            use_language=use_language,
            t_bel_run=bundle["t_bel"],
            class_prior=bundle["class_prior"],
            use_tau=args.use_tau,
            tau_max=args.tau_max,
            eval_mode=True,
            lang_alpha=lang_alpha,
            risk_feature=args.risk_feature,
        )

    settings = [
        {
            "label": "informative_lang",
            "model": model_with,
            "bundle": informative_bundle,
            "use_language": True,
            "lang_alpha": args.lang_alpha_informative,
            "test_seed": args.seed + args.inf_test_seed_offset,
            "val_seed": args.val_seed,
        },
        {
            "label": "no_lang",
            "model": model_without,
            "bundle": informative_bundle,
            "use_language": False,
            "test_seed": args.seed + 1,
            "val_seed": args.val_seed + 1,
        },
    ]
    if model_vague:
        settings.insert(
            1,
            {
                "label": "vague_lang",
                "model": model_vague,
                "bundle": vague_bundle,
                "use_language": True,
                "lang_alpha": args.lang_alpha_vague,
                "test_seed": args.seed + 2,
                "val_seed": args.val_seed + 2,
            },
        )

    print(
        f"\nEvaluating {args.algo.upper()} — {args.n_episodes} episodes × {args.horizon} steps"
    )
    thresholds = np.linspace(
        args.threshold_min, args.threshold_max, args.threshold_steps
    )

    fixed = {}
    if args.thresholds_from:
        import pandas as pd

        ref = pd.read_csv(args.thresholds_from)
        fixed = {
            r.setting: (
                None if pd.isna(r.action_threshold) else float(r.action_threshold)
            )
            for r in ref.itertuples()
        }

    rows = []
    for item in settings:
        threshold = args.action_threshold
        val_result = None
        if item["label"] in fixed:
            threshold = fixed[item["label"]]
            print(f"  fixed {item['label']:<18} threshold={threshold}")
        elif args.tune_thresholds:
            env_factory = lambda item=item: make_env(
                item["bundle"],
                item["use_language"],
                item["val_seed"],
                item.get("lang_alpha", 1.0),
            )
            threshold, val_result = tune_action_threshold(
                item["model"],
                args.algo,
                env_factory,
                thresholds,
                args.val_episodes,
                args.horizon,
            )
            print(
                f"  tuned {item['label']:<18} threshold={threshold} "
                f"val_cost={val_result['mean_total_cost']:.1f}"
            )

        env_test = make_env(
            item["bundle"],
            item["use_language"],
            item["test_seed"],
            item.get("lang_alpha", 1.0),
        )
        result = evaluate(
            item["model"], args.algo, env_test, args.n_episodes, args.horizon, threshold
        )
        result["action_threshold"] = threshold
        rows.append((item["label"], result))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "compare.csv"
    fig_path = outdir / "compare.png"

    header = [
        "setting",
        "mean_total_cost",
        "std_total_cost",
        "avg_step_cost",
        "mean_type4_hits",
        "type4_hit_rate_pct",
        "action_threshold",
        "mean_maintenance_cost",
        "mean_failure_cost",
    ]

    with csv_path.open("w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(header)
        for label, r in rows:
            wtr.writerow(
                [
                    label,
                    r["mean_total_cost"],
                    r["std_total_cost"],
                    r["avg_step_cost"],
                    r["mean_type4_hits"],
                    r["type4_hit_rate_pct"],
                    r["action_threshold"],
                    r["mean_maintenance_cost"],
                    r["mean_failure_cost"],
                ]
            )

    print(
        f"\n{'Setting':<22} {'TotalCost':>10} {'StepCost':>10} "
        f"{'T4Hits':>8} {'T4Rate%':>8} {'Thresh':>8}"
    )
    print("-" * 72)
    for label, r in rows:
        print(
            f"{label:<22} {r['mean_total_cost']:>10.1f} {r['avg_step_cost']:>10.3f} "
            f"{r['mean_type4_hits']:>8.2f} {r['type4_hit_rate_pct']:>7.2f}% "
            f"{str(r['action_threshold']):>8}"
        )
    print(f"\nsaved: {csv_path}")

    if not args.no_plot:
        maybe_plot(csv_path, fig_path, args.algo, args.horizon)


if __name__ == "__main__":
    main()
