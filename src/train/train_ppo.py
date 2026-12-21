"""Offline PPO for cost minimization using stored behavior probabilities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import csv

import numpy as np
import torch
from torch import optim

from models import PolicyNet, ValueNet


def compute_gae(cost_seq, val_seq, last_v, gamma, lam):
    """Generalized Advantage Estimation on a single episode."""
    H = len(cost_seq)
    advantages = torch.zeros(H)
    gae, next_v = 0.0, last_v
    for t in reversed(range(H)):
        delta = cost_seq[t].item() + gamma * next_v - val_seq[t].item()
        gae = delta + gamma * lam * gae
        advantages[t] = gae
        next_v = val_seq[t].item()
    returns = advantages + val_seq.detach()
    return advantages, returns


def ppo_update(
    pnet,
    vnet,
    opt_pi,
    opt_v,
    batch,
    clip_eps,
    clip_vf,
    entropy_coef,
    train_iters,
    mb_size,
    target_kl,
):
    states = batch["obs"]
    actions = batch["actions"]
    old_logp = batch["old_logp"]
    old_vals = batch["old_vals"]
    returns = batch["returns"]

    adv = batch["adv"]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    adv = adv.clamp(-5.0, 5.0)

    n = states.shape[0]
    pi_loss_sum = v_loss_sum = ent_sum = 0.0
    updates = 0

    for _ in range(train_iters):
        perm = torch.randperm(n)
        for start in range(0, n, mb_size):
            mb = perm[start : start + mb_size]

            logits = pnet(states[mb])
            if not torch.isfinite(logits).all():
                raise FloatingPointError("PPO policy produced non-finite logits")
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(actions[mb])
            log_ratio = (logp - old_logp[mb]).clamp(-10.0, 10.0)
            ratio = log_ratio.exp()
            kl_approx = (old_logp[mb] - logp).mean().item()

            surr1 = ratio * adv[mb]
            surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv[mb]
            pi_loss = (
                torch.max(surr1, surr2).mean() - entropy_coef * dist.entropy().mean()
            )

            v_pred = vnet(states[mb])
            v_clipped = old_vals[mb] + (v_pred - old_vals[mb]).clamp(-clip_vf, clip_vf)
            v_loss = (
                0.5
                * torch.max(
                    (v_pred - returns[mb]).pow(2),
                    (v_clipped - returns[mb]).pow(2),
                ).mean()
            )

            opt_pi.zero_grad()
            pi_loss.backward()
            torch.nn.utils.clip_grad_norm_(pnet.parameters(), 1.0)
            opt_pi.step()

            opt_v.zero_grad()
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(vnet.parameters(), 1.0)
            opt_v.step()

            pi_loss_sum += pi_loss.item()
            v_loss_sum += v_loss.item()
            ent_sum += dist.entropy().mean().item()
            updates += 1

            if kl_approx > target_kl:
                return pi_loss_sum / updates, v_loss_sum / updates, ent_sum / updates

    return (
        pi_loss_sum / max(updates, 1),
        v_loss_sum / max(updates, 1),
        ent_sum / max(updates, 1),
    )


def build_epoch_batch(
    obs_data, act_data, cost_data, logp_b_data, vnet, gamma, gae_lambda, cost_scale
):
    """Compute GAE once per epoch, then flatten all offline transitions."""
    obs_batches, act_batches, old_logp_batches = [], [], []
    adv_batches, ret_batches, old_val_batches = [], [], []

    for obs_np, act_np, cost_np, logp_np in zip(
        obs_data, act_data, cost_data, logp_b_data
    ):
        obs_seq = torch.tensor(obs_np, dtype=torch.float32)
        act_seq = torch.tensor(act_np, dtype=torch.long)
        cost_seq = torch.tensor(cost_np, dtype=torch.float32)
        logp_b = torch.tensor(logp_np, dtype=torch.float32)
        c_scaled = cost_seq / max(cost_scale, 1e-8)

        with torch.no_grad():
            vals = vnet(obs_seq).squeeze(-1)
            adv, returns = compute_gae(c_scaled, vals, 0.0, gamma, gae_lambda)

        obs_batches.append(obs_seq)
        act_batches.append(act_seq)
        old_logp_batches.append(logp_b)
        adv_batches.append(adv)
        ret_batches.append(returns)
        old_val_batches.append(vals)

    return {
        "obs": torch.cat(obs_batches, dim=0),
        "actions": torch.cat(act_batches, dim=0),
        "old_logp": torch.cat(old_logp_batches, dim=0),
        "old_vals": torch.cat(old_val_batches, dim=0),
        "adv": torch.cat(adv_batches, dim=0),
        "returns": torch.cat(ret_batches, dim=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="path to dataset .npz from generate_dataset.py",
    )
    ap.add_argument(
        "--epochs", type=int, default=10, help="number of full passes over the dataset"
    )
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--clip_vf", type=float, default=0.2)
    ap.add_argument("--train_iters", type=int, default=4)
    ap.add_argument("--mb_size", type=int, default=1024)
    ap.add_argument("--lr_pi", type=float, default=3e-4)
    ap.add_argument("--lr_v", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--entropy_coef", type=float, default=0.05)
    ap.add_argument("--target_kl", type=float, default=0.5)
    ap.add_argument("--cost_scale", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="outputs/ppo_lang")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- load dataset -------------------------------------------------------
    data = np.load(args.dataset)
    obs_data = data["obs"]  # (N, H, obs_dim)
    act_data = data["actions"]  # (N, H)
    cost_data = data["costs"]  # (N, H)
    logp_b_data = data["logp_b"]  # (N, H)  behavior log-probs
    N, H, obs_dim = obs_data.shape
    print(f"Loaded dataset: {N} episodes × {H} steps, obs_dim={obs_dim}")

    pnet = PolicyNet(obs_dim, 2, hidden=args.hidden)
    vnet = ValueNet(obs_dim, hidden=args.hidden)
    opt_pi = optim.Adam(pnet.parameters(), lr=args.lr_pi)
    opt_v = optim.Adam(vnet.parameters(), lr=args.lr_v)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "train_log.csv"

    update_global = 0
    with log_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["update", "mean_step_cost", "pi_loss", "v_loss", "entropy"])

        for epoch in range(args.epochs):
            batch = build_epoch_batch(
                obs_data,
                act_data,
                cost_data,
                logp_b_data,
                vnet,
                args.gamma,
                args.gae_lambda,
                args.cost_scale,
            )
            pi_l, v_l, ent = ppo_update(
                pnet,
                vnet,
                opt_pi,
                opt_v,
                batch,
                args.clip_eps,
                args.clip_vf,
                args.entropy_coef,
                args.train_iters,
                args.mb_size,
                args.target_kl,
            )
            update_global += 1
            mc = float(cost_data.mean())
            w.writerow(
                [
                    update_global,
                    round(mc, 4),
                    round(pi_l, 6),
                    round(v_l, 6),
                    round(ent, 4),
                ]
            )

            print(
                f"[PPO offline] epoch={epoch + 1}/{args.epochs}  "
                f"pi={pi_l:.4f}  v={v_l:.4f}  ent={ent:.3f}"
            )

    torch.save(pnet.state_dict(), outdir / "policy_net.pt")
    print(f"saved {outdir}/policy_net.pt")


if __name__ == "__main__":
    main()
