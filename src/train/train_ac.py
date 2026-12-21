"""Offline actor-critic training with advantage-weighted regression."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import csv

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

from models import PolicyNet, ValueNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--lr_pi", type=float, default=3e-4)
    ap.add_argument("--lr_v", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--entropy_coef", type=float, default=0.05)
    ap.add_argument(
        "--awr_beta",
        type=float,
        default=1.0,
        help="AWR temperature: lower = greedier, higher = closer to BC",
    )
    ap.add_argument("--cost_scale", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="outputs/ac_lang")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = np.load(args.dataset)
    obs_data = data["obs"]  # (N, H, obs_dim)
    act_data = data["actions"]  # (N, H)
    cost_data = data["costs"]  # (N, H)
    N, H, obs_dim = obs_data.shape
    print(f"Loaded dataset: {N} episodes × {H} steps, obs_dim={obs_dim}")

    pnet = PolicyNet(obs_dim, 2, hidden=args.hidden)
    vnet = ValueNet(obs_dim, hidden=args.hidden)
    opt_pi = optim.Adam(pnet.parameters(), lr=args.lr_pi)
    opt_v = optim.Adam(vnet.parameters(), lr=args.lr_v)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "train_log.csv"

    ep_global = 0
    with log_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "mean_step_cost", "pi_loss", "v_loss", "entropy"])

        for epoch in range(args.epochs):
            perm = np.random.permutation(N)
            for idx in perm:
                obs_seq = torch.tensor(obs_data[idx], dtype=torch.float32)
                act_seq = torch.tensor(act_data[idx], dtype=torch.long)
                cost_seq = torch.tensor(cost_data[idx], dtype=torch.float32)
                c_scaled = cost_seq / max(args.cost_scale, 1e-8)

                # ---- value network: compute returns & train ------------------
                with torch.no_grad():
                    vals = vnet(obs_seq).squeeze(-1)

                returns = []
                g = torch.tensor(0.0)
                for c in reversed(c_scaled):
                    g = c + args.gamma * g
                    returns.append(g)
                returns.reverse()
                returns_t = torch.stack(returns)

                v_pred = vnet(obs_seq).squeeze(-1)
                v_loss = F.mse_loss(v_pred, returns_t.detach())
                opt_v.zero_grad()
                v_loss.backward()
                torch.nn.utils.clip_grad_norm_(vnet.parameters(), 1.0)
                opt_v.step()

                # ---- AWR policy update ---------------------------------------
                adv = (returns_t - vals).detach()
                # For cost min: negative advantage = good action → high weight
                # Clamp raw adv to prevent extreme weights
                adv_clamp = adv.clamp(-5.0, 5.0)
                awr_w = torch.exp(-adv_clamp / args.awr_beta)
                awr_w = (awr_w / awr_w.mean()).detach()  # normalize by mean

                logits_all = pnet(obs_seq)
                dist_all = torch.distributions.Categorical(logits=logits_all)
                logps_t = dist_all.log_prob(act_seq)
                ents_t = dist_all.entropy()

                # Minimize weighted negative log-prob (maximize weighted likelihood)
                pi_loss = -(awr_w * logps_t).mean() - args.entropy_coef * ents_t.mean()
                opt_pi.zero_grad()
                pi_loss.backward()
                torch.nn.utils.clip_grad_norm_(pnet.parameters(), 1.0)
                opt_pi.step()

                ep_global += 1
                mc = cost_seq.mean().item()
                w.writerow(
                    [
                        ep_global,
                        round(mc, 4),
                        round(pi_loss.item(), 6),
                        round(v_loss.item(), 4),
                        round(ents_t.mean().item(), 4),
                    ]
                )

            print(
                f"[AC-AWR offline] epoch={epoch + 1}/{args.epochs}  "
                f"pi={pi_loss.item():.4f}  v={v_loss.item():.4f}  "
                f"ent={ents_t.mean().item():.3f}"
            )

    torch.save(pnet.state_dict(), outdir / "policy_net.pt")
    print(f"saved {outdir}/policy_net.pt")


if __name__ == "__main__":
    main()
