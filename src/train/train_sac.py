"""Offline discrete SAC for cost minimization.

The twin critics estimate cumulative cost, so the pessimistic aggregation is
their maximum. The policy loss also includes behavior-cloning regularization.
Use ``--double_q min`` to reproduce the earlier optimistic aggregation.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import csv
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

from models import PolicyNet, QNet


def soft_update(target, source, tau):
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1 - tau).add_(tau * sp.data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="path to dataset .npz from generate_dataset.py",
    )
    ap.add_argument(
        "--train_steps", type=int, default=200_000, help="number of gradient steps"
    )
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--soft_tau", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--alpha_lr", type=float, default=3e-4)
    ap.add_argument("--alpha_init", type=float, default=0.1)
    ap.add_argument("--alpha_min", type=float, default=1e-3)
    ap.add_argument("--target_entropy", type=float, default=0.5)
    ap.add_argument(
        "--bc_coef",
        type=float,
        default=1.0,
        help="behavior-cloning regularization strength for offline SAC",
    )
    ap.add_argument(
        "--double_q",
        choices=["max", "min"],
        default="max",
        help="twin-critic aggregation; max is pessimistic for costs",
    )
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--target_freq", type=int, default=500)
    ap.add_argument("--cost_scale", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="outputs/sac_lang")
    args = ap.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- load dataset → flat transition list --------------------------------
    data = np.load(args.dataset)
    obs = data["obs"]  # (N, H, obs_dim)
    actions = data["actions"]  # (N, H)
    costs = data["costs"]  # (N, H)
    next_obs = data["next_obs"]  # (N, H, obs_dim)
    N, H, obs_dim = obs.shape

    obs_flat = obs.reshape(-1, obs_dim).astype(np.float32)
    act_flat = actions.reshape(-1).astype(np.int64)
    cost_flat = (costs.reshape(-1) / max(args.cost_scale, 1e-8)).astype(np.float32)
    next_obs_flat = next_obs.reshape(-1, obs_dim).astype(np.float32)

    replay = list(zip(obs_flat, act_flat, cost_flat, next_obs_flat))
    print(f"Loaded {len(replay):,} transitions (obs_dim={obs_dim})")

    policy = PolicyNet(obs_dim, 2, hidden=args.hidden)
    q1 = QNet(obs_dim, 2, hidden=args.hidden)
    q2 = QNet(obs_dim, 2, hidden=args.hidden)
    q1_tgt = QNet(obs_dim, 2, hidden=args.hidden)
    q2_tgt = QNet(obs_dim, 2, hidden=args.hidden)
    q1_tgt.load_state_dict(q1.state_dict())
    q2_tgt.load_state_dict(q2.state_dict())

    opt_pi = optim.Adam(policy.parameters(), lr=args.lr)
    opt_q1 = optim.Adam(q1.parameters(), lr=args.lr)
    opt_q2 = optim.Adam(q2.parameters(), lr=args.lr)

    log_alpha = torch.tensor(
        np.log(args.alpha_init), dtype=torch.float32, requires_grad=True
    )
    opt_alpha = optim.Adam([log_alpha], lr=args.alpha_lr)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "train_log.csv"

    with log_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "q_loss", "pi_loss", "bc_loss", "entropy", "alpha"])

        agg = torch.max if args.double_q == "max" else torch.min
        for step in range(1, args.train_steps + 1):
            batch = random.sample(replay, args.batch_size)
            xb = torch.tensor(np.array([t[0] for t in batch]), dtype=torch.float32)
            ab = torch.tensor([t[1] for t in batch], dtype=torch.long)
            cb = torch.tensor([t[2] for t in batch], dtype=torch.float32)
            xb2 = torch.tensor(np.array([t[3] for t in batch]), dtype=torch.float32)
            alpha = log_alpha.exp().detach().clamp(min=args.alpha_min)

            # ---- Q update (cost minimization) --------------------------------
            with torch.no_grad():
                next_logits = policy(xb2)
                next_logp = F.log_softmax(next_logits, dim=1)
                next_prob = next_logp.exp()
                q_next = agg(q1_tgt(xb2), q2_tgt(xb2))
                v_next = (next_prob * (q_next + alpha * next_logp)).sum(1)
                target_q = cb + args.gamma * v_next

            q1_sa = q1(xb).gather(1, ab.unsqueeze(1)).squeeze(1)
            q2_sa = q2(xb).gather(1, ab.unsqueeze(1)).squeeze(1)
            q_loss = F.mse_loss(q1_sa, target_q) + F.mse_loss(q2_sa, target_q)
            opt_q1.zero_grad()
            opt_q2.zero_grad()
            q_loss.backward()
            torch.nn.utils.clip_grad_norm_(q1.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(q2.parameters(), 1.0)
            opt_q1.step()
            opt_q2.step()

            # ---- policy update ----------------------------------------------
            logits_cur = policy(xb)
            logp_cur = F.log_softmax(logits_cur, dim=1)
            prob_cur = logp_cur.exp()
            q_cur = agg(q1(xb), q2(xb)).detach()
            sac_pi_loss = (prob_cur * (q_cur + alpha * logp_cur)).sum(1).mean()
            bc_loss = F.cross_entropy(logits_cur, ab)
            pi_loss = sac_pi_loss + args.bc_coef * bc_loss
            opt_pi.zero_grad()
            pi_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt_pi.step()

            # ---- alpha update -----------------------------------------------
            entropy_batch = -(prob_cur.detach() * logp_cur.detach()).sum(1)
            alpha_loss = (log_alpha * (entropy_batch - args.target_entropy)).mean()
            opt_alpha.zero_grad()
            alpha_loss.backward()
            opt_alpha.step()
            with torch.no_grad():
                log_alpha.clamp_(min=np.log(args.alpha_min))

            if step % args.target_freq == 0:
                soft_update(q1_tgt, q1, args.soft_tau)
                soft_update(q2_tgt, q2, args.soft_tau)

            w.writerow(
                [
                    step,
                    round(q_loss.item(), 4),
                    round(pi_loss.item(), 6),
                    round(bc_loss.item(), 6),
                    round(entropy_batch.mean().item(), 4),
                    round(float(alpha), 4),
                ]
            )
            if step % 20_000 == 0:
                print(
                    f"[SAC offline] step={step:,}  q={q_loss.item():.4f}  "
                    f"pi={pi_loss.item():.4f}  bc={bc_loss.item():.4f}  "
                    f"ent={entropy_batch.mean().item():.3f}  "
                    f"alpha={float(alpha):.4f}"
                )

    torch.save(policy.state_dict(), outdir / "policy_net.pt")
    print(f"saved {outdir}/policy_net.pt")


if __name__ == "__main__":
    main()
