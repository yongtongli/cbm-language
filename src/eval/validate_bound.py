"""Empirically validate the POMDP-to-MDP value bound: fix b = e_i, vary classifier error eps.

LHS = |V^pi(eps) - V^pi(0)| (Monte Carlo estimate)
RHS = gamma * sp(V*_MDP) / (1-gamma) * eps (theoretical bound)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env import (
    load_env_and_model,
    BeliefEnv,
    normalize_prob,
    DEFAULT_LABELED,
    DEFAULT_EXPERT,
    DEFAULT_SVM_MODEL,
    DEFAULT_T_BEL,
)
from models import PolicyNet


def mdp_value_iteration(t_run, c_maintenance, c_failure, gamma, tol=1e-9):
    C = np.zeros((4, 2), dtype=np.float64)
    C[:, 1] = c_maintenance
    C[3, 0] = c_failure

    T = np.zeros((2, 4, 4), dtype=np.float64)
    T[0] = t_run.astype(np.float64)
    T[1] = np.zeros((4, 4))
    T[1][:, 0] = 1.0

    V = np.zeros(4, dtype=np.float64)
    for _ in range(100_000):
        Q = C + gamma * np.einsum("aij,j->ia", T, V)
        V_new = Q.min(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new

    pi = Q.argmin(axis=1)
    return V, pi, Q


class NoisyBeliefEnv:
    """Wraps BeliefEnv and injects eps-noise into the classifier."""

    def __init__(self, belief_env: BeliefEnv, eps: float, rng: np.random.Generator):
        self._benv = belief_env
        self.eps = float(eps)
        self._rng = rng

    def _noisy_predict_proba(self, text: str) -> np.ndarray:
        if self._rng.random() < self.eps:
            return np.ones(4, dtype=np.float32) / 4.0
        p = self._benv.text_model.predict_proba(text)
        lik = np.array([p["type1"], p["type2"], p["type3"], p["type4"]], dtype=np.float32)
        prior = self._benv._class_prior
        lik_corrected = lik / np.clip(prior, 1e-6, None)
        lik_corrected = np.clip(lik_corrected, 1e-6, None)
        return lik_corrected / lik_corrected.sum()

    def _belief_step_noisy(self, b, action, next_text):
        t_bel = self._benv._t_bel_episode
        if action == 0:
            b_pred = t_bel.T @ b
            if self._benv.use_language:
                lik = self._noisy_predict_proba(next_text)
                b_next = normalize_prob(b_pred * lik)
            else:
                b_next = b_pred
        else:
            b_next = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return b_next

    def reset_with_belief(self, init_state: int, init_belief: np.ndarray):
        self._benv.env.state = int(init_state)
        _, obs_text = self._benv.env.reset(init_state=init_state)
        self._benv.b = init_belief.copy().astype(np.float32)
        self._benv.tau = 0
        return self._make_obs()

    def step(self, action: int):
        next_state, next_text, cost, _ = self._benv.env.step(action)
        b_new = self._belief_step_noisy(self._benv.b, action, next_text)
        self._benv.b = b_new
        self._benv.tau = self._benv._tau_step(self._benv.tau, action, next_state, cost)
        return self._make_obs(), float(cost), next_state

    def _make_obs(self):
        obs = self._benv.b.copy()
        if self._benv.use_tau:
            tau_norm = min(self._benv.tau, self._benv.tau_max) / self._benv.tau_max
            return np.append(obs, tau_norm).astype(np.float32)
        return obs.astype(np.float32)


@torch.no_grad()
def estimate_value(
    noisy_env: NoisyBeliefEnv,
    model,
    init_state: int,
    init_belief: np.ndarray,
    gamma: float,
    horizon: int = 500,
    n_episodes: int = 200,
) -> float:
    returns = []
    for _ in range(n_episodes):
        obs = noisy_env.reset_with_belief(init_state, init_belief)
        ep_return = 0.0
        discount = 1.0
        for _ in range(horizon):
            x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            out = model(x)
            action = int(out.argmax(1).item())
            obs, cost, _ = noisy_env.step(action)
            ep_return += discount * cost
            discount *= gamma
        returns.append(ep_return)
    return float(np.mean(returns))


def theoretical_bound_A(eps, gamma, sp_V):
    return gamma * sp_V / (1 - gamma) * eps


def run_experiment_A(args):
    print("Loading environment and model …")
    env, tmodel, t_bel, class_prior = load_env_and_model(
        labeled_csv=args.labeled_csv,
        expert_csv=args.expert_csv,
        svm_model=args.svm_model,
        t_bel_csv=args.t_bel_csv,
        seed=0,
        c_maintenance=args.c_maintenance,
        c_failure=args.c_failure,
    )

    belief_env = BeliefEnv(
        env=env,
        text_model=tmodel,
        use_language=True,
        t_bel_run=t_bel,
        class_prior=class_prior,
        eval_mode=True,
        use_tau=True,
        tau_max=80,
    )

    obs_dim = belief_env.obs_dim
    model = PolicyNet(obs_dim, 2)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    V_mdp, pi_mdp, Q_mdp = mdp_value_iteration(
        env.t_run, args.c_maintenance, args.c_failure, args.gamma
    )
    print(f"V*_MDP = {np.round(V_mdp, 2)},  optimal actions = {pi_mdp}")

    sp_V = float(V_mdp.max() - V_mdp.min())
    K_b = float(
        np.max([(Q_mdp[:, a].max() - Q_mdp[:, a].min()) / 2 for a in range(Q_mdp.shape[1])])
    )
    print(f"sp(V*_MDP) = {sp_V:.4f},  K_b = {K_b:.4f}")

    gamma = args.gamma
    state_i = args.state_i
    e_i = np.zeros(4, dtype=np.float32)
    e_i[state_i] = 1.0
    eps_grid = np.linspace(0.0, 0.5, args.n_eps)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("\n=== Experiment A: vary eps, b = e_i ===")
    noisy0 = NoisyBeliefEnv(belief_env, 0.0, np.random.default_rng(args.seed))
    v_pi_0 = estimate_value(noisy0, model, state_i, e_i, gamma, args.horizon, args.n_episodes)
    print(f"  V^pi(eps=0) = {v_pi_0:.4f}")

    lhs_A, rhs_A = [], []
    for eps in eps_grid:
        noisy = NoisyBeliefEnv(belief_env, eps, np.random.default_rng(args.seed))
        v_pi = estimate_value(noisy, model, state_i, e_i, gamma, args.horizon, args.n_episodes)
        lhs = abs(v_pi - v_pi_0)
        rhs = theoretical_bound_A(eps, gamma, sp_V)
        lhs_A.append(lhs)
        rhs_A.append(rhs)
        status = "OK" if lhs <= rhs else "VIOLATED"
        print(f"  eps={eps:.2f}  V^pi={v_pi:.4f}  LHS={lhs:.4f}  RHS={rhs:.4f}  {status}")

    lhs_A = np.array(lhs_A)
    rhs_A = np.array(rhs_A)

    npz_path = outdir / "bound_validation.npz"
    np.savez(npz_path, eps_grid=eps_grid, lhs_A=lhs_A, rhs_A=rhs_A, V_mdp=V_mdp, sp_V=sp_V, K_b=K_b)
    print(f"\nData saved to {npz_path}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_title(
        f"Theorem validation — Exp A  "
        f"(state $s_{{{state_i+1}}}$, $\\gamma={gamma}$, {args.algo.upper()})",
        fontsize=11,
    )
    ax.plot(
        eps_grid,
        lhs_A,
        "o-",
        color="tab:blue",
        linewidth=1.8,
        label=r"Empirical $|V^\pi(\varepsilon) - V^\pi(0)|$",
    )
    ax.set_xlabel(r"Classifier error rate $\varepsilon$", fontsize=12)
    ax.set_ylabel(r"$|V^\pi(\varepsilon) - V^\pi(0)|$", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    fig_path = outdir / "bound_validation.png"
    plt.savefig(fig_path, dpi=150)
    print(f"Figure saved to {fig_path}")
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--algo", default="ac", choices=["ac", "ppo", "sac"])
    p.add_argument(
        "--state_i", type=int, default=1, help="Which simplex vertex e_i to use (0-indexed)"
    )
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--c_maintenance", type=float, default=100.0)
    p.add_argument("--c_failure", type=float, default=500.0)
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--n_episodes", type=int, default=200)
    p.add_argument("--n_eps", type=int, default=11, help="Number of eps grid points in [0, 0.5]")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", default="outputs/bound_validation")
    p.add_argument("--labeled_csv", default=DEFAULT_LABELED)
    p.add_argument("--expert_csv", default=DEFAULT_EXPERT)
    p.add_argument("--svm_model", default=DEFAULT_SVM_MODEL)
    p.add_argument("--t_bel_csv", default=DEFAULT_T_BEL)
    args = p.parse_args()
    run_experiment_A(args)
