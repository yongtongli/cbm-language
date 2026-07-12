"""Optimal policy for the no-language condition, via exact backward induction.

Without text observations, belief evolves deterministically as
b_tau = T_run^tau @ [1,0,0,0], which reduces the POMDP to a 1-D finite-horizon
MDP on tau (steps since last maintenance).
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env import load_env_and_model, DEFAULT_EXPERT

TAU_MAX = 80
HORIZON = 200
C_MAINT = 100.0
C_FAIL = 500.0
N_SIM = 10_000  # episodes for simulation


def main():
    raw_env, _, _, _ = load_env_and_model(expert_csv=DEFAULT_EXPERT, seed=0)
    T_run = raw_env.t_run.astype(np.float64)

    b0 = np.array([1.0, 0.0, 0.0, 0.0])
    b_path = np.zeros((TAU_MAX + 1, 4))
    b_path[0] = b0
    for t in range(1, TAU_MAX + 1):
        b_path[t] = T_run.T @ b_path[t - 1]

    print("Belief path (b_tau[s4]) — probability of being in failure state:")
    for tau in [0, 5, 10, 20, 40, 60, 80]:
        print(
            f"  tau={tau:3d}:  b={b_path[min(tau,TAU_MAX)].round(3)}  "
            f"P(s4)={b_path[min(tau,TAU_MAX)][3]:.4f}"
        )

    # V[tau, t] = min expected cost from step t onward, given tau since last maintenance
    V = np.zeros((TAU_MAX + 2, HORIZON + 1))
    policy = np.zeros((TAU_MAX + 2, HORIZON), dtype=np.int8)  # 0=run, 1=maintain

    for t in range(HORIZON - 1, -1, -1):
        for tau in range(TAU_MAX + 1):
            b = b_path[tau]
            p_s4 = b[3]
            next_tau = min(tau + 1, TAU_MAX)

            v_run = p_s4 * (C_FAIL + V[0, t + 1]) + (1 - p_s4) * V[next_tau, t + 1]
            v_maint = C_MAINT + V[0, t + 1]

            if v_run <= v_maint:
                V[tau, t] = v_run
                policy[tau, t] = 0
            else:
                V[tau, t] = v_maint
                policy[tau, t] = 1

    opt_total = V[0, 0]
    opt_step = opt_total / HORIZON
    print(f"\nOptimal expected total cost (horizon={HORIZON}): {opt_total:.2f}")
    print(f"Optimal expected step cost:                      {opt_step:.4f}")

    thresholds = []
    for t in range(HORIZON):
        for tau in range(TAU_MAX + 1):
            if policy[tau, t] == 1:
                thresholds.append((t, tau))
                break
    tau_star = thresholds[0][1] if thresholds else TAU_MAX + 1
    print(f"Maintenance threshold τ* (step t=0):             τ = {tau_star}")

    rng = np.random.default_rng(42)
    total_costs = []
    n_maints = []

    for _ in range(N_SIM):
        tau = 0
        ep_cost = 0.0
        ep_maint = 0

        for t in range(HORIZON):
            act = int(policy[min(tau, TAU_MAX), t])

            if act == 1:
                ep_cost += C_MAINT
                ep_maint += 1
                tau = 0
            else:
                b = b_path[min(tau, TAU_MAX)]
                b = b / b.sum()
                state = int(rng.choice(4, p=b))
                if state == 3:
                    ep_cost += C_FAIL
                    tau = 0
                else:
                    tau = min(tau + 1, TAU_MAX)

        total_costs.append(ep_cost)
        n_maints.append(ep_maint)

    sim_total = np.mean(total_costs)
    sim_step = sim_total / HORIZON
    sim_maint_pct = np.mean(n_maints) / HORIZON * 100

    print(f"\nSimulated optimal policy ({N_SIM} episodes):")
    print(f"  Mean total cost:  {sim_total:.2f}  (±{np.std(total_costs):.2f})")
    print(f"  Mean step cost:   {sim_step:.4f}")
    print(f"  Maintain rate:    {sim_maint_pct:.1f}%")


if __name__ == "__main__":
    main()
