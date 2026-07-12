import torch
import torch.nn as nn


class _MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PolicyNet(_MLP):
    """Outputs action logits. Use argmax for greedy, Categorical for stochastic."""

    def init_run_bias(self, run_logit: float = 2.0):
        """Bias the output layer toward action 0 (run) so training doesn't collapse to always-maintain."""
        with torch.no_grad():
            last = self.net[-1]
            last.bias[0] += run_logit
            last.bias[1] -= run_logit


class QNet(_MLP):
    """Outputs Q(s, a) for all actions. Use argmin for cost-minimization greedy."""

    pass


class ValueNet(_MLP):
    """Outputs scalar V(s)."""

    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__(in_dim, 1, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x).squeeze(-1)
