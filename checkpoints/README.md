# Trained checkpoints

Voyage-3-based `PolicyNet` checkpoints (2-layer MLP, 128 hidden units,
obs_dim=5, action_dim=2) for Case Study I (synthetic steam-generator
benchmark), AC/PPO/SAC x informative/vague/no-language. Trained with seed 42;
the paper reports the mean over three seeds, so re-evaluating these exact
checkpoints will be close to but not identical to the published numbers.

Case Study II (semiconductor handler) checkpoints are not included here
because they are trained on proprietary operational data.

Load with:

```python
import torch
from models import PolicyNet
m = PolicyNet(5, 2, hidden=128)
m.load_state_dict(torch.load("checkpoints/sg/ac_informative/policy_net.pt", map_location="cpu"))
```

Or evaluate directly with `src/eval/eval.py --with_ckpt checkpoints/... --without_ckpt checkpoints/...`.
