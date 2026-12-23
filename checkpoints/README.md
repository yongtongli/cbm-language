# Trained checkpoints

`PolicyNet` checkpoints (2-layer MLP, 128 hidden units,
obs_dim=5, action_dim=2) for Case Study I (synthetic steam-generator
benchmark), AC/PPO/SAC x informative/vague/no-language, trained on beliefs from
the Student-t observation model in `sg_model/` with seed 42. Re-evaluating these files
with `sg_model/` reproduces the paper's seed-42 results. The aggregate results in the paper are
means over five training seeds and therefore differ from these individual runs.

Case Study II (semiconductor handler) checkpoints are not included here
because they are trained on proprietary operational data.

Load with:

```python
import sys
import torch

sys.path.insert(0, "src")
from models import PolicyNet

m = PolicyNet(5, 2, hidden=128)
m.load_state_dict(torch.load("checkpoints/sg/ac_informative/policy_net.pt", map_location="cpu"))
```

Or evaluate directly with `src/eval/eval.py --with_ckpt checkpoints/... --without_ckpt checkpoints/...`.
