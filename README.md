# cbm-language-pomdp

Code for the synthetic steam-generator (SG) benchmark in "*Condition-Based
Maintenance with Language Models*" (manuscript under review): a POMDP with
Bayesian belief filtering over natural-language observations, and offline RL
(Actor-Critic, PPO, discrete SAC) trained on the belief state. The text
classifier uses Voyage-3 embeddings, matching the paper's method section.

Dataset: https://huggingface.co/datasets/<hf-username>/<dataset-name>

## Layout

- `src/env.py` — POMDP simulator + Bayesian belief filter
- `src/models.py` — PolicyNet / QNet / ValueNet
- `src/text_voyage.py` — Voyage-3 embedding + classifier
- `src/train/` — `train_text_classifier.py`, `generate_dataset.py`, `train_ac.py`, `train_ppo.py`, `train_sac.py`
- `src/eval/` — `eval.py`, `compute_optimal.py`, `validate_bound.py`
- `src/plots/` — `plot_belief_heatmap.py`, `plot_sg_alpha_sweep.py`, `plot_train_curves.py`, `plot_sg_cost.py`
- `checkpoints/` — trained `policy_net.pt` for AC/PPO/SAC under informative/vague/no-language on the SG benchmark
- `run_sg.sh` — end-to-end pipeline (run from the repo root; scripts in `src/eval/` and `src/plots/` also assume the repo root as the working directory)

## Usage

```bash
pip install -r requirements.txt
export VOYAGE_API_KEY="your_key_here"
```

Download the dataset CSVs from HF (link above) into `data/`, then:

```bash
bash run_sg.sh
```

To reproduce the paper's figures/tables without retraining, use the checkpoints
in `checkpoints/` directly with `src/eval/eval.py`.

## Citation

Manuscript under review; citation will be updated on publication.

```bibtex
@unpublished{li2026cbm,
  title  = {Condition-Based Maintenance with Language Models},
  author = {Li, Yongtong},
  note   = {Manuscript under review},
  year   = {2026}
}
```

## License

MIT.
