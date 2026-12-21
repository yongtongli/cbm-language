# cbm-language-pomdp

Code for the synthetic steam-generator (SG) benchmark in *Condition-Based
Maintenance with Language Models*: a POMDP with
Bayesian belief filtering over natural-language observations, and offline RL
(Actor-Critic, PPO, discrete SAC) trained on the belief state. Reports are
embedded with Voyage-3 and reduced to 64 principal components; the observation
model is a tied multivariate Student-t density p(z | s) with a per-state scale,
fitted by EM, and the transition matrix of the belief filter is estimated by
Baum-Welch from the report trajectories without their state labels.

Dataset: https://huggingface.co/datasets/lyt2026/cbm-language-dataset

## Layout

- `src/env.py` — POMDP simulator + Bayesian belief filter
- `src/models.py` — PolicyNet / QNet / ValueNet
- `src/text_emission.py` — Voyage-3 embedding + generative observation model (Student-t; Gaussian and GMM baselines)
- `src/train/` — `train_text_emission.py`, `estimate_t_bel.py`, `generate_dataset.py`, `train_ac.py`, `train_ppo.py`, `train_sac.py`
- `src/eval/` — `eval.py`, `eval_noise_sweep.py`, `compute_optimal.py`, `validate_bound.py`
- `src/plots/` — `plot_belief_heatmap.py`, `plot_belief_accuracy.py`, `plot_sg_noise_sweep.py`, `plot_train_curves.py`, `plot_sg_cost.py`
- `checkpoints/` — trained `policy_net.pt` for AC/PPO/SAC under informative/vague/no-language on the SG benchmark
- `run_sg.sh` — end-to-end pipeline, including the report-noise sweep (`NOISE_SWEEP=0` skips it) (run from the repo root; scripts in `src/eval/` and `src/plots/` also assume the repo root as the working directory)

## Usage

```bash
pip install -r requirements.txt
export VOYAGE_API_KEY="your_key_here"
```

Download the dataset CSVs from HF (link above) into `data/`, then:

```bash
bash run_sg.sh
```

To reproduce the seed-42 evaluation without retraining the policies, fit the
observation model and `T_bel` (the first two steps of `run_sg.sh`), then pass the
files under `checkpoints/` to `src/eval/eval.py`.

## License

MIT.
