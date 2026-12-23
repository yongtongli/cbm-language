# cbm-language-pomdp

Code for the synthetic steam-generator (SG) benchmark in *Condition-Based Maintenance with Language Models*: a POMDP with Bayesian belief filtering over natural-language observations, and offline RL (Actor-Critic, PPO, discrete SAC) trained on the belief state. Reports are embedded with Voyage-3 and reduced to 64 principal components. The observation model is a tied multivariate Student-t density p(z | s) with a per-state scale, fitted by EM. The transition matrix of the belief filter is estimated by Baum-Welch from the report trajectories without their state labels.

## Data (`data/`)

All reports are synthetic. No industrial data are included.

| File | Reports | Use |
|---|---|---|
| `sg_trajectories.csv` | 6,890 (states 1-4: 3,341 / 1,885 / 1,281 / 383), 500 trajectories | fits the observation model (with labels) and `T_bel` by Baum-Welch (without labels). The simulator's transition matrix is the label-based transition frequency of the same trajectories |
| `sg_informative.csv` | 328 (83 / 78 / 85 / 82) | report pool of the informative-language condition |
| `sg_vague.csv` | 400 (100 per state) | report pool of the vague-language condition |

No report in the two pools appears in `sg_trajectories.csv`. The informative reports are generated from the same templates as the trajectories with different units, contexts, and measurement values. The vague reports use separate templates.

Offline training data, validation episodes, and test episodes are simulated from the pools with disjoint environment seeds. For training seed s:

| | Informative | No language | Vague |
|---|---|---|---|
| Offline data | s | s | s |
| Validation | 10042+s | 10043+s | 10044+s |
| Test | 20000+s | s+1 | s+2 |

## Layout

- `src/env.py` — POMDP simulator + Bayesian belief filter
- `src/models.py` — PolicyNet / QNet / ValueNet
- `src/text_emission.py` — Voyage-3 embedding + generative observation model (Student-t, with Gaussian and GMM baselines)
- `src/train/` — `train_text_emission.py`, `estimate_t_bel.py`, `generate_dataset.py`, `train_ac.py`, `train_ppo.py`, `train_sac.py`
- `src/eval/` — `eval.py`, `eval_noise_sweep.py`, `pomdp_vi.py` (grid value iteration and belief-threshold benchmarks), `vi_bound_curve.py` (optimal-policy curve of the value-gap figure), `compute_optimal.py`, `validate_bound.py`
- `src/plots/` — `plot_belief_heatmap.py`, `plot_belief_accuracy.py`, `plot_sg_noise_sweep.py`, `plot_bound_validation.py`, `plot_train_curves.py`, `plot_sg_cost.py`
- `checkpoints/` — trained `policy_net.pt` for AC/PPO/SAC under informative/vague/no-language (seed 42), and `sg_model/` with the fitted observation model (including the cached Voyage-3 embeddings of every report in `data/`) and `T_bel`
- `run_sg.sh` — end-to-end pipeline, including the report-noise sweep (`NOISE_SWEEP=0` skips it). Run it from the repo root. The scripts in `src/eval/` and `src/plots/` also assume the repo root as the working directory.

## Usage

```bash
pip install -r requirements.txt
bash run_sg.sh                 # SEED=1 bash run_sg.sh, ... for the other training seeds
```

The paper reports means over training seeds 42, 1, 2, 3, 4 (report-noise sweep: 42, 1, 2). By default `run_sg.sh` uses the fitted observation model and `T_bel` in `checkpoints/sg_model/`, so no API key is needed. `FIT_MODEL=1 bash run_sg.sh` refits both from `data/`. This calls the Voyage API (`export VOYAGE_API_KEY=...`). Since Voyage embeddings are not bit-reproducible, the refitted model and the downstream results differ slightly from the paper.

To re-evaluate the seed-42 policies without retraining, copy `checkpoints/sg_model/*` to `outputs/sg_model/` and pass the files under `checkpoints/sg/` to `src/eval/eval.py`.

Case Study II (semiconductor handler) is based on operational alarm records and is not included.

## License

MIT.
