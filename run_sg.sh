#!/usr/bin/env bash
# SG (steam-generator) synthetic benchmark pipeline (Case Study I)
#   1. observation model and T_bel: by default the fitted Student-t model and the Baum-Welch
#      estimate used in the paper (checkpoints/sg_model/, which also caches the Voyage-3
#      embeddings of every report in data/). FIT_MODEL=1 refits both from data/. This needs
#      VOYAGE_API_KEY, and since Voyage embeddings are not bit-reproducible, results differ slightly.
#   2. 9 runs: 3 algos (AC / PPO / SAC) x 3 language conditions (informative / vague / none)
#   3. report-noise sweep for the policy-map and value-gap figures (AC, set NOISE_SWEEP=0 to skip)
#   4. value iteration and belief-threshold benchmarks, cost-ratio sensitivity, and the
#      optimal-policy curve of the value-gap figure (set MODEL_BENCH=0 to skip)
#
# Usage (from the repo root):
#   bash run_sg.sh
# The paper reports the mean over training seeds 42 1 2 3 4 (SEED=1 bash run_sg.sh, ...) and
# over seeds 42 1 2 for the noise sweep.
set -euo pipefail
cd "$(dirname "$0")"

SEED="${SEED:-42}"
NOISE_SWEEP="${NOISE_SWEEP:-1}"
MODEL_BENCH="${MODEL_BENCH:-1}"
FIT_MODEL="${FIT_MODEL:-0}"
NOISE_SEEDS="${NOISE_SEEDS:-42 1 2}"
EPS_LIST="0 0.1 0.2 0.25 0.3 0.4 0.5 0.6 0.7 0.75 0.8 0.9 1"

DATA_DIR="data"
SG_EXPERT="$DATA_DIR/sg_informative.csv"
SG_LABELED="$DATA_DIR/sg_trajectories.csv"
SG_VAGUE="$DATA_DIR/sg_vague.csv"
MODEL_OUT="outputs/sg_model"
EMISSION="$MODEL_OUT/student_em.joblib"
T_BEL="$MODEL_OUT/t_bel.csv"
DATA_OUT="outputs/sg_data"

mkdir -p "$MODEL_OUT" "$DATA_OUT"

if [[ "$FIT_MODEL" == 1 ]]
then
    if [[ -z "${VOYAGE_API_KEY:-}" ]]
    then
        echo "ERROR: FIT_MODEL=1 needs VOYAGE_API_KEY (export VOYAGE_API_KEY=...)."
        exit 1
    fi
    echo "Fitting the Student-t observation model..."
    python src/train/train_text_emission.py \
        --labeled "$SG_LABELED" \
        --output  "$EMISSION" \
        --emission tied_student --fit em --state_scale --nu 20 --pca_dim 64 --skip_diagnostics \
        --precache_csv "$SG_EXPERT" --precache_csv "$SG_VAGUE"

    echo "Estimating T_bel by Baum-Welch..."
    python src/train/estimate_t_bel.py --labeled "$SG_LABELED" --emission_model "$EMISSION" --out "$T_BEL"
else
    cp checkpoints/sg_model/student_em.joblib "$EMISSION"
    cp checkpoints/sg_model/t_bel.csv "$T_BEL"
fi

COMMON=(
    --labeled_csv "$SG_LABELED"
    --emission_model "$EMISSION"
    --t_bel "$T_BEL"
    --episodes 3000
    --horizon 200
    --seed "$SEED"
)

echo "Generating informative-language dataset..."
python src/train/generate_dataset.py --lang "${COMMON[@]}" --expert_csv "$SG_EXPERT" --outdir "$DATA_OUT/informative"

echo "Generating vague-language dataset..."
python src/train/generate_dataset.py --lang "${COMMON[@]}" --expert_csv "$SG_VAGUE" --outdir "$DATA_OUT/vague"

echo "Generating no-language dataset..."
python src/train/generate_dataset.py "${COMMON[@]}" --expert_csv "$SG_EXPERT" --outdir "$DATA_OUT/nolang"

LANG_DATA="$DATA_OUT/informative/dataset_lang.npz"
VAGUE_DATA="$DATA_OUT/vague/dataset_lang.npz"
NOLANG_DATA="$DATA_OUT/nolang/dataset_nolang.npz"

for algo in ac ppo sac
do
    extra=()
    if [[ "$algo" == sac ]]
    then
        extra=(--double_q max)
    fi
    echo "Training $algo (informative / vague / no language)..."
    python "src/train/train_$algo.py" ${extra[@]+"${extra[@]}"} --seed "$SEED" --dataset "$LANG_DATA" --outdir "outputs/sg_${algo}_lang"
    python "src/train/train_$algo.py" ${extra[@]+"${extra[@]}"} --seed "$SEED" --dataset "$VAGUE_DATA" --outdir "outputs/sg_${algo}_vague"
    python "src/train/train_$algo.py" ${extra[@]+"${extra[@]}"} --seed "$SEED" --dataset "$NOLANG_DATA" --outdir "outputs/sg_${algo}_nolang"
done

EVAL_COMMON=(
    --labeled_csv "$SG_LABELED"
    --expert_csv "$SG_EXPERT"
    --vague_csv "$SG_VAGUE"
    --emission_model "$EMISSION"
    --t_bel "$T_BEL"
    --seed "$SEED"
)
TUNE_COMMON=(
    --tune_thresholds
    --threshold_min 0.05
    --threshold_max 0.95
    --threshold_steps 181
    --val_episodes 100
)

for algo in ac ppo sac
do
    python src/eval/eval.py \
        --algo "$algo" \
        --with_ckpt "outputs/sg_${algo}_lang/policy_net.pt" \
        --vague_ckpt "outputs/sg_${algo}_vague/policy_net.pt" \
        --without_ckpt "outputs/sg_${algo}_nolang/policy_net.pt" \
        --outdir "outputs/sg_eval_$algo" \
        "${TUNE_COMMON[@]}" \
        "${EVAL_COMMON[@]}"
done

python src/plots/plot_train_curves.py \
    --dirs outputs/sg_ac_lang outputs/sg_ac_vague outputs/sg_ac_nolang \
           outputs/sg_ppo_lang outputs/sg_ppo_vague outputs/sg_ppo_nolang \
           outputs/sg_sac_lang outputs/sg_sac_vague outputs/sg_sac_nolang \
    --labels "AC-lang" "AC-vague" "AC-nolang" \
             "PPO-lang" "PPO-vague" "PPO-nolang" \
             "SAC-lang" "SAC-vague" "SAC-nolang" \
    --outdir outputs/sg_plots
python src/plots/plot_sg_cost.py
python src/plots/plot_belief_heatmap.py --outdir outputs/sg_plots
python src/plots/plot_belief_accuracy.py --outdir outputs/sg_plots

# Report-noise sweep: with probability eps a report is drawn from the pool of a uniformly chosen
# non-failure state. The belief filter uses the corresponding mixture likelihood.
if [[ "$NOISE_SWEEP" == 1 ]]
then
    R=outputs/sg_rnoise
    for s in $NOISE_SEEDS
    do
        for e in $EPS_LIST
        do
            echo "Noise sweep: eps=$e seed=$s"
            data_dir="$R/data_e${e}_s$s"
            run_dir="$R/ac_e${e}_s$s"
            python src/train/generate_dataset.py --lang --report_noise "$e" --expert_csv "$SG_EXPERT" \
                --labeled_csv "$SG_LABELED" --emission_model "$EMISSION" --t_bel "$T_BEL" \
                --episodes 3000 --horizon 200 --seed "$s" --outdir "$data_dir"
            python src/train/train_ac.py --seed "$s" --dataset "$data_dir/dataset_lang.npz" --outdir "$run_dir"
            python src/eval/eval_noise_sweep.py --noise report --eps "$e" --seed "$s" \
                --ckpt "$run_dir/policy_net.pt" --out_csv "$R/eval_e${e}_s$s.csv"
        done
    done
    python src/plots/plot_sg_noise_sweep.py --algo ac --outdir outputs/sg_plots
    python src/eval/validate_bound.py --outdir outputs/sg_plots
fi

# Model-based benchmarks: grid value iteration and the belief-threshold rule for the three
# language conditions at c_f = 500, both for c_f = 250, 1000, 2000 (cost-ratio sensitivity),
# and the optimal-POMDP curve of the value-gap figure (reports sampled from the fitted Student-t).
if [[ "$MODEL_BENCH" == 1 ]]
then
    B=outputs/sg_vi
    for cf in 500 250 1000 2000
    do
        for st in informative vague no_lang
        do
            for m in vi threshold
            do
                python src/eval/pomdp_vi.py --setting "$st" --method "$m" --seed "$SEED" --c_f "$cf" \
                    --emission_model "$EMISSION" --t_bel "$T_BEL" --out_csv "$B/${st}_${m}_cf${cf}_s$SEED.csv"
            done
        done
    done
    if [[ "$NOISE_SWEEP" == 1 ]]
    then
        for ss in 0 1
        do
            python src/eval/vi_bound_curve.py --sample_seed "$ss" --emission_model "$EMISSION" \
                --t_bel "$T_BEL" --out_csv "$B/bound_vi_s$ss.csv"
        done
        python src/plots/plot_bound_validation.py --outdir outputs/sg_plots
    fi
fi

echo "Done."
for f in outputs/sg_eval_*/compare.csv
do
    echo ""
    echo "--- $f ---"
    cat "$f"
done
