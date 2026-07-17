#!/usr/bin/env bash
# SG (steam-generator) synthetic benchmark pipeline
# 9 runs: 3 algos (AC / PPO / SAC) x 3 language conditions (informative / vague / none),
# plus 3 additional AC runs at intermediate language-informativeness levels
# (alpha = 0.75 / 0.5 / 0.25) for the alpha-sweep policy-map figure.
#
# Requires VOYAGE_API_KEY (the text classifier uses Voyage-3 embeddings).
#
# Usage (from the repo root):
#   export VOYAGE_API_KEY="your_key_here"
#   bash run_sg.sh
set -e
cd "$(dirname "$0")"

if [[ -z "$VOYAGE_API_KEY" ]]; then
    echo "ERROR: VOYAGE_API_KEY is not set."
    echo "       Run: export VOYAGE_API_KEY=\"your_key_here\""
    exit 1
fi

DATA_DIR="data"
SG_EXPERT="$DATA_DIR/sg_informative.csv"
SG_LABELED="$DATA_DIR/sg_trajectories.csv"
SG_VAGUE="$DATA_DIR/sg_vague.csv"
SVM_OUT="outputs/sg_svm"
DATA_OUT="outputs/sg_data"

if [ ! -f "$SG_EXPERT" ] || [ ! -f "$SG_LABELED" ] || [ ! -f "$SG_VAGUE" ]; then
    echo "ERROR: SG dataset files not found under $DATA_DIR/."
    echo "       Download them from https://huggingface.co/datasets/lyt2026/cbm-language-dataset"
    exit 1
fi

python src/train/train_text_classifier.py \
    --labeled  "$SG_EXPERT" \
    --traj_csv "$SG_LABELED" \
    --outdir   "$SVM_OUT"

mkdir -p "$DATA_OUT"

COMMON="--labeled_csv $SG_LABELED --svm_model $SVM_OUT/text_voyage_model.joblib --t_bel $SVM_OUT/t_bel_run.csv --episodes 3000"

echo "Generating informative-language dataset..."
python src/train/generate_dataset.py --lang  $COMMON --expert_csv "$SG_EXPERT" --outdir "$DATA_OUT/informative"

echo "Generating vague-language dataset..."
python src/train/generate_dataset.py --vague $COMMON --vague_csv  "$SG_VAGUE"  --outdir "$DATA_OUT/vague"

echo "Generating no-language dataset..."
python src/train/generate_dataset.py         $COMMON                             --outdir "$DATA_OUT/nolang"

LANG_DATA="$DATA_OUT/informative/dataset_lang.npz"
VAGUE_DATA="$DATA_OUT/vague/dataset_lang.npz"
NOLANG_DATA="$DATA_OUT/nolang/dataset_nolang.npz"

echo "Training AC (informative language)..."
python src/train/train_ac.py  --dataset "$LANG_DATA"   --outdir outputs/sg_ac_lang

echo "Training AC (vague language)..."
python src/train/train_ac.py  --dataset "$VAGUE_DATA"  --outdir outputs/sg_ac_vague

echo "Training AC (no language)..."
python src/train/train_ac.py  --dataset "$NOLANG_DATA" --outdir outputs/sg_ac_nolang

echo "Training PPO (informative language)..."
python src/train/train_ppo.py --dataset "$LANG_DATA"   --outdir outputs/sg_ppo_lang

echo "Training PPO (vague language)..."
python src/train/train_ppo.py --dataset "$VAGUE_DATA"  --outdir outputs/sg_ppo_vague

echo "Training PPO (no language)..."
python src/train/train_ppo.py --dataset "$NOLANG_DATA" --outdir outputs/sg_ppo_nolang

echo "Training SAC (informative language)..."
python src/train/train_sac.py --dataset "$LANG_DATA"   --outdir outputs/sg_sac_lang

echo "Training SAC (vague language)..."
python src/train/train_sac.py --dataset "$VAGUE_DATA"  --outdir outputs/sg_sac_vague

echo "Training SAC (no language)..."
python src/train/train_sac.py --dataset "$NOLANG_DATA" --outdir outputs/sg_sac_nolang

for alpha in 0.75 0.5 0.25; do
    echo "Generating alpha=${alpha} dataset..."
    python src/train/generate_dataset.py --lang --lang_alpha "$alpha" $COMMON \
        --expert_csv "$SG_EXPERT" --outdir "$DATA_OUT/alpha${alpha}"

    echo "Training AC (alpha=${alpha})..."
    python src/train/train_ac.py \
        --dataset "$DATA_OUT/alpha${alpha}/dataset_lang.npz" \
        --outdir  "outputs/sg_ac_alpha${alpha}"
done

python src/plots/plot_sg_alpha_sweep.py --algo ac --outdir figures

EVAL_COMMON="--labeled_csv $SG_LABELED --expert_csv $SG_EXPERT --vague_csv $SG_VAGUE --svm_model $SVM_OUT/text_voyage_model.joblib --t_bel $SVM_OUT/t_bel_run.csv"
TUNE_COMMON="--tune_thresholds --threshold_min 0.05 --threshold_max 0.95 --threshold_steps 19 --val_episodes 100"

python src/eval/eval.py \
    --algo ac \
    --with_ckpt    outputs/sg_ac_lang/policy_net.pt \
    --vague_ckpt   outputs/sg_ac_vague/policy_net.pt \
    --without_ckpt outputs/sg_ac_nolang/policy_net.pt \
    --outdir       outputs/sg_eval_ac \
    $TUNE_COMMON \
    $EVAL_COMMON

python src/eval/eval.py \
    --algo ppo \
    --with_ckpt    outputs/sg_ppo_lang/policy_net.pt \
    --vague_ckpt   outputs/sg_ppo_vague/policy_net.pt \
    --without_ckpt outputs/sg_ppo_nolang/policy_net.pt \
    --outdir       outputs/sg_eval_ppo \
    $TUNE_COMMON \
    $EVAL_COMMON

python src/eval/eval.py \
    --algo sac \
    --with_ckpt    outputs/sg_sac_lang/policy_net.pt \
    --vague_ckpt   outputs/sg_sac_vague/policy_net.pt \
    --without_ckpt outputs/sg_sac_nolang/policy_net.pt \
    --outdir       outputs/sg_eval_sac \
    $TUNE_COMMON \
    $EVAL_COMMON

python src/plots/plot_train_curves.py \
    --dirs outputs/sg_ac_lang outputs/sg_ac_vague outputs/sg_ac_nolang \
           outputs/sg_ppo_lang outputs/sg_ppo_vague outputs/sg_ppo_nolang \
           outputs/sg_sac_lang outputs/sg_sac_vague outputs/sg_sac_nolang \
    --labels "AC-lang" "AC-vague" "AC-nolang" \
             "PPO-lang" "PPO-vague" "PPO-nolang" \
             "SAC-lang" "SAC-vague" "SAC-nolang" \
    --outdir outputs/sg_plots

echo "Done."
for f in outputs/sg_eval_*/compare.csv; do
    echo ""
    echo "--- $f ---"
    cat "$f"
done
