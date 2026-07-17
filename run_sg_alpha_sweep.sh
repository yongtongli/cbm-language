#!/usr/bin/env bash
# Intermediate-alpha checkpoints for the AC policy-map sweep (Figure "AC policy
# maps under a language-informativeness sweep"). alpha=1.0 and alpha=0.0 are
# already covered by run_sg.sh (outputs/sg_ac_lang and outputs/sg_ac_nolang);
# this script only trains the missing alpha=0.75/0.5/0.25 checkpoints and then
# calls src/plots/plot_sg_alpha_sweep.py.
#
# Requires VOYAGE_API_KEY and must be run after run_sg.sh (reuses its trained
# text classifier under outputs/sg_svm/).
#
# Usage (from the repo root):
#   export VOYAGE_API_KEY="your_key_here"
#   bash run_sg.sh
#   bash run_sg_alpha_sweep.sh
set -e
cd "$(dirname "$0")"

if [[ -z "$VOYAGE_API_KEY" ]]; then
    echo "ERROR: VOYAGE_API_KEY is not set."
    echo "       Run: export VOYAGE_API_KEY=\"your_key_here\""
    exit 1
fi

SVM_MODEL="outputs/sg_svm/text_voyage_model.joblib"
if [ ! -f "$SVM_MODEL" ]; then
    echo "ERROR: $SVM_MODEL not found. Run run_sg.sh first."
    exit 1
fi

DATA_DIR="data"
SG_EXPERT="$DATA_DIR/sg_informative.csv"
SG_LABELED="$DATA_DIR/sg_trajectories.csv"
T_BEL="outputs/sg_svm/t_bel_run.csv"
EPISODES=3000

for alpha in 0.75 0.5 0.25; do
    echo "Generating alpha=${alpha} dataset..."
    python src/train/generate_dataset.py \
        --lang \
        --lang_alpha "$alpha" \
        --labeled_csv "$SG_LABELED" \
        --expert_csv  "$SG_EXPERT" \
        --svm_model   "$SVM_MODEL" \
        --t_bel       "$T_BEL" \
        --episodes    "$EPISODES" \
        --outdir      "outputs/sg_data/alpha${alpha}"

    echo "Training AC (alpha=${alpha})..."
    python src/train/train_ac.py \
        --dataset "outputs/sg_data/alpha${alpha}/dataset_lang.npz" \
        --outdir  "outputs/sg_ac_alpha${alpha}"
done

python src/plots/plot_sg_alpha_sweep.py --algo ac --outdir figures

echo "Done."
