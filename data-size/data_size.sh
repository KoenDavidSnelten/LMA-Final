#!/bin/bash
#SBATCH --job-name=data_size
#SBATCH --time=01:30:00
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=48G
#SBATCH --output=logs/output/%x_%A_%a.out
#SBATCH --error=logs/error/%x_%A_%a.err
#SBATCH --array=0-14

# Data-size experiment: one array task per (model size, training fraction)
# Fraction 0 means no training, only prompting (--zero_shot)
# Each training run scores dev/test after every epoch (files get an _e{epoch} suffix)
# Usage: sbatch data_size.sh

set -e

module purge
module load Python/3.10.4-GCCcore-11.3.0

export HF_HOME=/scratch/$USER/hf_cache

source $HOME/venvs/LMA/bin/activate

set -a
source ../.ENV
set +a

# Defaults
RESULTS_DIR="predictions"
DEV_FILE="../data/dev.csv"
TEST_FILE="../data/test.csv"
BATCH_SIZE=8
EPOCHS=3

# One model family (Llama), 3 sizes: 1B, 3B, 8B
# All three use the best setting of Llama-3.1-8B from the LoRA grid search
# (lr 1e-4, rank 16, 3 epochs: 85.4 dev F1), so only model and data size change
MODELS=(
    "meta-llama/Llama-3.2-1B-Instruct|1e-4|16"
    "meta-llama/Llama-3.2-3B-Instruct|1e-4|16"
    "meta-llama/Llama-3.1-8B-Instruct|1e-4|16"
)

# Training fractions; 0 is prompting only, 100 uses the full train.csv
FRACTIONS=(0 25 50 75 100)

# Build the grid, one "model|lr|rank|fraction" entry per run
CONFIGS=()
for model_config in "${MODELS[@]}"; do
    for fraction in "${FRACTIONS[@]}"; do
        CONFIGS+=("${model_config}|${fraction}")
    done
done

# Pick the configuration for this array task
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#CONFIGS[@]}" ]; then
    echo "Task $SLURM_ARRAY_TASK_ID out of range (grid has ${#CONFIGS[@]} configs)"
    exit 1
fi
IFS='|' read -r MODEL lr rank fraction <<< "${CONFIGS[$SLURM_ARRAY_TASK_ID]}"

ZERO_SHOT=""
if [ "$fraction" -eq 0 ]; then
    train_file="../data/train.csv"   # not used, the model is not trained
    ZERO_SHOT="--zero_shot"
elif [ "$fraction" -eq 100 ]; then
    train_file="../data/train.csv"
else
    train_file="../data/train_${fraction}/train.csv"
fi

output_dir="$RESULTS_DIR/${MODEL##*/}"
output_file="${output_dir}/train${fraction}.csv"
mkdir -p "$output_dir"

echo "=========================================="
echo "Task $SLURM_ARRAY_TASK_ID / $(( ${#CONFIGS[@]} - 1 ))"
echo "Model: $MODEL | Train: ${fraction}% | LR: $lr | Rank: $rank"
echo "=========================================="

python3 data_size.py $ZERO_SHOT \
    --model "$MODEL" \
    --train_file "$train_file" \
    --dev_file "$DEV_FILE" \
    --test "$TEST_FILE" \
    --output_file "$output_file" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --learning_rate "$lr" \
    --lora_rank "$rank"

deactivate

echo "Successfully completed: ${MODEL##*/} with ${fraction}% training data"
