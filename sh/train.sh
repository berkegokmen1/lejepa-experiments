#!/bin/bash
#SBATCH --job-name=lejepa_train
#SBATCH --partition=batch
#SBATCH --nodelist=sof1-h200-[0-7]
#SBATCH --gpus=h200:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --time=72:00:00
#SBATCH --output=/home/berke_gokmen/log/lejepa_train_%j.log
#SBATCH --error=/home/berke_gokmen/log/lejepa_train_%j.error
#SBATCH --mail-type=ALL

# =============================================================================
# LeJEPA Training Script (Auto-detects single/multi GPU)
# =============================================================================
#
# Usage:
#   Single GPU:  sbatch sh/train.sh
#   Multi-GPU:   sbatch --gpus=h200:4 --cpus-per-task=32 sh/train.sh
#   8 GPU:       sbatch --gpus=h200:8 --cpus-per-task=64 sh/train.sh
#
#   With custom config:
#     sbatch sh/train.sh imagenet_vit_s8
#
#   With extra args:
#     sbatch sh/train.sh default epochs=200 bs=128
#
# =============================================================================

set -e

PROJECT_DIR="/home/berke_gokmen/project/lejepa"
cd ${PROJECT_DIR}

# Parse arguments: first arg is config name, rest are overrides
CONFIG_NAME="${1:-default}"
shift 2>/dev/null || true
EXTRA_ARGS="$@"

# Environment setup
ensure_env() {
    if command -v micromamba >/dev/null 2>&1; then
        eval "$(micromamba shell hook -s bash)" || true
    fi

    if ! micromamba activate lejepa >/dev/null 2>&1; then
        echo "[setup] activation failed for 'lejepa'. Running env.sh then retrying ..."
        bash sh/env.sh || { echo "[setup] env.sh failed"; exit 1; }
        eval "$(micromamba shell hook -s bash)" || true
        micromamba activate lejepa || { echo "[setup] activation still failing"; exit 1; }
    fi
}

ensure_env

# Auto-detect number of GPUs
if [ -n "${CUDA_VISIBLE_DEVICES}" ]; then
    NUM_GPUS=$(echo ${CUDA_VISIBLE_DEVICES} | tr ',' '\n' | wc -l)
else
    NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)
fi

# Print environment info
echo "=============================================="
echo "LeJEPA Training"
echo "=============================================="
echo "Node: $(hostname)"
echo "Num GPUs: ${NUM_GPUS}"
echo "Config: ${CONFIG_NAME}"
echo "Extra args: ${EXTRA_ARGS}"
echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print(torch.version.cuda)')"
echo "=============================================="

# Run training (accelerate works for both single and multi-GPU)
accelerate launch \
    --num_processes=${NUM_GPUS} \
    --mixed_precision=bf16 \
    train.py \
    --config-path=configs \
    --config-name=${CONFIG_NAME} \
    output_dir=./outputs/${CONFIG_NAME}_${SLURM_JOB_ID:-local} \
    ${EXTRA_ARGS}
