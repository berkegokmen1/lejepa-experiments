#!/bin/bash
# Create micromamba environment for LeJEPA

set -e

ENV_NAME="lejepa"

# Check if environment already exists
if micromamba env list | grep -q "^${ENV_NAME} "; then
    echo "[env.sh] Environment '${ENV_NAME}' already exists. Skipping creation."
    echo "[env.sh] Activate with: micromamba activate ${ENV_NAME}"
    exit 0
fi

echo "[env.sh] Creating micromamba environment: ${ENV_NAME}"

# Create new environment with Python 3.10
micromamba create -n ${ENV_NAME} python=3.10 -c conda-forge -y

# Activate environment
eval "$(micromamba shell hook -s bash)"
micromamba activate ${ENV_NAME}

echo "[env.sh] Installing PyTorch with CUDA support..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

echo "[env.sh] Installing core dependencies..."
pip install -r requirements.txt

echo "[env.sh] Environment ${ENV_NAME} created successfully!"
echo "[env.sh] Activate with: micromamba activate ${ENV_NAME}"
