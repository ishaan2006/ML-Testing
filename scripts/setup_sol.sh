#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SCRATCH_DIR="/scratch/${USER}/ncc-ipni"

mkdir -p "${PROJECT_DIR}/configs/experiments"
mkdir -p "${SCRATCH_DIR}"/{artifacts/checkpoints,artifacts/metrics,logs,cache}

# Symlink heavy artifacts and SLURM logs to /scratch to protect $HOME quota
ln -sfn "${SCRATCH_DIR}/artifacts" "${PROJECT_DIR}/artifacts"
ln -sfn "${SCRATCH_DIR}/logs" "${PROJECT_DIR}/logs"

export PIP_CACHE_DIR="${SCRATCH_DIR}/cache/pip"
export CONDA_PKGS_DIRS="${SCRATCH_DIR}/cache/conda"

module purge
module load mamba/latest

if ! conda env list | grep -qE '^ncc\s'; then
    echo "Creating mamba environment 'ncc' (Tip: run inside 'interactive -p lightwork --mem=10G' if login node throttles)..."
    mamba create -y -n ncc python=3.11 pytorch pytorch-cuda=12.1 numpy pytest -c pytorch -c nvidia
else
    echo "Mamba environment 'ncc' already exists."
fi

echo "Setup complete."
echo "  Code directory    : ${PROJECT_DIR}"
echo "  Scratch storage   : ${SCRATCH_DIR}"
