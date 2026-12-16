#!/bin/bash
#SBATCH --job-name=ncc-sweep
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --export=NONE
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH -G 1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs artifacts/checkpoints artifacts/metrics

module load mamba/latest
source activate ncc
set -u

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

MANIFEST_PATH="${1:?Usage: sbatch slurm/sweep.sbatch <manifest.jsonl> <index_offset>}"
INDEX_OFFSET="${2:-0}"
ACTUAL_INDEX=$((SLURM_ARRAY_TASK_ID + INDEX_OFFSET))

echo "Node: $(hostname) | Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | Manifest idx: ${ACTUAL_INDEX}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

PYTHONPATH=src python -m ncc.train.run \
    --manifest "${MANIFEST_PATH}" \
    --run-index "${ACTUAL_INDEX}"
