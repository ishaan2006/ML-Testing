#!/bin/bash
#SBATCH --job-name=ncc-pilot
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --export=NONE
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH -G 1
#SBATCH --time=01:00:00
#SBATCH --array=0-29%8
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs artifacts/checkpoints artifacts/metrics

module load mamba/latest
source activate ncc

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

if [ ! -f "configs/experiments/pilot.jsonl" ]; then
    python scripts/generate_manifest.py --mode pilot --output configs/experiments/pilot.jsonl
fi

PYTHONPATH=src python -m ncc.train.run \
    --manifest configs/experiments/pilot.jsonl \
    --run-index "${SLURM_ARRAY_TASK_ID}"
