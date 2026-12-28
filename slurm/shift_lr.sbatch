#!/bin/bash
#SBATCH --job-name=shift_lr
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=results/shift/%a.log

# Learning rate for SHIFT, water only (0 new kinds, seed 0). Rule in DECISIONS.md.
# Tasks 0-2 use extra, tasks 3-5 do not. results/shift/ must exist before submitting.
cd ~/threebody
source .venv/bin/activate
RATES=(0.0003 0.001 0.003)
EXTRA=()
if [ "$SLURM_ARRAY_TASK_ID" -ge 3 ]; then EXTRA=(--no-extra); fi
python -u -m src.shift_curve 0 0 ${RATES[$((SLURM_ARRAY_TASK_ID % 3))]} "${EXTRA[@]}"
