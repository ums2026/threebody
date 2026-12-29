#!/bin/bash
#SBATCH --job-name=triad_curve
#SBATCH --partition=normal
#SBATCH --constraint=NO_GPU
#SBATCH --array=0-54%40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out

# TRIAD on repeats 0-10 with 0, 2, 4, 8 and 16 new kinds. Tasks 0-10 are the 16-kind runs.
# At most 40 tasks (160 CPUs) run at once, to leave room for other users.
# To print a task's command without running it:
#   LIST=1 SLURM_ARRAY_TASK_ID=1 bash slurm/triad_curve.sbatch
KINDS=(16 8 4 2 0)
SETTINGS=($((SLURM_ARRAY_TASK_ID % 11)) ${KINDS[$((SLURM_ARRAY_TASK_ID / 11))]})
if [ -n "${LIST:-}" ]; then echo "$SLURM_ARRAY_TASK_ID: ${SETTINGS[*]}"; exit; fi

set -euo pipefail
cd ~/threebody
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u -m src.triad_curve "${SETTINGS[@]}"
