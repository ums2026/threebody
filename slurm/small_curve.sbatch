#!/bin/bash
#SBATCH --job-name=small_curve
#SBATCH --array=1-54%40
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=results/small_logs/curve_%a.log

# Small first network (hidden size 22) on repeats 0-10 with 0, 2, 4, 8 and 16 new kinds.
# Task 0 (repeat 0, 0 kinds) is left out: slurm/small_lr.sbatch ran it.
# At most 40 tasks (160 CPUs) run at once, to leave room for other users.
# To print a task's command without running it:
#   LIST=1 SLURM_ARRAY_TASK_ID=1 bash slurm/small_curve.sbatch
KINDS=(0 2 4 8 16)
SETTINGS=($((SLURM_ARRAY_TASK_ID / 5)) ${KINDS[$((SLURM_ARRAY_TASK_ID % 5))]} --hidden 22 --lr 0.001)
if [ -n "$LIST" ]; then echo "$SLURM_ARRAY_TASK_ID: ${SETTINGS[*]}"; exit; fi

cd ~/threebody
source .venv/bin/activate
python -u -m src.learning_curve "${SETTINGS[@]}"
