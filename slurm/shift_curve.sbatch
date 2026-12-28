#!/bin/bash
#SBATCH --job-name=shift_curve
#SBATCH --array=1-54,56-109%40
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=results/shift/curve_%a.log

# SHIFT on repeats 0-10 with 0, 2, 4, 8 and 16 new kinds.
# Tasks 0-54 use extra at learning rate 0.001, tasks 55-109 do not, at 0.0003.
# Tasks 0 and 55 (repeat 0, 0 kinds) are left out: slurm/shift_lr.sbatch ran them.
# At most 40 tasks (160 CPUs) run at once, to leave room for other users.
# To print a task's command without running it:
#   LIST=1 SLURM_ARRAY_TASK_ID=1 bash slurm/shift_curve.sbatch
KINDS=(0 2 4 8 16)
PLACE=$((SLURM_ARRAY_TASK_ID % 55))
SETTINGS=($((PLACE / 5)) ${KINDS[$((PLACE % 5))]})
if [ "$SLURM_ARRAY_TASK_ID" -lt 55 ]; then
    SETTINGS+=(0.001)
else
    SETTINGS+=(0.0003 --no-extra)
fi
if [ -n "$LIST" ]; then echo "$SLURM_ARRAY_TASK_ID: ${SETTINGS[*]}"; exit; fi

cd ~/threebody
source .venv/bin/activate
python -u -m src.shift_curve "${SETTINGS[@]}"
