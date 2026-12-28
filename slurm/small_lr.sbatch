#!/bin/bash
#SBATCH --job-name=small_lr
#SBATCH --array=0-2
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=results/small_logs/lr_%a.log

# Learning rate for the small first network, water only (0 new kinds, seed 0).
# Rule in DECISIONS.md. results/small_logs/ must exist before submitting.
cd ~/threebody
source .venv/bin/activate
RATES=(0.0003 0.001 0.003)
python -u -m src.learning_curve 0 0 --hidden 22 --lr ${RATES[$SLURM_ARRAY_TASK_ID]}
