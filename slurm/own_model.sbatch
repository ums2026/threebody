#!/bin/bash
#SBATCH --job-name=own_model
#SBATCH --partition=normal
#SBATCH --array=0-4
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/own_model_%A_%a.out
ROUNDS=(3 3 3 2 1)
RATES=(0.001 0.002 0.0005 0.001 0.001)
i=$SLURM_ARRAY_TASK_ID
.venv/bin/python -u -m src.train_own_model --rounds ${ROUNDS[$i]} --lr ${RATES[$i]}
