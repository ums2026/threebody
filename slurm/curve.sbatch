#!/bin/bash
#SBATCH --job-name=curve
#SBATCH --array=0-54
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=results/curve/%a.log

cd ~/threebody
source .venv/bin/activate
KINDS=(0 2 4 8 16)
python -u -m src.learning_curve $((SLURM_ARRAY_TASK_ID / 5)) ${KINDS[$((SLURM_ARRAY_TASK_ID % 5))]}
