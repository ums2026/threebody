#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --array=0-8
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=results/sweep/%a.log

cd ~/threebody
source .venv/bin/activate
SIZES=(64 128 256)
RATES=(0.0003 0.001 0.003)
SIZE=${SIZES[$((SLURM_ARRAY_TASK_ID / 3))]}
RATE=${RATES[$((SLURM_ARRAY_TASK_ID % 3))]}
python -u -m src.train $SIZE $RATE 0
