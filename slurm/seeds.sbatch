#!/bin/bash
#SBATCH --job-name=seeds
#SBATCH --array=0-6
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=results/sweep/seeds_%a.log

cd ~/threebody
source .venv/bin/activate
RUNS=("64 0.0003 1" "64 0.0003 2" "128 0.0003 1" "128 0.0003 2" "256 0.0003 1" "256 0.0003 2" "128 0.0001 0")
python -u -m src.train ${RUNS[$SLURM_ARRAY_TASK_ID]}
