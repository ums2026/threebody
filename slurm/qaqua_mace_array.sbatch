#!/bin/bash
# MACE energies and descriptors for the train and validation q-AQUA trimers.
# 34,845 trimers in 70 chunks of 500, one chunk per array task, one core each.
#
# Submit from the project folder:  sbatch slurm/qaqua_mace_array.sbatch small
# To resume, submit the same line again: finished chunks exit at once, and a
# chunk that was interrupted starts over (its half-done work is not saved).
# Do not edit src/ while it runs: each task reads the code when it starts. Each
# output file records the git commit it was made with.
# If SETS or CHUNK_SIZE changes, get the new --array range from
#   python -m src.run_qaqua_mace --count-chunks --sets ... --chunk-size ...
#SBATCH --job-name=qaqua-mace
#SBATCH --partition=normal
#SBATCH --constraint=NO_GPU
#SBATCH --array=0-69%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/%x_%A_%a.out
set -euo pipefail
MODEL=${1:?give a model: small or medium}
SETS="train validation"
CHUNK_SIZE=500

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -m src.run_qaqua_mace --model "$MODEL" --sets $SETS \
    --chunk-size "$CHUNK_SIZE" --chunk "$SLURM_ARRAY_TASK_ID" --out results/qaqua_mace
