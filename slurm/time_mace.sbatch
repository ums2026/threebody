#!/bin/bash
# Time 100 training trimers, or run the two checks on them, for one model.
# Submit from the project folder:  sbatch slurm/time_mace.sbatch time small
#                                  sbatch slurm/time_mace.sbatch check small
# Pinned to one CPU type without GPUs so the timings can be compared.
#SBATCH --job-name=time-mace
#SBATCH --partition=normal
#SBATCH --constraint=CPU_SKU:6148
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=slurm/logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
lscpu | grep "Model name"
model=$2
case $1 in
    time) python -m src.run_qaqua_mace --model "$model" --sample 100 --out results/timing_6148 ;;
    check) python -m analysis.check_qaqua_mace "$model" ;;
    *) echo "first argument must be time or check"; exit 1 ;;
esac
