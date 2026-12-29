#!/bin/bash
#SBATCH --job-name=field_score
#SBATCH --partition=normal
#SBATCH --constraint=NO_GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/%x_%j.out

# Physics energies of all 69 trimers, then their score against MACE.
set -euo pipefail
cd ~/threebody
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -m src.field_3b69 && python -m analysis.score_field > reports/field_score.md
