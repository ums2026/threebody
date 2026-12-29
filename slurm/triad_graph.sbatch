#!/bin/bash
#SBATCH --job-name=triad_graph
#SBATCH --partition=normal
#SBATCH --constraint=NO_GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/%x_%j.out

# Tables and figure comparing TRIAD with physics alone, MACE and SHIFT.
set -euo pipefail
cd ~/threebody
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -m analysis.triad_graph > reports/triad_curve.md
