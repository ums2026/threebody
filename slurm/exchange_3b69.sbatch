#!/bin/bash
#SBATCH --job-name=exchange_3b69
#SBATCH --partition=normal
#SBATCH --constraint=NO_GPU
#SBATCH --array=0-68%30
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out

# Three-body exchange of each 3B-69 trimer, from frozen molecules.
# At most 30 tasks run at once, to leave room for other users.
# Submit from the project folder. A task whose output file exists changes nothing.
set -euo pipefail
cd ~/threebody
source .venv-qc/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYSCF_MAX_MEMORY=24000
python -u -m src.exchange_3b69 $SLURM_ARRAY_TASK_ID
