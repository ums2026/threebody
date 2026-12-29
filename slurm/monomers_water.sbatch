#!/bin/bash
#SBATCH --job-name=monomers_water
#SBATCH --partition=normal
#SBATCH --constraint=NO_GPU
#SBATCH --array=0-59%40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out

# Physics energy (field) of the water trimers TRIAD trains on, 100 per task.
# At most 40 tasks run at once, to leave room for other users.
# Submit from the project folder. A task whose output file exists changes nothing.
set -euo pipefail
cd ~/threebody
source .venv-qc/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYSCF_MAX_MEMORY=24000
python -u -m src.monomers_water $SLURM_ARRAY_TASK_ID
