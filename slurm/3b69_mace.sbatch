#!/bin/bash
# Medium MACE-OFF23 on all 69 trimers of 3B-69, then the checks.
# Submit from the project folder:  sbatch slurm/3b69_mace.sbatch
# If the output file already exists, the run stops before changing anything.
#SBATCH --job-name=3b69-mace
#SBATCH --partition=normal
#SBATCH --constraint=NO_GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=slurm/logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
# One thread per process: the 8 cores are used by 8 processes.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -W ignore -m src.run_3b69_mace --workers "$SLURM_CPUS_PER_TASK"

# The checks do not depend on each other, so they run at the same time.
logs=$(mktemp -d)
trap 'rm -r "$logs"' EXIT
pids=()
for what in file 03b 23a; do
    python -W ignore -m analysis.check_3b69_mace "$what" > "$logs/$what" 2>&1 &
    pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
cat "$logs/file" "$logs/03b" "$logs/23a"
exit $failed
