#!/bin/bash
# Run one optimisation on precomputed channels (one core is enough: evaluations are ~3 ms).
#   sbatch scripts/optimize_state.slurm --channels channels/stack/f0010.000.npz --family sqz_vac --nsup-max 3 --n-target 5 --out results/opt/stack_f10_sqz.json
#SBATCH --job-name=qfi-optimize
#SBATCH --account=ligo-controls
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/optimize-%j.out
set -euo pipefail
mkdir -p logs
cd "$HOME/backaction-support-modules"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate backaction-support
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u scripts/optimize_state.py "$@"
