#!/bin/bash
# Execute a notebook top to bottom on CPU cores (no GPU): for shear-frame sweeps, which need
# ~200 levels and run in minutes.
#   sbatch scripts/run_notebook_cpu.slurm OutputLossSweep.ipynb
#SBATCH --job-name=qfi-notebook-cpu
#SBATCH --account=ligo-controls
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/notebook-%j.out
set -euo pipefail
mkdir -p logs
cd "$HOME/backaction-support-modules"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate backaction-support
export OMP_NUM_THREADS=4
nb="${1:?usage: sbatch scripts/run_notebook_cpu.slurm path/to/notebook.ipynb}"
out="${nb%.ipynb}.executed.ipynb"
echo "executing $nb -> $out"
jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "$out")" \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
echo "done: $out"
