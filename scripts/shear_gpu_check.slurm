#!/bin/bash
# Does the cuQuantum GPU backend handle the shear frame (time-dependent collapse operators)?
#   sbatch --qos=debug --time=00:30:00 scripts/shear_gpu_check.slurm
#SBATCH --job-name=qfi-shear-gpu
#SBATCH --account=ligo-controls
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/shear-gpu-%j.out
set -uo pipefail
mkdir -p logs
cd "$HOME/backaction-support-modules"
module load cuda/12.9
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate backaction-support
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python -c "import qutip, cupy; print('qutip', qutip.__version__, 'cupy', cupy.__version__)"
python -u scripts/shear_gpu_check.py
