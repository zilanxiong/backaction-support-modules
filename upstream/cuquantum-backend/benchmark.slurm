#!/bin/bash
# CPU-vs-GPU benchmark of the package's radiation-pressure QFI on one H200 node.
#   sbatch --qos=debug --time=00:30:00 upstream/cuquantum-backend/benchmark.slurm
# Assumes the patched quantum-sensing clone at ~/quantum-sensing (branch python-gpu-option).
#SBATCH --job-name=qfi-bench
#SBATCH --account=ligo-controls
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/bench-%j.out
set -uo pipefail
mkdir -p logs
module load cuda/12.9
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate backaction-support
cd "$HOME/quantum-sensing/python"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4
echo "=== CPU (4 threads) ==="; python -u examples/benchmark_gpu.py --device cpu --cutoffs 200 400 800 --kappas 0.95
echo "=== GPU ==="; python -u examples/benchmark_gpu.py --device gpu --cutoffs 200 400 800 1600 3200 --kappas 0.95
echo "=== GPU, kappa 9.53 ==="; python -u examples/benchmark_gpu.py --device gpu --cutoffs 500 1000 2000 --kappas 9.53
