#!/bin/bash
# kappa_ba = 0 validation against the previous paper: precompute the channel-loss channel (2 min),
# then run the stored-state check and the optimiser for all families at pn 0 and 0.2.
#   CPU node:  sbatch scripts/validate_kappa0.slurm
#   GPU node:  sbatch --partition=gpu --gres=gpu:nvidia_h200:1 --export=ALL,DEVICE=cupy scripts/validate_kappa0.slurm
#SBATCH --job-name=validate-k0
#SBATCH --account=ligo-controls
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/validate-%j.out
set -euo pipefail
mkdir -p logs
cd "$HOME/backaction-support-modules"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate backaction-support
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[ "${DEVICE:-numpy}" = cupy ] && module load cuda/12.9
ch=channels/loss_ch_eta0p95/k0.npz
if [ ! -f "$ch" ]; then
    OMP_NUM_THREADS=1 python -u scripts/precompute_channel.py --kappa 0 --eta-ch 0.95 --d-in 100 --n-out 128 \
        --workers "$SLURM_CPUS_PER_TASK" --out "$ch"
fi
python -u scripts/validate_kappa0.py --channel "$ch" --pn 0 0.2 --nsup-max 3 --restarts 2 \
    --workers 6 --device "${DEVICE:-numpy}" --out results/validation_kappa0_"${DEVICE:-numpy}".json
