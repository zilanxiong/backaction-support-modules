#!/bin/bash
# Precompute Kraus channels for a loss configuration at 9 frequencies, one array task each.
#   sbatch --export=ALL,TAG=stack,ETA_CH=0.99,ETA_OUT=0.90 scripts/precompute_channels.slurm
#   sbatch --export=ALL,TAG=out95,ETA_OUT=0.95 scripts/precompute_channels.slurm
# Frequencies: 10 Hz .. 1 kHz, 9 points log-spaced (array index 0..8; 0 = 10 Hz is the slow one).
#SBATCH --job-name=kraus-channel
#SBATCH --account=ligo-controls
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --array=0-8
#SBATCH --cpus-per-task=28
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/kraus-%A_%a.out
set -euo pipefail
mkdir -p logs
cd "$HOME/backaction-support-modules"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate backaction-support
export OMP_NUM_THREADS=1
TAG="${TAG:?set TAG, e.g. --export=ALL,TAG=stack,ETA_CH=0.99,ETA_OUT=0.90}"
freq=$(python -c "import numpy as np; print(f'{np.logspace(1, 3, 9)[$SLURM_ARRAY_TASK_ID]:.4f}')")
python -u scripts/precompute_channel.py --freq-hz "$freq" \
    --eta-in "${ETA_IN:-1.0}" --eta-ch "${ETA_CH:-1.0}" --eta-out "${ETA_OUT:-1.0}" --pn-in "${PN_IN:-0.0}" \
    --d-in "${D_IN:-100}" --n-out "${N_OUT:-224}" --workers "$SLURM_CPUS_PER_TASK" \
    --out "channels/$TAG/f$(printf '%08.3f' "$freq").npz"
