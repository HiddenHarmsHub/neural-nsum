#!/bin/bash
# Submit a whole experiment: the training array, the HMC array (positive
# control configs only), then the assessment once both have finished.
#
#   GPU_OPTS="-A myaccount -p gpu" CPU_OPTS="-A myaccount -p cpu" slurm/submit.sh <config> [--hmc]
set -euo pipefail
CONFIG="${1:?usage: slurm/submit.sh <config> [--hmc]}"
GPU_OPTS="${GPU_OPTS:-}"; CPU_OPTS="${CPU_OPTS:-}"
mkdir -p logs
train=$(sbatch --parsable $GPU_OPTS slurm/train.sbatch "$CONFIG")
dep="afterok:${train}"
echo "training array: $train"
if [[ "${2:-}" == "--hmc" ]]; then
    hmc=$(sbatch --parsable $CPU_OPTS slurm/hmc.sbatch "$CONFIG")
    dep="${dep}:${hmc}"
    echo "HMC array:      $hmc"
fi
assess=$(sbatch --parsable $GPU_OPTS --dependency="$dep" slurm/assess.sbatch "$CONFIG")
echo "assessment:     $assess (after $dep)"
