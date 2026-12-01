#!/bin/bash
# Submit a whole experiment: the training array, optional likelihood-baseline
# arrays, then the assessment once all of them have finished.
#
#   GPU_OPTS="-A myaccount -p gpu" CPU_OPTS="-A myaccount -p cpu" \
#       slurm/submit.sh <config> [--hmc] [--baseline <method>]...
#
# --hmc runs the config model's exact method (positive controls); --baseline adds a
# competitor (standard_poisson, cluster_re, concave_heap, ...). Both may be repeated/combined.
set -euo pipefail
CONFIG="${1:?usage: slurm/submit.sh <config> [--hmc] [--baseline <method>]...}"
GPU_OPTS="${GPU_OPTS:-}"; CPU_OPTS="${CPU_OPTS:-}"
mkdir -p logs
train=$(sbatch --parsable $GPU_OPTS slurm/train.sbatch "$CONFIG")
dep="afterok:${train}"
echo "training array: $train"
shift
while [[ $# -gt 0 ]]; do
    case "$1" in
        --hmc)      job=$(sbatch --parsable $CPU_OPTS slurm/hmc.sbatch "$CONFIG"); echo "exact HMC array: $job"; shift ;;
        --baseline) job=$(sbatch --parsable $CPU_OPTS slurm/hmc.sbatch "$CONFIG" "$2"); echo "baseline $2 array: $job"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 1 ;;
    esac
    dep="${dep}:${job}"
done
assess=$(sbatch --parsable $GPU_OPTS --dependency="$dep" slurm/assess.sbatch "$CONFIG")
echo "assessment:     $assess (after $dep)"
