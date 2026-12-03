#!/bin/bash
# Submit a whole experiment: the training array, optional likelihood-baseline
# arrays, then the assessment once all of them have finished.
#
#   GPU_OPTS="-A myaccount -p gpu" CPU_OPTS="-A myaccount -p cpu" \
#       slurm/submit.sh <config> [--cpu | --cpu-assess] [--hmc] [--baseline <method>]...
#
# --cpu trains and assesses on CPU nodes (train_cpu/assess_cpu.sbatch, with CPU_OPTS) instead
# of on a GPU; see train_cpu.sbatch for what that costs.
# --cpu-assess trains on the GPU but assesses on a CPU node (assess_cpu.sbatch, with CPU_OPTS):
# the assessment takes minutes on CPUs, so it need not queue for a GPU.
# --hmc runs the config model's exact method (positive controls); --baseline adds a
# competitor (standard_poisson, cluster_re, concave_heap, ...). Both may be repeated/combined.
set -euo pipefail
CONFIG="${1:?usage: slurm/submit.sh <config> [--cpu | --cpu-assess] [--hmc] [--baseline <method>]...}"
GPU_OPTS="${GPU_OPTS:-}"; CPU_OPTS="${CPU_OPTS:-}"
mkdir -p logs
# --cpu and --cpu-assess may appear anywhere among the options
TRAIN_JOB=slurm/train.sbatch; ASSESS_JOB=slurm/assess.sbatch; NN_OPTS="$GPU_OPTS"; ASSESS_OPTS="$GPU_OPTS"
for a in "$@"; do
    case "$a" in
        --cpu)        TRAIN_JOB=slurm/train_cpu.sbatch; ASSESS_JOB=slurm/assess_cpu.sbatch; NN_OPTS="$CPU_OPTS"; ASSESS_OPTS="$CPU_OPTS" ;;
        --cpu-assess) ASSESS_JOB=slurm/assess_cpu.sbatch; ASSESS_OPTS="$CPU_OPTS" ;;
    esac
done
train=$(sbatch --parsable $NN_OPTS "$TRAIN_JOB" "$CONFIG")
dep="afterok:${train}"
echo "training array: $train"
shift
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu|--cpu-assess) shift; continue ;;
        --hmc)      job=$(sbatch --parsable $CPU_OPTS slurm/hmc.sbatch "$CONFIG"); echo "exact HMC array: $job"; shift ;;
        --baseline) job=$(sbatch --parsable $CPU_OPTS slurm/hmc.sbatch "$CONFIG" "$2"); echo "baseline $2 array: $job"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 1 ;;
    esac
    dep="${dep}:${job}"
done
assess=$(sbatch --parsable $ASSESS_OPTS --dependency="$dep" "$ASSESS_JOB" "$CONFIG")
echo "assessment:     $assess (after $dep)"
