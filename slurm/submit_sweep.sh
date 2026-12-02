#!/bin/bash
# Submit the network-size / budget sweep on the positive control: one training
# task per pc_sweep_* config, then its assessment, then the summary table.
# The assessments reuse pc_standard_sub500's HMC fits, so if that HMC array is
# still running, pass its job id to wait for it:
#
#   GPU_OPTS="-A myaccount -p gpu" HMC_JOB=<jobid> slurm/submit_sweep.sh [--cpu]
#
# --cpu trains and assesses on CPU nodes (train_cpu/assess_cpu.sbatch, with CPU_OPTS) instead of
# on GPUs. At n = 500 a member takes about 3–5.5 h on 32 CPUs for the M network; the L and XL
# networks take longer (raise --time via CPU_OPTS if a job hits the 72 h limit).
#
# When everything has finished: julia --project=. scripts/13_sweep_summary.jl
# (or let the final summary job run it).
set -euo pipefail
GPU_OPTS="${GPU_OPTS:-}"; CPU_OPTS="${CPU_OPTS:-}"
mkdir -p logs
TRAIN_JOB=slurm/train.sbatch; ASSESS_JOB=slurm/assess.sbatch; NN_OPTS="$GPU_OPTS"
for a in "$@"; do
    case "$a" in
        --cpu) TRAIN_JOB=slurm/train_cpu.sbatch; ASSESS_JOB=slurm/assess_cpu.sbatch; NN_OPTS="$CPU_OPTS" ;;
        *) echo "unknown option $a" >&2; exit 1 ;;
    esac
done
deps=()
for f in config/experiments/pc_sweep_*.toml; do
    c="$(basename "$f" .toml)"
    train=$(sbatch --parsable $NN_OPTS --array=1 "$TRAIN_JOB" "$c")
    dep="afterok:${train}"
    [[ -n "${HMC_JOB:-}" ]] && dep="${dep}:${HMC_JOB}"
    assess=$(sbatch --parsable $NN_OPTS --dependency="$dep" "$ASSESS_JOB" "$c")
    deps+=("$assess")
    echo "$c: train $train, assess $assess"
done
summary=$(sbatch --parsable $CPU_OPTS --dependency="afterany:$(IFS=:; echo "${deps[*]}")" \
          --job-name=nnsum-sweep --time=00:30:00 --cpus-per-task=2 --mem=8G --output=logs/%x-%j.out \
          --wrap="source slurm/env.sh && \$JULIA --project=. --startup-file=no scripts/13_sweep_summary.jl")
echo "summary: $summary"
