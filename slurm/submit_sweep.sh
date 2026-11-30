#!/bin/bash
# Submit the network-size / budget sweep on the positive control: one training
# task per pc_sweep_* config, then its assessment, then the summary table.
# The assessments reuse pc_standard_sub500's HMC fits, so if that HMC array is
# still running, pass its job id to wait for it:
#
#   GPU_OPTS="-A myaccount -p gpu" HMC_JOB=<jobid> slurm/submit_sweep.sh
#
# When everything has finished: julia --project=. scripts/13_sweep_summary.jl
# (or let the final summary job run it).
set -euo pipefail
GPU_OPTS="${GPU_OPTS:-}"; CPU_OPTS="${CPU_OPTS:-}"
mkdir -p logs
deps=()
for f in config/experiments/pc_sweep_*.toml; do
    c="$(basename "$f" .toml)"
    train=$(sbatch --parsable $GPU_OPTS --array=1 slurm/train.sbatch "$c")
    dep="afterok:${train}"
    [[ -n "${HMC_JOB:-}" ]] && dep="${dep}:${HMC_JOB}"
    assess=$(sbatch --parsable $GPU_OPTS --dependency="$dep" slurm/assess.sbatch "$c")
    deps+=("$assess")
    echo "$c: train $train, assess $assess"
done
summary=$(sbatch --parsable $CPU_OPTS --dependency="afterany:$(IFS=:; echo "${deps[*]}")" \
          --job-name=nnsum-sweep --time=00:30:00 --cpus-per-task=2 --mem=8G --output=logs/%x-%j.out \
          --wrap="source slurm/env.sh && \$JULIA --project=. --startup-file=no scripts/13_sweep_summary.jl")
echo "summary: $summary"
