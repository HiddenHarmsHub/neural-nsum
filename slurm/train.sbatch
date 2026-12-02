#!/bin/bash
# Train the ensemble of one experiment: one member per array task, one A100 each.
#
#   sbatch [-A account] [-p gpu-partition] slurm/train.sbatch <config>
#   e.g. sbatch slurm/train.sbatch pc_standard_sub500
#   (a single member: sbatch --array=3 slurm/train.sbatch <config>)
#
# Uses config/experiments/<config>.toml; writes output/models/<config>/member_<m>/.
# CPU threads simulate training data in the background (a Prefetcher) while
# the GPU trains. Training is simulation-bound on a GPU, so use every core the
# GPU allocation allows (18 per GPU on BlueBEAR).
#SBATCH --job-name=nnsum-train
#SBATCH --array=1-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --account=seymourg-bsbt
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --qos=bbgpu

CONFIG="${1:?usage: sbatch slurm/train.sbatch <config>}"
source slurm/env.sh
$JULIA --project=. --startup-file=no -t "$THREADS" scripts/10_train.jl "$CONFIG" "$SLURM_ARRAY_TASK_ID"
