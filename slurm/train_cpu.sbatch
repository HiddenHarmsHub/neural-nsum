#!/bin/bash
# CPU-only training: the same as train.sbatch, for when no GPU is available.
# One member per array task, with USE_GPU=0.
#
#   sbatch [-A account] [-p cpu-partition] slurm/train_cpu.sbatch <config>
#   (a single member: sbatch --array=3 slurm/train_cpu.sbatch <config>)
#
# On the CPU the network step dominates, not simulation: about 0.1–0.5 s per batch of 64 at
# n ≤ 500, so about 3–11 h per member for 100 NBE epochs, plus the NPE. That is practical
# for the positive controls and the sweep. At the full ESPHS design (n = 2406) it is about
# 2.4 s per batch, so more than 2 days per member: raise --time (within the partition's
# maximum), or use the GPU for those configs. Early stopping often ends training sooner.
# Threads serve both the simulation (Julia threads) and the network (BLAS).
#SBATCH --job-name=nnsum-train-cpu
#SBATCH --array=1-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x-%A_%a.out

CONFIG="${1:?usage: sbatch slurm/train_cpu.sbatch <config>}"
source slurm/env.sh
export USE_GPU=0
$JULIA --project=. --startup-file=no -t "$THREADS" scripts/10_train.jl "$CONFIG" "$SLURM_ARRAY_TASK_ID"
