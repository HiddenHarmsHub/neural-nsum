#!/bin/bash
# One-off environment setup: instantiate the Manifest, pin CUDA.jl to the CUDA
# 12.6 runtime, precompile, then check the GPU with a forward and backward
# pass of the real summary network and NPE. Run it once after cloning or
# whenever Manifest.toml changes.
#
#   mkdir -p logs && sbatch [-A account] [-p gpu-partition] slurm/instantiate.sbatch
#
# If compute nodes have no internet access, run the setup step on a login node
# first (`bash slurm/instantiate.sbatch` runs everything there; the GPU check
# is skipped without a GPU), then submit this job for the GPU check. Or set
# CUDA_LOCAL_TOOLKIT=1 to use the cluster's CUDA module (see slurm/env.sh).
#SBATCH --job-name=nnsum-setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out

source slurm/env.sh
$JULIA --project=. --startup-file=no -t "$THREADS" scripts/hpc_setup.jl setup
$JULIA --project=. --startup-file=no -t "$THREADS" scripts/hpc_setup.jl check
