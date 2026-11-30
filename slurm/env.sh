#!/bin/bash
# Shared environment for every job script. Source it from the repository root.
# Edit the "site" block once for your cluster.
set -euo pipefail

# ---- site ---------------------------------------------------------------------
# Julia 1.12.2 (must match Manifest.toml). Either load a module...
#   module purge
#   module load Julia/1.12.2
# ...or use juliaup, if it is installed in your home directory:
#   export PATH="$HOME/.juliaup/bin:$PATH"
#
# CUDA: by default CUDA.jl downloads its own CUDA 12.6 runtime (artifact) during
# instantiation. If GPU nodes have no internet access, use the cluster toolkit
# instead: set CUDA_LOCAL_TOOLKIT=1 before instantiating and load the module here:
#   module load CUDA/12.6.0
export CUDA_LOCAL_TOOLKIT="${CUDA_LOCAL_TOOLKIT:-0}"

# Package depot: somewhere with a few GB of space that compute nodes can read.
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-$HOME/.julia}"
export JULIA="${JULIA:-julia}"
# --------------------------------------------------------------------------------

export JULIA_NUM_PRECOMPILE_TASKS="${SLURM_CPUS_PER_TASK:-4}"
export THREADS="${SLURM_CPUS_PER_TASK:-4}"

# jobs must be submitted from the repository root
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f Project.toml && -d src && -d scripts ]] || { echo "submit from the neural-nsum repository root" >&2; exit 1; }
mkdir -p logs

jv="$($JULIA --startup-file=no -e 'print(VERSION)')"
if [[ "$jv" != "1.12.2" ]]; then
    echo "warning: Julia $jv found, but the Manifest was resolved with 1.12.2" >&2
fi
echo "host $(hostname) | Julia $jv | depot $JULIA_DEPOT_PATH | threads $THREADS | job ${SLURM_JOB_ID:-none}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
