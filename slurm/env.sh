#!/bin/bash
# Shared environment for every job script. Source it from the repository root.
# Edit the "site" block once for your cluster.
#
# Job scripts get strict mode (set -euo pipefail). An interactive shell (e.g. an srun --pty
# session) does not: set -u would make bash's own tab completion fatal, and set -e would
# close the shell on any failing command.
[[ $- == *i* ]] || set -euo pipefail

# ---- site ---------------------------------------------------------------------
module purge; module load bluebear
module load bear-apps/2024a
module load Julia/1.12.2-linux-x86_64
module load CUDA/12.6.0

export CUDA_LOCAL_TOOLKIT="${CUDA_LOCAL_TOOLKIT:-0}"

# Package depot: somewhere with a few GB of space that compute nodes can read.
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-$HOME/.julia}"
export JULIA="${JULIA:-julia}"
# --------------------------------------------------------------------------------

export JULIA_NUM_PRECOMPILE_TASKS="${SLURM_CPUS_PER_TASK:-4}"
export THREADS="${SLURM_CPUS_PER_TASK:-4}"

# jobs must be submitted from the repository root
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f Project.toml && -d src && -d scripts ]] || { echo "run from the neural-nsum repository root" >&2; return 1 2>/dev/null || exit 1; }
mkdir -p logs

jv="$($JULIA --startup-file=no -e 'print(VERSION)')"
if [[ "$jv" != "1.12.2" ]]; then
    echo "warning: Julia $jv found, but the Manifest was resolved with 1.12.2" >&2
fi
echo "host $(hostname) | Julia $jv | depot $JULIA_DEPOT_PATH | threads $THREADS | job ${SLURM_JOB_ID:-none}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
