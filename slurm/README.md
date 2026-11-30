# Running on the HPC (SLURM, A100-40, CUDA 12.6)

Submit every job from the repository root. Logs go to `logs/`; trained models
and HMC fits go to `output/` (both gitignored); assessment results go to
`results/assess/<config>/`.

## 1. One-off setup

Edit the "site" block of `slurm/env.sh`: how to get Julia 1.12.2 (a module or
juliaup), the depot location, and optionally the CUDA 12.6.0 module. Then:

```bash
mkdir -p logs
sbatch -A <account> -p <gpu-partition> slurm/instantiate.sbatch
```

The job instantiates the Manifest, pins CUDA.jl to CUDA 12.6 (written to
`LocalPreferences.toml`, gitignored), precompiles, and runs a GPU check. The
check is a forward and backward pass of the real summary network, NBE and NPE,
compared with the CPU. The log should end with `GPU check PASSED`.

If GPU nodes have no internet access, run `bash slurm/instantiate.sbatch` on a
login node first (it downloads everything and skips the GPU check), then submit
the job for the check. Alternatively, set `CUDA_LOCAL_TOOLKIT=1` and load the
cluster's CUDA module in `env.sh`, so no CUDA runtime is downloaded.

Rerun the setup whenever `Manifest.toml` changes.

## 2. An experiment

Experiments are `config/experiments/<config>.toml`. The whole pipeline is:

```bash
GPU_OPTS="-A <account> -p <gpu-partition>" CPU_OPTS="-A <account> -p <cpu-partition>" \
    slurm/submit.sh pc_standard_sub500 --hmc       # positive control: train + HMC, then assess
GPU_OPTS="..." slurm/submit.sh clustered_esphs      # other models: train, then assess
```

Or step by step:

| job | resources | what it does |
|---|---|---|
| `train.sbatch <config>` | array 1–5, 1 GPU + 16 CPUs each, ≤ 24 h | one ensemble member per task: NBE, then NPE on the frozen summary |
| `hmc.sbatch <config>` | array 1–40, 4 CPUs each, ≤ 12 h | NUTS on the first `N_hmc` test sets (resumable) |
| `assess.sbatch <config>` | 1 GPU + 16 CPUs, ≤ 4 h | G2 diagnostics, plus the HMC comparison if HMC output exists |

Resubmit a single failed member with `sbatch --array=<m> slurm/train.sbatch <config>`.

## Suggested order

1. `pc_standard_sub500 --hmc`: the positive control. If the NBE cannot match
   HMC's calibration on a well-specified, tractable model, nothing downstream
   is meaningful.
2. `standard_esphs`, `sbm_esphs`, `clustered_esphs`, `seqrecall_esphs`,
   `seqrecall_vis_esphs`: the ladders at the ESPHS design.

Run `smoke` locally first (`julia --project=. -t 8 scripts/10_train.jl smoke 1`) after
any code change; it takes a few minutes on CPU.
