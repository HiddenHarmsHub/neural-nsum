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

Without a GPU, add `--cpu`: training and assessment then go to CPU nodes with `CPU_OPTS`
(`train_cpu.sbatch`, `assess_cpu.sbatch`, `USE_GPU=0`):

```bash
CPU_OPTS="-A <account> -p <cpu-partition>" slurm/submit.sh pc_standard_sub500 --cpu --hmc
```

That is practical for the positive controls and the sweep (n ≤ 500: about 3–11 h per member).
At the full ESPHS design (n = 2406) it is more than 2 days per member, so use the GPU there.

`--cpu-assess` trains on the GPU but runs the assessment on a CPU node (`assess_cpu.sbatch`, with
`CPU_OPTS`). The assessment takes minutes on CPUs (3 min for the n ≤ 500 positive controls), so it
need not queue for a GPU. `GPU_OPTS` then applies to training only:

```bash
GPU_OPTS="--time=12:00:00" slurm/submit.sh seqrecall_esphs --cpu-assess
```

Or step by step:

| job | resources | what it does |
|---|---|---|
| `train.sbatch <config>` | array 1–5, 1 GPU + 18 CPUs each (the per-GPU limit), ≤ 24 h | one ensemble member per task: NBE, then NPE on the frozen summary |
| `hmc.sbatch <config> [method]` | array 1–40, 4 CPUs each, ≤ 12 h | NUTS on the first `N_hmc` test sets (resumable); see section 3 |
| `assess.sbatch <config>` | 1 GPU + 16 CPUs, ≤ 4 h | G2 diagnostics, plus the HMC comparison if HMC output exists |
| `train_cpu.sbatch <config>` | array 1–5, 32 CPUs each, ≤ 72 h | as `train.sbatch`, without a GPU |
| `assess_cpu.sbatch <config>` | 32 CPUs, ≤ 12 h | as `assess.sbatch`, without a GPU |
| `analysis_cpu.sbatch <script.jl> [config ...]` | 32 CPUs, ≤ 12 h | as `analysis.sbatch` (section 5), without a GPU |

Resubmit a single failed member with `sbatch --array=<m> slurm/train.sbatch <config>` (or `train_cpu.sbatch`).

## 3. Likelihood baselines

`--hmc` runs the config model's exact method; `--baseline <method>` adds a competitor. Both
go into the assessment's dependency, and `11_assess.jl` reads them (HMC → the gold-standard
comparison; others → `competitors.csv`).

| method | exact for | used as |
|---|---|---|
| `standard_poisson` | `StandardNSUM(count = :poisson)` | gold standard for `pc_standard_sub500`; naive baseline elsewhere |
| `sbm_poisson` | `SBMNSUM(count = :poisson)` | gold standard for `pc_sbm_sub500` (blocks summed out, with a mode search) |
| `seqrecall_exact` | `SeqRecallNSUM` | gold standard for `pc_seqrecall_sub150` (two-block Gibbs: exact FFBS of regimes and true counts + NUTS, with a mode search) |
| `cluster_re` | — | competitor for the clustered models (cluster random-effects NSUM) |
| `concave_heap` | — | competitor for the SeqRecall models (concave curve, heaping as interval censoring) |
| `zheng_od` | — | published competitor for every model: Zheng, Salganik & Gelman (2006) overdispersed NSUM |
| `laga_corr` | — | published competitor for every model: Laga, Bao & Niu (2023) correlated NSUM |

```bash
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh pc_sbm_sub500 --hmc                   # second positive control
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh pc_seqrecall_sub150 --hmc             # third positive control (see the note below)
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh clustered_esphs --baseline cluster_re --baseline standard_poisson --baseline zheng_od
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh seqrecall_esphs --baseline concave_heap --baseline zheng_od
```

Measured cost per fit (4 chains × (1000 + 1000) on 4 threads, 500-respondent subdesign):

| method | per fit | notes |
|---|---|---|
| `standard_poisson` | 0.5–1 min | |
| `sbm_poisson` | 3–5 min | includes the EM starts and 8 exploration chains |
| `cluster_re` | 10–15 min | |
| `concave_heap` | about 20 min | |
| `zheng_od` | about 7 min | |
| `laga_corr` | about 90 min | n × K latents; a few divergences (15 of 4000 draws) are typical |
| `seqrecall_exact` | about 1 h at n = 150 | FFBS-bound (0.2–1.5 s per sweep, up to 6 s for extreme high-degree draws); includes 8 exploration chains |

A fit that misses R̂ < 1.01 or ESS > 400 is refitted once with 2000 warm-up iterations
(about 1.5× the cost). For `standard_poisson` and `sbm_poisson` the refit also switches the
log-degrees from centred to non-centred, and the SBM refit draws 2000 per chain (about 2.5× the
cost); if both attempts fail, the one with the lower R̂ is kept (`scripts/12_hmc.jl`). Fits at the ESPHS design (n = 2405) cost roughly 5× more. The default
array (40 tasks, 5 fits each, 12 h) is enough for everything except `laga_corr` at ESPHS
(about 7–8 h per fit); give it one fit per task:
`sbatch --array=1-200 --time=24:00:00 slurm/hmc.sbatch clustered_esphs laga_corr`.

`seqrecall_exact` on `pc_seqrecall_sub150`: give each fit its own task, since a retry doubles
the cost: `sbatch --array=1-200 --time=24:00:00 slurm/hmc.sbatch pc_seqrecall_sub150`, or use
`submit.sh … --hmc` after editing the array line. Its correctness is checked by
`scripts/14_geweke_seqrecall.jl` (a Geweke joint-distribution test against the simulator), and
its calibration by the HMC coverage that `11_assess.jl` reports on the 200 fits.

To rerun single HMC tasks (for example after a crash), keep the original task count, or the
task fits the wrong data sets. Pass the count through `--export`, because BlueBEAR does not forward
your shell's environment (a plain `NTASKS=40 sbatch …` is ignored, and the job now refuses to run):
`sbatch --export=ALL,NTASKS=40 --array=20 slurm/hmc.sbatch <config> [method]`. A task resumes from its output
file, so data sets it had already finished are skipped.

To fit the baselines to the real ESPHS data for the Rwanda forest plot:
`sbatch -A <account> -p <cpu-partition> -c 4 --time=24:00:00 --wrap "julia --project=. -t 4 scripts/22_baselines_esphs.jl"`
(after `source slurm/env.sh`; or run it on any 4-core machine).

## 4. Size and budget sweep (with the positive control)

```bash
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh pc_standard_sub500 --hmc   # note the HMC array job id it prints
GPU_OPTS="..." CPU_OPTS="..." HMC_JOB=<hmc jobid> slurm/submit_sweep.sh
```

This trains one member of each `pc_sweep_*` config (S, M, L and XL networks; M with 2× and 4× the
per-epoch budget), assesses each against the positive control's HMC fits, and writes
`results/sweep/` (table, figure and summary).

## 5. Analyses on trained ESPHS-design ensembles

```bash
sbatch -A <account> -p <gpu-partition> slurm/analysis.sbatch scripts/20_rwanda.jl     # ESPHS estimates, OOD, forest plot
sbatch -A <account> -p <gpu-partition> slurm/analysis.sbatch scripts/21_misspec.jl    # misspecification matrix
```

Both default to the five ladder configs and skip any that are not trained yet. They are mostly
simulation plus light inference, so they also run well on a CPU node, without queueing for a GPU:

```bash
sbatch slurm/analysis_cpu.sbatch scripts/20_rwanda.jl      # 32 CPUs, USE_GPU=0, ≤ 12 h
sbatch slurm/analysis_cpu.sbatch scripts/21_misspec.jl
```

## Suggested order

1. `pc_standard_sub500 --hmc`: the positive control. If the NBE cannot match
   HMC's calibration on a well-specified, tractable model, nothing downstream
   is meaningful.
2. `pc_sbm_sub500 --hmc` and `pc_seqrecall_sub150 --hmc`: the second and third positive
   controls, with nuisance structure (community and response ladders).
3. `standard_esphs`, `sbm_esphs`, `clustered_esphs`, `seqrecall_esphs`,
   `seqrecall_vis_esphs`: the ladders at the ESPHS design, with their competitors
   (section 3).

Run `test` locally first (`julia --project=. -t 8 scripts/10_train.jl test 1`) after
any code change; it takes a few minutes on CPU. After changing a baseline, run
`julia --project=. -t 4 scripts/test_hmc.jl` (gradient checks plus short fits, about 5 min).
