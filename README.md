# NeuralNSUM

Simulation-based neural inference for aggregated relational data (ARD) and the
Network Scale-Up Method. The project is a Julia package (`src/`), with experiment
scripts (`scripts/`), baselines (`baselines/`, `R/`) and tests (`test/`).

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -t 4 -e 'include("test/runtests.jl")'      # unit tests (~3 min)
julia --project=. -t 8 scripts/00_timing.jl                   # simulation cost per data set
julia --project=. -t 8 scripts/01_esphs_signatures.jl         # ESPHS signature checks → results/signatures/
Rscript R/rwanda_basic_nsum.R                                 # basic NSUM benchmark (weighted, fixed)
```

`legacy/` holds the code exactly as used for the submitted manuscript. The rest of
this README documents that legacy pipeline. Its scripts are now under `legacy/`
rather than `src/`. See `CLAUDE.md` for the known issues in the legacy code and how
the package fixes them.

---

# Code supplement

This is the code supplement to *A Neural Estimation Framework for
Aggregated Relational Data under Intractable Likelihoods*. It contains
the Julia implementation of the simulation-based interval-NBE framework,
the three intractable NSUM extensions (stochastic block model,
latent-space, recall-subset), the well-specified Binomial-independent
positive control, the HMC benchmark, and the Rwanda application.

The supplement is self-contained: cloning this folder, instantiating
the Julia environment, and running the scripts in the order below
reproduces every numerical result and figure in the paper and its
supplementary material.

## Repository layout

```
code_supplement/
├── README.md
├── Project.toml                  Julia dependencies
├── data/
│   ├── networkreporting_survey.csv     Rwanda ARD survey
│   └── networkreporting_knownpop.csv   known-population sizes
└── legacy/
    ├── nsum_functions.jl                 priors, encoding, interval-NBE constructor
    ├── sbm_nsum.jl                       stochastic block model simulator
    ├── latent_nsum.jl                    latent-space simulator
    ├── recall_nsum.jl                    recall-subset simulator
    ├── mcmc_binomial_independent.jl      Turing HMC for the standard NSUM
    ├── load_rwanda_data.jl               Rwanda survey loader + Killworth helpers
    ├── rwanda_intnbe_common.jl           Rwanda-specific config + log10-prevalence wrappers
    │
    ├── train_standard_intnbe.jl          train the four interval-NBEs
    ├── train_sbm_intnbe.jl
    ├── train_latent_intnbe.jl
    ├── train_recall_intnbe.jl
    │
    ├── eval_intnbe.jl                    per-DGP coverage + scatter (Tables S1–S3, Figs S1–S3)
    ├── eval_intnbe_ood.jl                prior-misspecification sensitivity (Table S4)
    │
    ├── compare_mcmc_nbe.jl               HMC vs interval-NBE coverage (one slab)
    ├── aggregate_mcmc_nbe_comparison.jl  assemble the main HMC-vs-NBE table (Table 1)
    ├── smoketest_mcmc_nbe.jl             end-to-end pipeline check
    │
    ├── analyze_rwanda_intnbe_sbm.jl      Rwanda interval-NBE training + posterior
    ├── analyze_rwanda_intnbe_latent.jl
    ├── analyze_rwanda_intnbe_recall.jl
    ├── plot_rwanda_intnbe_comparison.jl  Rwanda comparison plot + table (Fig. 1, Table 2)
    └── rwanda_basic_nsum.R               basic NSUM benchmark via networkreporting
```

## Setup

Julia 1.9 or later. From the supplement folder:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

This installs all dependencies listed in `Project.toml`. First-time
instantiation may take 10–15 minutes because Flux, Turing, and
CairoMakie all precompile a lot of code; subsequent runs reuse the
compiled artefacts. Trained estimators and intermediate CSVs are
written under `output/`, which the scripts create on first run.

For the basic-NSUM benchmark used in the Rwanda comparison, you also
need R with the `networkreporting` and `surveybootstrap` packages.
These are not on CRAN; install from GitHub once with:

```r
remotes::install_github("dfeehan/networkreporting")
remotes::install_github("dfeehan/surveybootstrap")
```

## Reproducing the paper

### 1. Train the four interval-NBEs

Each trains a permutation-invariant DeepSets quantile estimator on
5 000 simulated datasets for 200 epochs and saves the model state.
Each script takes ~25 minutes on a single CPU core.

```bash
julia --project=. legacy/train_standard_intnbe.jl
julia --project=. legacy/train_sbm_intnbe.jl
julia --project=. legacy/train_latent_intnbe.jl
julia --project=. legacy/train_recall_intnbe.jl
```

Outputs: `output/models/nsum_intnbe_{standard,sbm,latent,recall}_state.bson`.

### 2. Per-DGP held-out coverage (supplementary Tables S1–S3, Figures S1–S3)

`eval_intnbe.jl` is model-agnostic via the `MODEL` env var. Each call
draws 1 000 prior-predictive datasets, evaluates the trained NBE on
them, writes a coverage summary CSV, and saves a five-panel scatter
plot of true versus predicted with 95% PI error bars.

```bash
MODEL=sbm    julia --project=. legacy/eval_intnbe.jl
MODEL=latent julia --project=. legacy/eval_intnbe.jl
MODEL=recall julia --project=. legacy/eval_intnbe.jl
```

Outputs: `output/intnbe/intnbe_summary_<model>.csv` and
`output/plots/intnbe_scatter_<model>.png`.

### 3. Prior-misspecification sensitivity (supplementary Table S4)

A single driver evaluates each of the three intractable interval-NBEs
under the training prior and two graded misspecifications (wider and
broad). Takes a few seconds total.

```bash
julia --project=. legacy/eval_intnbe_ood.jl
```

Outputs: `output/intnbe_ood/coverage_table.{csv,tex}` plus per-run raw
predictions.

### 4. HMC vs interval-NBE coverage benchmark (Table 1)

The benchmark fits HMC on 200 datasets per generative model
(4 chains × 2 000 iterations, 1 000 warmup), discarding non-convergent
fits up to two retries. The 200 datasets are split into 10 slabs of 20
for parallel execution. Each `(model, slab)` pair runs independently
and writes `output/mcmc_nbe_comparison/raw_<model>_slab<k>.csv`.

```bash
# 40 invocations total: standard, sbm, latent, recall × slabs 0..9
for MODEL in standard sbm latent recall; do
  for SLAB in 0 1 2 3 4 5 6 7 8 9; do
    julia --project=. legacy/compare_mcmc_nbe.jl $MODEL $SLAB
  done
done
```

A typical slab completes in 1–3 hours on 8 CPU cores. For larger
parallelism, dispatch each `(MODEL, SLAB)` pair as a separate job.

After all 40 slabs finish, assemble the headline table:

```bash
julia --project=. legacy/aggregate_mcmc_nbe_comparison.jl
```

Outputs: `output/mcmc_nbe_comparison/coverage_table.{csv,tex}` and
`output/mcmc_nbe_comparison/discards.csv`. The `.tex` file is the
exact source that produces Table 1.

A faster pipeline check (single dataset, 1 chain × 200 samples,
~3 minutes) is provided as `smoketest_mcmc_nbe.jl`:

```bash
julia --project=. legacy/smoketest_mcmc_nbe.jl sbm
```

### 5. Rwanda application (Figure 1, Table 2)

Three Rwanda-configuration interval-NBEs (n = 2 406, K_known = 22,
K_hidden = 4) are trained on the SBM, latent-space, and recall-subset
simulators, then applied to the real survey. Each training takes
1.5–2.5 hours on 8 CPU cores.

```bash
julia --project=. legacy/analyze_rwanda_intnbe_sbm.jl
julia --project=. legacy/analyze_rwanda_intnbe_latent.jl
julia --project=. legacy/analyze_rwanda_intnbe_recall.jl
```

Outputs: `output/rwanda/intnbe_summary_{sbm,latent,recall}.csv` and
`output/models/rwanda_intnbe_{sbm,latent,recall}_state.bson`.

The basic NSUM benchmark column requires the R script:

```bash
Rscript legacy/rwanda_basic_nsum.R
```

Output: `output/rwanda/basic_nsum_estimates.csv`.

Finally, build the comparison table and figure:

```bash
julia --project=. legacy/plot_rwanda_intnbe_comparison.jl
```

Outputs: `output/rwanda/intnbe_comparison_table.{csv,tex}` and
`output/plots/rwanda_intnbe_comparison.png`.

## Funding

The development of this software was supported by a UKRI Future Leaders Fellowship [MR/X034992/1]. 
