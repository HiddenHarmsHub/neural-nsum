# Aggregate slab-level CSVs from compare_mcmc_nbe.jl and produce the
# coverage table reported in the paper.
#
# Inputs:
#   output/mcmc_nbe_comparison/raw_<model>_slab<k>.csv  for each k, model
#
# Outputs:
#   output/mcmc_nbe_comparison/coverage_table.csv  — long format (MCMC 50/80/95
#                                                    + NBE 95)
#   output/mcmc_nbe_comparison/coverage_table.tex  — LaTeX source, paste-ready
#   output/mcmc_nbe_comparison/discards.csv        — per-model discard counts
#
# Run (after all slab jobs finish):
#   julia --project=. src/aggregate_mcmc_nbe_comparison.jl

using CSV, DataFrames, Statistics, Printf

const MODELS       = ["standard", "sbm", "latent", "recall"]
const MODEL_LABELS = Dict(
    "standard" => "Standard NSUM (well-specified)",
    "sbm"      => "Stochastic block model",
    "latent"   => "Latent-space",
    "recall"   => "Recall-subset",
)
const PARAM_LABELS = Dict(
    "mu_d"    => raw"$\mu_d$",
    "sigma_d" => raw"$\sigma_d$",
    "p_1"     => raw"$p_1$",
    "p_2"     => raw"$p_2$",
    "p_3"     => raw"$p_3$",
)
const PARAM_ORDER  = ["mu_d", "sigma_d", "p_1", "p_2", "p_3"]

indir  = joinpath("output", "mcmc_nbe_comparison")
outdir = indir

# ============================================================================
# Load and concatenate all slab CSVs
# ============================================================================

all_df = DataFrame()
for model in MODELS
    slab_files = filter(f -> startswith(f, "raw_$(model)_slab") && endswith(f, ".csv"),
                        readdir(indir))
    isempty(slab_files) && (@warn "No slab files for $model"; continue)
    for f in slab_files
        df = CSV.read(joinpath(indir, f), DataFrame)
        df[!, :model] .= model
        append!(all_df, df; cols = :union, promote = true)
    end
end

nrow(all_df) == 0 && error("No slab CSVs found in $indir.")

# ============================================================================
# Discard counts
# ============================================================================

discard_rows = NamedTuple[]
for model in MODELS
    sub = filter(:model => ==(model), all_df)
    isempty(sub) && continue
    per_ds = combine(groupby(sub, :dataset_id), :discarded => first => :discarded)
    n_total    = nrow(per_ds)
    n_discard  = sum(per_ds.discarded)
    n_keep     = n_total - n_discard
    push!(discard_rows, (
        model        = model,
        n_total      = n_total,
        n_discarded  = n_discard,
        n_converged  = n_keep,
        discard_rate = n_total > 0 ? n_discard / n_total : 0.0,
    ))
end
discard_df = DataFrame(discard_rows)
CSV.write(joinpath(outdir, "discards.csv"), discard_df)
println("Discard summary:")
println(discard_df)

# ============================================================================
# Coverage table — both arms reported on convergent fits only, to keep the
# comparison on like-for-like data.
# ============================================================================

keep = filter(:discarded => ==(false), all_df)

cov_rows = NamedTuple[]
for model in MODELS
    for pname in PARAM_ORDER
        sub = filter(row -> row.model == model && row.param == pname, keep)
        isempty(sub) && continue
        push!(cov_rows, (
            model    = model,
            param    = pname,
            n        = nrow(sub),
            mcmc_50  = mean(sub.in50_mcmc),
            mcmc_80  = mean(sub.in80_mcmc),
            mcmc_95  = mean(sub.in95_mcmc),
            nbe_95   = mean(sub.in95_nbe),
        ))
    end
end
cov_df = DataFrame(cov_rows)
CSV.write(joinpath(outdir, "coverage_table.csv"), cov_df)

println("\nCoverage table (long):")
println(cov_df)

# ============================================================================
# LaTeX source for paste into the paper
# ============================================================================

fmt(x) = @sprintf("%.3f", x)

open(joinpath(outdir, "coverage_table.tex"), "w") do io
    println(io, raw"""
\begin{table}[!t]
  \centering
  \caption{Empirical coverage of central credible intervals on 200
  prior-predictive datasets per generative model (survey of $n = 500$
  respondents). MCMC fits the Binomial-independent NSUM model under
  HMC (four chains $\times$ 2000 iterations, 1000 warmup; slots
  discarded if $\hat{R} \geq 1.01$ or $\mathrm{ESS} \leq 400$ on any
  global parameter after two retries) and reports central 50, 80, and
  95\,\% credible-interval coverage on convergent fits only. The
  interval-NBE is the cumulative-gap quantile estimator trained at
  $\boldsymbol{\tau} = (0.025, 0.5, 0.975)$ described in
  Section~\ref{sec:intnbe}; coverage is the empirical proportion of
  prior-predictive draws for which the true parameter falls inside the
  95\,\% prediction interval. Hidden-population prevalence intervals
  are mapped from the log scale by exponentiation, which preserves the
  level. Discard rates per model are reported beneath the table.}
  \label{tab:mcmc_nbe_coverage}
  \begin{tabular}{llcccc}
    \toprule
    & & \multicolumn{3}{c}{MCMC (Binomial-independent)} & {Interval-NBE} \\
    \cmidrule(lr){3-5}\cmidrule(lr){6-6}
    Generative model & Parameter & 50\,\% & 80\,\% & 95\,\% & 95\,\% \\
    \midrule""")

    for (i, model) in enumerate(MODELS)
        model_label = MODEL_LABELS[model]
        for (j, pname) in enumerate(PARAM_ORDER)
            row_idx = findfirst(r -> r.model == model && r.param == pname, eachrow(cov_df))
            isnothing(row_idx) && continue
            r = cov_df[row_idx, :]
            left = j == 1 ? model_label : ""
            println(io,
                "    $left & $(PARAM_LABELS[pname]) & ",
                "$(fmt(r.mcmc_50)) & $(fmt(r.mcmc_80)) & $(fmt(r.mcmc_95)) & ",
                "$(fmt(r.nbe_95)) \\\\")
        end
        i < length(MODELS) && println(io, raw"    \midrule")
    end

    println(io, raw"""    \bottomrule
  \end{tabular}
\end{table}""")

    println(io)
    println(io, "% Discard rates (for caption or inline note):")
    for r in eachrow(discard_df)
        println(io, "%   $(r.model): $(r.n_discarded) / $(r.n_total) discarded " *
                    "($(fmt(r.discard_rate * 100))\\%).")
    end
end

println("\nWrote:")
println("  ", joinpath(outdir, "coverage_table.csv"))
println("  ", joinpath(outdir, "coverage_table.tex"))
println("  ", joinpath(outdir, "discards.csv"))
