# Compare the three Rwanda interval-NBE point + 95 % PI estimates (SBM,
# latent, recall) against each other and against the published Rwanda
# NSUM numbers from Rwanda Biomedical Centre (2014). Requires that
# analyze_rwanda_intnbe_{sbm,latent,recall}.jl have already produced their
# summary CSVs in output/rwanda/.
#
# Run:  julia --project=. src/plot_rwanda_intnbe_comparison.jl
#
# Outputs:
#   output/rwanda/intnbe_comparison_table.csv  — long format, all three models
#   output/rwanda/intnbe_comparison_table.tex  — paste-ready booktabs LaTeX
#   output/plots/rwanda_intnbe_comparison.png  — error-bar plot

include(joinpath(@__DIR__, "rwanda_intnbe_common.jl"))

using CSV, DataFrames, Statistics, Printf
using CairoMakie

cfg = rwanda_config()

# ============================================================================
# Basic NSUM benchmark — the Killworth point estimator + rescaled-bootstrap
# CIs as implemented in Dennis Feehan's `networkreporting` R package.
# Computed by src/rwanda_basic_nsum.R, applied to the same survey at total
# population = 10M. We treat this as the published-style anchor against
# which the three NBE-based estimates are compared.
# ============================================================================

const BENCHMARK_LABEL = "Basic NSUM"
const BENCHMARK_CSV   = "output/rwanda/basic_nsum_estimates.csv"

function load_benchmark()
    out = Dict{String, NamedTuple}()
    if !isfile(BENCHMARK_CSV)
        @warn "Missing $BENCHMARK_CSV — run `Rscript src/rwanda_basic_nsum.R` first."
        return out
    end
    df = CSV.read(BENCHMARK_CSV, DataFrame)
    for r in eachrow(df)
        out[String(r.population)] = (point = Float64(r.point),
                                     lo = Float64(r.ci_lo),
                                     hi = Float64(r.ci_hi))
    end
    return out
end
const PUBLISHED_SIZES = load_benchmark()

# ============================================================================
# Load summaries
# ============================================================================

function load_summary(model::String)
    path = "output/rwanda/intnbe_summary_$(lowercase(model)).csv"
    isfile(path) ||
        error("Missing $path — run analyze_rwanda_intnbe_$(lowercase(model)).jl first.")
    return CSV.read(path, DataFrame)
end

models = ["SBM", "Latent", "Recall"]
colors = Dict("SBM" => :steelblue, "Latent" => :darkorange, "Recall" => :seagreen)
summaries = Dict(m => load_summary(m) for m in models)

# ============================================================================
# Wide table — three models × {μ_d, σ_d, prevalences, sizes} as
# `med [lo, hi]` cells.
# ============================================================================

param_cols = vcat(["mu_d", "sigma_d"], String.(cfg.hidden_names))
size_cols  = ["N_" * String(n) for n in cfg.hidden_names]

function fetch(df::DataFrame, pname::String)
    row = filter(:parameter => ==(pname), df)
    nrow(row) == 1 || error("$(pname) missing/duplicate in summary")
    r = first(row)
    return (med = r.post_med, lo = r.ci_lo, hi = r.ci_hi)
end

println("\nInterval-NBE summary (median [95 % PI]) — all three Rwanda fits:")
println("─" ^ 105)
print(rpad("parameter", 18))
for m in models
    print(rpad(m, 29))
end
println()
println("─" ^ 105)
for p in param_cols
    print(rpad(p, 18))
    for m in models
        v = fetch(summaries[m], p)
        digits = (p in ("mu_d", "sigma_d")) ? 3 : 6
        cell = "$(round(v.med, digits=digits)) [$(round(v.lo, digits=digits)), $(round(v.hi, digits=digits))]"
        print(rpad(cell, 29))
    end
    println()
end
println("─" ^ 105)

println("\nImplied hidden-population sizes (median [95 % PI]):")
print(rpad("population", 18))
for m in models; print(rpad(m, 29)); end
print(rpad("$BENCHMARK_LABEL (Feehan)", 30))
println()
println("─" ^ 130)
for (i, name) in enumerate(cfg.hidden_names)
    print(rpad(name, 18))
    for m in models
        v = fetch(summaries[m], "N_$name")
        cell = "$(round(Int, v.med)) [$(round(Int, v.lo)), $(round(Int, v.hi))]"
        print(rpad(cell, 29))
    end
    pub = get(PUBLISHED_SIZES, String(name), nothing)
    if isnothing(pub)
        print(rpad("—", 30))
    else
        print(rpad("$(pub.point) [$(pub.lo), $(pub.hi)]", 30))
    end
    println()
end
println("─" ^ 130)

# ============================================================================
# Long-format CSV
# ============================================================================

long_rows = NamedTuple[]
for m in models, p in vcat(param_cols, size_cols)
    v = fetch(summaries[m], p)
    push!(long_rows, (model = m, parameter = p,
                      post_med = v.med, ci_lo = v.lo, ci_hi = v.hi))
end
for k in cfg.hidden_names
    pub = get(PUBLISHED_SIZES, String(k), nothing)
    isnothing(pub) && continue
    push!(long_rows, (model = BENCHMARK_LABEL, parameter = "N_$(k)",
                      post_med = Float64(pub.point),
                      ci_lo = Float64(pub.lo), ci_hi = Float64(pub.hi)))
end
CSV.write("output/rwanda/intnbe_comparison_table.csv", DataFrame(long_rows))

# ============================================================================
# LaTeX table — implied hidden-population sizes alongside published anchors
# ============================================================================

fmt_size(x) = @sprintf("%s", string(round(Int, x)))

open("output/rwanda/intnbe_comparison_table.tex", "w") do io
    println(io, raw"""
\begin{table}[!t]
  \centering
  \caption{Rwanda NSUM hidden-population size estimates from the
  interval-NBE under three intractable data-generating processes,
  alongside the basic NSUM (Killworth) estimator with rescaled-bootstrap
  CI as implemented in the \texttt{networkreporting} R package
  (\citealp{feehan_etal_2016}). Each cell reports the posterior median
  followed by the 95\,\% prediction interval (or the bootstrap 95\,\% CI
  for the basic NSUM column).}
  \label{tab:rwanda_intnbe}
  \begin{tabular}{lcccc}
    \toprule
    Hidden population & SBM & Latent-space & Recall-subset & Basic NSUM \\
    \midrule""")
    for k in cfg.hidden_names
        cells = String[]
        for m in models
            v = fetch(summaries[m], "N_$k")
            push!(cells, "$(fmt_size(v.med)) [$(fmt_size(v.lo)), $(fmt_size(v.hi))]")
        end
        pub = get(PUBLISHED_SIZES, String(k), nothing)
        push!(cells, isnothing(pub) ?
            "---" :
            "$(fmt_size(pub.point)) [$(fmt_size(pub.lo)), $(fmt_size(pub.hi))]")
        println(io, "    $(String(k)) & ", join(cells, " & "), raw" \\\\")
    end
    println(io, raw"""    \bottomrule
  \end{tabular}
\end{table}""")
end

# ============================================================================
# Plot: error bars per (population, model) + published anchor
# ============================================================================

mkpath("output/plots")

fig = Figure(size = (1300, 720))
Label(fig[0, :],
    "Rwanda NSUM interval-NBE — posterior medians + 95 % PIs vs basic NSUM",
    fontsize = 18)

# Top row: hidden-population sizes (log y)
ax_sz = Axis(fig[1, 1:3];
    xlabel = "Hidden population",
    ylabel = "Implied population size",
    title  = "Hidden-population sizes  (median ± 95 % PI)",
    xticks = (1:cfg.K_hidden, String.(cfg.hidden_names)),
    yscale = log10,
)

method_order  = ["SBM", "Latent", "Recall", BENCHMARK_LABEL]
method_colors = Dict("SBM" => colors["SBM"], "Latent" => colors["Latent"],
                     "Recall" => colors["Recall"], BENCHMARK_LABEL => :black)
offsets       = Dict("SBM" => -0.30, "Latent" => -0.10, "Recall" => 0.10, BENCHMARK_LABEL => 0.30)

for m in method_order
    xs = Float64[]; meds = Float64[]; los = Float64[]; his = Float64[]
    for (i, name) in enumerate(cfg.hidden_names)
        if m == BENCHMARK_LABEL
            pub = get(PUBLISHED_SIZES, String(name), nothing)
            isnothing(pub) && continue
            push!(xs, i + offsets[m])
            push!(meds, Float64(pub.point))
            push!(los,  Float64(pub.lo))
            push!(his,  Float64(pub.hi))
        else
            v = fetch(summaries[m], "N_$name")
            push!(xs, i + offsets[m])
            push!(meds, v.med); push!(los, v.lo); push!(his, v.hi)
        end
    end
    isempty(xs) && continue
    scatter!(ax_sz, xs, meds; color = method_colors[m], markersize = 12)
    rangebars!(ax_sz, xs, los, his; color = method_colors[m], linewidth = 2)
end

# Bottom row: μ_d, σ_d (no published anchors — Killworth dashed line)
ax_mu = Axis(fig[2, 1]; xlabel = "Model", ylabel = "μ_d", title = "Mean log-degree μ_d",
             xticks = (1:length(models), models))
ax_sg = Axis(fig[2, 2]; xlabel = "Model", ylabel = "σ_d", title = "Log-degree sd σ_d",
             xticks = (1:length(models), models))

for (i, m) in enumerate(models)
    mu = fetch(summaries[m], "mu_d")
    sg = fetch(summaries[m], "sigma_d")
    scatter!(ax_mu, [i], [mu.med]; color = colors[m], markersize = 14)
    rangebars!(ax_mu, [i], [mu.lo], [mu.hi]; color = colors[m], linewidth = 2)
    scatter!(ax_sg, [i], [sg.med]; color = colors[m], markersize = 14)
    rangebars!(ax_sg, [i], [sg.lo], [sg.hi]; color = colors[m], linewidth = 2)
end
hlines!(ax_mu, [cfg.μ_d_kw]; color = :grey, linestyle = :dash, linewidth = 1.5)
hlines!(ax_sg, [cfg.σ_d_kw]; color = :grey, linestyle = :dash, linewidth = 1.5)

# Prevalences panel
ax_pv = Axis(fig[2, 3];
    xlabel = "Hidden population", ylabel = "Prevalence",
    title  = "Hidden-population prevalences",
    xticks = (1:cfg.K_hidden, String.(cfg.hidden_names)),
    yscale = log10,
)
for m in method_order
    xs = Float64[]; meds = Float64[]; los = Float64[]; his = Float64[]
    for (i, name) in enumerate(cfg.hidden_names)
        if m == BENCHMARK_LABEL
            pub = get(PUBLISHED_SIZES, String(name), nothing)
            isnothing(pub) && continue
            push!(xs, i + offsets[m])
            push!(meds, Float64(pub.point) / cfg.total_population)
            push!(los,  Float64(pub.lo)    / cfg.total_population)
            push!(his,  Float64(pub.hi)    / cfg.total_population)
        else
            v = fetch(summaries[m], String(name))
            push!(xs, i + offsets[m])
            push!(meds, v.med); push!(los, v.lo); push!(his, v.hi)
        end
    end
    isempty(xs) && continue
    scatter!(ax_pv, xs, meds; color = method_colors[m], markersize = 10)
    rangebars!(ax_pv, xs, los, his; color = method_colors[m], linewidth = 2)
end

path = "output/plots/rwanda_intnbe_comparison.png"
save(path, fig; px_per_unit = 2)
println("\nSaved:")
println("  output/rwanda/intnbe_comparison_table.csv")
println("  output/rwanda/intnbe_comparison_table.tex")
println("  $path")
