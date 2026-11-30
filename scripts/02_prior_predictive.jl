# P2 prior predictive checks: does each simulator, under its default nuisance
# priors and `esphs_sim_prior()`, produce ESPHS-like data at the ESPHS design?
#
#   julia --project=. -t 8 scripts/02_prior_predictive.jl
#   NSIM=200 julia ...        (quicker)
#
# Outputs, in results/prior_predictive/:
#   draws.csv            one row per (model, prior draw): θ and the G1 signature statistics
#   summary.csv          per model × statistic: prior predictive quantiles, the ESPHS value and its percentile
#   prior_predictive.png small multiples: prior predictive 2.5–97.5% / 25–75% / median per model vs ESPHS
#   summary.md           the coverage table and the statistics no model reproduces
# Every CSV has a .meta.toml sidecar.

using NeuralNSUM, Random, Statistics, DataFrames, Printf
using CairoMakie

const SEED = 20261201
const NSIM = parse(Int, get(ENV, "NSIM", "1000"))
const OUT  = joinpath(@__DIR__, "..", "results", "prior_predictive")
mkpath(OUT)

data, _ = load_esphs()
design = data.design
prior = esphs_sim_prior(K_hidden(design))
name_items = ["nsengimana", "murekatete", "twahirwa", "mukandekezi", "nsabimana", "mukamana",
              "ndayambaje", "nyiraneza", "bizimana", "nyirahabimana", "ndagijimana", "mukandayisenga"]
is_name = [n in name_items for n in design.known_names]

models = [StandardNSUM(), SBMNSUM(), ClusteredNSUM(), ClusteredNSUM(community = :latent),
          RecallSubsetNSUM(), SeqRecallNSUM()]
ladder = Dict("standard_binomial" => "both", "sbm" => "community", "clustered_blocks" => "community",
              "clustered_latent" => "community", "recall_subset" => "response", "seqrecall" => "response")

"G1 signature statistics plus two marginal summaries of the known block."
function stats(d::ARDData)
    s = signature_statistics(d; is_name)
    Yk = known_block(d)
    merge(s, (known_zero_rate = mean(Yk .== 0),
              mean_log1p_total = mean(log1p.(vec(sum(Yk; dims = 2))))))
end

obs = stats(data)
statnames = collect(keys(obs))
cfg = Dict(:nsim => NSIM, :prior => "esphs_sim_prior()", :design => "esphs_design()",
           :models => join(model_name.(models), ","), :missing => "drop", :topcode => "none")

# ---- simulate --------------------------------------------------------------
rows = Vector{Any}(undef, length(models) * NSIM)
for (mi, m) in enumerate(models)
    t = @elapsed Threads.@threads for j in 1:NSIM
        rng = Xoshiro(SEED + 1_000_000 * mi + j)
        θ = sample_theta(prior, rng)
        λ = expected_hidden_counts(θ, design)
        s = stats(simulate_data(m, θ, design; rng))
        rows[(mi - 1) * NSIM + j] = merge((model = model_name(m), draw = j, μ_d = θ[1], σ_d = θ[2],
                                           min_expected_hidden_count = minimum(λ)), s)
    end
    @printf "%-18s %5d draws in %.1f s\n" model_name(m) NSIM t
end
draws = DataFrame(rows)
write_results(joinpath(OUT, "draws.csv"), draws; seed = SEED, config = cfg)

# ---- summarise -------------------------------------------------------------
summ = DataFrame(map(Iterators.product(model_name.(models), statnames)) do (mn, s)
    v = filter(isfinite, draws[draws.model .== mn, s])
    o = obs[s]
    pct = (sum(v .< o) + 0.5sum(v .== o)) / length(v)
    (model = mn, ladder = ladder[mn], statistic = String(s), observed = o,
     q025 = quantile(v, 0.025), q25 = quantile(v, 0.25), q50 = median(v),
     q75 = quantile(v, 0.75), q975 = quantile(v, 0.975), percentile = pct,
     covered_95 = quantile(v, 0.025) <= o <= quantile(v, 0.975), n_finite = length(v))
end |> vec)
write_results(joinpath(OUT, "summary.csv"), summ; seed = SEED, config = cfg)

# ---- figure ------------------------------------------------------------------
const BLUE, ORANGE, GRAY, INK, INK2 = colorant"#257de0", colorant"#f47230", colorant"#9c9c9c", colorant"#191919", colorant"#666666"
set_theme!(Theme(fontsize = 12, textcolor = INK,
                 Axis = (ygridvisible = false, xgridcolor = (:black, 0.06), topspinevisible = false,
                         rightspinevisible = false, xticklabelcolor = INK2, yticklabelcolor = INK2,
                         spinewidth = 0.8, titlealign = :left, titlesize = 13)))
labels = Dict(:icc_pooled => "Residual ICC", :sd_offdiag_cor => "SD of residual correlations",
              :eig2_share => "2nd residual eigenvalue", :concavity_slope => "Concavity slope",
              :heap_share5_10plus => "Share ≥10 on multiples of 5", :heap_index => "Heaping index (log)",
              :mean_dispersion => "Mean overdispersion (log)", :pos_slope_mean_resid => "Position slope: residual",
              :pos_slope_excess_zero => "Position slope: excess zeros", :known_zero_rate => "Zero rate, known items",
              :mean_log1p_total => "Mean log(1 + row total)", :eig3_share => "3rd residual eigenvalue")
logscale = Set([:heap_index, :mean_dispersion])
show_stats = [:icc_pooled, :sd_offdiag_cor, :eig2_share, :concavity_slope, :heap_share5_10plus, :heap_index,
              :mean_dispersion, :pos_slope_mean_resid, :pos_slope_excess_zero, :known_zero_rate,
              :mean_log1p_total, :eig3_share]
mnames = model_name.(models)
M = length(mnames)
fig = Figure(size = (1500, 900))
Label(fig[0, 1:4], "Prior predictive (2.5–97.5%, 25–75%, median; $NSIM draws per model) vs ESPHS (orange line). Rows: simulators.",
      halign = :left, color = INK2, fontsize = 12)
for (j, s) in enumerate(show_stats)
    r, c = fldmod1(j, 4)
    tr = s in logscale ? log10 : identity
    ax = Axis(fig[r, c], title = labels[s], yticks = (1:M, mnames), yreversed = true,
              yticklabelsvisible = c == 1, yticklabelsize = 11,
              xlabel = s in logscale ? "log10" : "")
    for (i, mn) in enumerate(mnames)
        row = summ[(summ.model .== mn) .& (summ.statistic .== String(s)), :][1, :]
        lines!(ax, tr.([row.q025, row.q975]), [i, i], color = (BLUE, 0.45), linewidth = 2)
        lines!(ax, tr.([row.q25, row.q75]), [i, i], color = BLUE, linewidth = 6)
        scatter!(ax, [tr(row.q50)], [i], color = :white, strokecolor = BLUE, strokewidth = 2, markersize = 9)
    end
    vlines!(ax, tr(obs[s]), color = ORANGE, linewidth = 2)
    ylims!(ax, M + 0.6, 0.4)
end
save(joinpath(OUT, "prior_predictive.png"), fig; px_per_unit = 1.5)

# ---- report ----------------------------------------------------------------
fmt(x) = abs(x) >= 100 ? @sprintf("%.0f", x) : abs(x) >= 1 ? @sprintf("%.2f", x) : @sprintf("%.3f", x)
open(joinpath(OUT, "summary.md"), "w") do io
    println(io, "# Prior predictive checks at the ESPHS design (P2)\n")
    println(io, "Generated by `scripts/02_prior_predictive.jl`, commit `$(git_commit())`, seed $SEED, $NSIM draws per model.")
    println(io, "Design: `esphs_design()` (n = $(design.n), $(nclusters(design)) clusters, questionnaire order with the 29-item gap before the hidden block). Prior: `esphs_sim_prior()`, with each simulator's default nuisance priors.\n")
    println(io, "Each cell gives the 95% prior predictive interval. **Bold** means ESPHS falls outside it.\n")
    println(io, "| statistic | ESPHS | " * join(mnames, " | ") * " |")
    println(io, "|---|---|" * repeat("---|", M))
    for s in show_stats
        cells = map(mnames) do mn
            row = summ[(summ.model .== mn) .& (summ.statistic .== String(s)), :][1, :]
            txt = "[" * fmt(row.q025) * ", " * fmt(row.q975) * "]"
            row.covered_95 ? txt : "**" * txt * "**"
        end
        println(io, "| $(labels[s]) | $(fmt(obs[s])) | " * join(cells, " | ") * " |")
    end
    println(io)
    nocover = [s for s in show_stats if !any(summ.covered_95[summ.statistic .== String(s)])]
    println(io, "No simulator covers: " * (isempty(nocover) ? "none." : join([labels[s] for s in nocover], "; ") * "."))
    lowλ = mean(draws.min_expected_hidden_count[draws.model .== mnames[1]] .< 5)
    @printf io "\nDetection limit: %.1f%% of prior draws have some hidden population with an expected total count n E[d] p_k below 5.\n" 100lowλ
end
println(read(joinpath(OUT, "summary.md"), String))
