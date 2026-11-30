# Gate G1: the ESPHS signature checks on the known-population block.
#
#   julia --project=. -t 8 scripts/01_esphs_signatures.jl
#
# Outputs, in results/signatures/:
#   cluster_icc.csv          per-population residual ICC + permutation nulls
#   signature_tests.csv      observed scalar statistics vs the Poisson and NegBin plug-in nulls
#   items.csv                per-item position / zero / heaping / dispersion statistics
#   residual_correlation.csv K′ × K′ residual correlation matrix
#   heaping_hist.csv         response histogram (observed vs null mean)
#   other_items.csv          zero and heaping rates for the hidden and non-known items
#   signatures.png           six-panel figure
#   summary.md               human-readable report with the G1 verdicts
# Each CSV has a .meta.toml sidecar (commit, seed, config).

using NeuralNSUM, Random, Statistics, DataFrames, CSV, Printf, LinearAlgebra
using CairoMakie

const SEED  = 20261130
const NPERM = parse(Int, get(ENV, "NPERM", "1999"))
const NBOOT = parse(Int, get(ENV, "NBOOT", "1999"))
const NSIM  = parse(Int, get(ENV, "NSIM", "500"))
const OUT   = joinpath(@__DIR__, "..", "results", "signatures")
mkpath(OUT)
cfg = Dict(:nperm => NPERM, :nboot => NBOOT, :nsim => NSIM, :missing => "drop", :topcode => "none",
           :weights => "unweighted")
rng = Xoshiro(SEED)

data, survey = load_esphs()                    # no top-coding: heaping needs the raw values
d = data.design
Kk = K_known(d)
name_items = ["nsengimana", "murekatete", "twahirwa", "mukandekezi", "nsabimana", "mukamana",
              "ndayambaje", "nyiraneza", "bizimana", "nyirahabimana", "ndagijimana", "mukandayisenga"]
is_name = [n in name_items for n in d.known_names]
println("ESPHS: n = $(d.n), clusters = $(nclusters(d)), K′ = $Kk, K = $(K_hidden(d))")

# ---- 1. cluster ICC --------------------------------------------------------
println("Cluster ICC ($NPERM permutations)…")
icc = cluster_icc(data; nperm = NPERM, rng)
write_results(joinpath(OUT, "cluster_icc.csv"), icc; seed = SEED, config = cfg)

# ---- 2. scalar statistics vs plug-in nulls ---------------------------------
obs = signature_statistics(data; is_name)
println("Parametric nulls ($NSIM replicates each)…")
nulls = Dict(k => null_signatures(data, fit_null_model(data; kind = k); nsim = NSIM, rng, is_name)
             for k in (:poisson, :negbin))
conc = concavity(data; nboot = NBOOT, rng)

rows = NamedTuple[]
for s in keys(obs)
    o = obs[s]
    r = (statistic = String(s), observed = o)
    for k in (:poisson, :negbin)
        v = filter(isfinite, nulls[k][!, s])
        p = isempty(v) ? NaN : min(1.0, 2 * min((1 + sum(v .>= o)) / (length(v) + 1), (1 + sum(v .<= o)) / (length(v) + 1)))
        r = merge(r, NamedTuple{Tuple(Symbol.(String(k) .* ["_mean", "_q025", "_q975", "_p"]))}(
            (mean(v), quantile(v, 0.025), quantile(v, 0.975), p)))
    end
    push!(rows, r)
end
tests = DataFrame(rows)
write_results(joinpath(OUT, "signature_tests.csv"), tests; seed = SEED, config = cfg)

# ---- 3. per-item tables ----------------------------------------------------
items, posfits = position_effects(data; is_name)
items.p_known = d.p_known
items.mean_report = vec(mean(known_block(data); dims = 1))
items.concavity_resid = conc.resid
items.icc = icc.icc[1:Kk]
items.icc_p_within_region = icc.p_within_region[1:Kk]
write_results(joinpath(OUT, "items.csv"), items; seed = SEED, config = cfg)

C = residual_correlation(data)
write_results(joinpath(OUT, "residual_correlation.csv"),
              DataFrame(C, Symbol.(d.known_names)); seed = SEED, config = cfg)

hp = heaping_profile(data)
null_hist = mean(reduce(hcat, [heaping_profile(NeuralNSUM._simulate_null(rng, fit_null_model(data; kind = :negbin), d)[:, 1:Kk]).hist
                                for _ in 1:100]); dims = 2) |> vec
write_results(joinpath(OUT, "heaping_hist.csv"),
              DataFrame(value = 0:(length(hp.hist) - 1), observed = hp.hist, negbin_null_mean = null_hist);
              seed = SEED, config = cfg)

# hidden and non-known ARD items, for context (no residuals: sizes unknown)
other = vcat(NeuralNSUM.ESPHS_OTHER_ITEMS, ESPHS_HIDDEN)
other_df = DataFrame(map(other) do c
    v = coalesce.(survey[!, c], 0)
    w = v[v .>= 5]
    (item = c, qnum = NeuralNSUM.ESPHS_QNUM[c], mean = mean(v), zero_rate = mean(v .== 0),
     heap5_share_ge5 = isempty(w) ? NaN : mean(w .% 5 .== 0), n_ge5 = length(w))
end)
write_results(joinpath(OUT, "other_items.csv"), other_df; seed = SEED, config = cfg)

# ---- 4. figure -------------------------------------------------------------
const BLUE, ORANGE, GRAY, INK, INK2 = colorant"#257de0", colorant"#f47230", colorant"#9c9c9c", colorant"#191919", colorant"#666666"
set_theme!(Theme(fontsize = 13, textcolor = INK,
                 Axis = (xgridvisible = false, ygridcolor = (:black, 0.06), topspinevisible = false,
                         rightspinevisible = false, xticklabelcolor = INK2, yticklabelcolor = INK2,
                         spinewidth = 0.8, titlealign = :left, titlesize = 14)))
fig = Figure(size = (1500, 900))

# (a) residual ICC per known population
ord = sortperm(items.icc)
ax = Axis(fig[1, 1], title = "a  Within-cluster residual ICC",
          yticks = (1:Kk, items.item[ord]), xlabel = "ICC", yticklabelsize = 10)
band = icc.null_q95_region[1:Kk][ord]
barplot!(ax, 1:Kk, band, direction = :x, color = (GRAY, 0.35), label = "95% within-region permutation")
scatter!(ax, items.icc[ord], 1:Kk, color = BLUE, markersize = 9, strokecolor = :white, strokewidth = 1.5,
         label = "observed")
vlines!(ax, 0, color = INK2, linewidth = 0.8)
axislegend(ax, position = :rb, framevisible = false, labelsize = 10)

# (b) residual correlation heatmap ordered by leading eigenvectors
E = eigen(Symmetric(C))
o2 = sortperm(atan.(E.vectors[:, end - 1], E.vectors[:, end]))
ax = Axis(fig[1, 2], title = "b  Residual correlation across known populations",
          xticks = (1:Kk, d.known_names[o2]), yticks = (1:Kk, d.known_names[o2]),
          xticklabelrotation = π / 2, xticklabelsize = 8, yticklabelsize = 8, aspect = 1)
lim = maximum(abs, C - I)
hm = heatmap!(ax, C[o2, o2], colormap = cgrad([colorant"#1757ac", colorant"#efefef", colorant"#c4501a"]),
              colorrange = (-lim, lim))
Colorbar(fig[1, 3], hm, width = 10, ticklabelsize = 10)

# (c) eigenvalue scree vs nulls
evs = residual_eigen(C)
nev(k) = reduce(hcat, [residual_eigen(residual_correlation(ARDData(NeuralNSUM._simulate_null(rng, fit_null_model(data; kind = k), d), d)))
                       for _ in 1:100])
ax = Axis(fig[1, 4], title = "c  Residual eigenvalues (share of trace)", xlabel = "component", ylabel = "share")
for (k, col, lab) in ((:poisson, GRAY, "Poisson null 95%"), (:negbin, ORANGE, "NegBin null 95%"))
    N = nev(k)
    band!(ax, 1:Kk, [quantile(N[j, :], 0.025) for j in 1:Kk], [quantile(N[j, :], 0.975) for j in 1:Kk],
          color = (col, 0.3), label = lab)
end
scatterlines!(ax, 1:Kk, evs, color = BLUE, linewidth = 2, markersize = 8, label = "observed")
axislegend(ax, position = :rt, framevisible = false, labelsize = 10)

# (d) concavity
ax = Axis(fig[2, 1], title = @sprintf("d  Reports vs size: slope %.2f (95%% CI %.2f–%.2f)", conc.slope, conc.ci_lo, conc.ci_hi),
          xlabel = "log known prevalence", ylabel = "log mean report")
x = log.(d.p_known); y = log.(items.mean_report)
xs = range(extrema(x)...; length = 50)
lines!(ax, xs, conc.intercept .+ conc.slope .* xs, color = BLUE, linewidth = 2, label = "fitted")
lines!(ax, xs, mean(y) .+ (xs .- mean(x)), color = INK2, linestyle = :dash, linewidth = 1.2, label = "slope 1 (NSUM)")
scatter!(ax, x, y, color = [n ? ORANGE : BLUE for n in is_name], markersize = 9, strokecolor = :white, strokewidth = 1.5)
axislegend(ax, position = :lt, framevisible = false, labelsize = 10)
text!(ax, 0.98, 0.04, text = "orange = first names", space = :relative, align = (:right, :bottom), fontsize = 10, color = INK2)

# (e) heaping histogram (values ≥ 5)
ax = Axis(fig[2, 2:3], title = "e  Known-population responses ≥ 5 (log scale)", xlabel = "reported count",
          ylabel = "responses", yscale = log10)
vals = 5:60
obsv = hp.hist[vals .+ 1]
barplot!(ax, collect(vals), max.(obsv, 0.8), color = [v % 5 == 0 ? BLUE : (BLUE, 0.35) for v in vals],
         gap = 0.15, fillto = 0.8)
lines!(ax, collect(vals), max.(null_hist[vals .+ 1], 0.8), color = ORANGE, linewidth = 2, label = "NegBin null mean")
axislegend(ax, position = :rt, framevisible = false, labelsize = 10)

# (f) position effects
ax = Axis(fig[2, 4], title = "f  Excess zeros by questionnaire position", xlabel = "position (q201 = 1)",
          ylabel = "observed − expected zero rate")
hlines!(ax, 0, color = INK2, linewidth = 0.8)
scatter!(ax, items.position, items.excess_zero, color = [n ? ORANGE : BLUE for n in is_name], markersize = 9,
         strokecolor = :white, strokewidth = 1.5)
save(joinpath(OUT, "signatures.png"), fig, px_per_unit = 2)

# ---- 5. summary.md ---------------------------------------------------------
fmt(x) = isnan(x) ? "–" : @sprintf("%.3f", x)
row(s) = tests[tests.statistic .== s, :][1, :]
pooled = icc[icc.item .== "pooled_mean", :][1, :]
logdeg = icc[icc.item .== "log_degree", :][1, :]
sig(p) = p < 0.05

open(joinpath(OUT, "summary.md"), "w") do io
    println(io, "# ESPHS signature checks (gate G1)\n")
    println(io, "Generated by `scripts/01_esphs_signatures.jl`, commit `$(git_commit())`, seed $SEED.")
    println(io, "Data: n = $(d.n) respondents (one dropped for a missing `muslim` value), $(nclusters(d)) clusters, ",
            "$(Kk) known populations. All statistics are unweighted and use only the known-population block.\n")
    println(io, "Nulls: **Poisson** has y_ik ~ Poisson(d̂_i p_k). **NegBin** has the same mean with per-population ",
            "overdispersion ω_k. Both are conditionally independent given degree, with no clustering, heaping or ",
            "position effects. Two-sided Monte Carlo p-values come from $NSIM replicates; the ICC p-values come from ",
            "$NPERM cluster-label permutations.\n")
    println(io, "## Scalar statistics\n")
    println(io, "| statistic | observed | Poisson null 95% | p | NegBin null 95% | p |")
    println(io, "|---|---|---|---|---|---|")
    for r in eachrow(tests)
        println(io, "| $(r.statistic) | $(fmt(r.observed)) | [$(fmt(r.poisson_q025)), $(fmt(r.poisson_q975))] | $(fmt(r.poisson_p)) | ",
                "[$(fmt(r.negbin_q025)), $(fmt(r.negbin_q975))] | $(fmt(r.negbin_p)) |")
    end
    println(io, "\nConcavity slope: $(fmt(conc.slope)), cluster-bootstrap 95% CI [$(fmt(conc.ci_lo)), $(fmt(conc.ci_hi))]. ",
            "Standard NSUM implies 1.\n")
    println(io, "## Cluster ICC\n")
    println(io, "Pooled residual ICC $(fmt(pooled.icc)). Permutation p = $(fmt(pooled.p_global)) (global), ",
            "$(fmt(pooled.p_within_region)) (within region). ",
            "$(sum(icc.p_within_region[1:Kk] .< 0.05)) of $Kk populations have a within-region p < 0.05.")
    println(io, "ICC of log Killworth degree: $(fmt(logdeg.icc)), p = $(fmt(logdeg.p_within_region)) within region.\n")
    println(io, "## Context: the hidden and non-known items\n")
    println(io, "| item | q | mean | zero rate | share of responses ≥ 5 at multiples of 5 |\n|---|---|---|---|---|")
    for r in eachrow(other_df)
        println(io, "| $(r.item) | $(r.qnum) | $(fmt(r.mean)) | $(fmt(r.zero_rate)) | $(fmt(r.heap5_share_ge5)) (n=$(r.n_ge5)) |")
    end
    println(io, "\n## G1 verdicts (automatic. Check them against the figure before acting.)\n")
    cl = sig(pooled.p_within_region)
    println(io, "- **Clustered-community model:** ", cl ?
        "residuals cluster within enumeration areas beyond region. Keep the model and set the λ / S̄ priors to bracket the observed ICC. " *
        "Caveat: shared local networks are not the only explanation. In a household survey, interviewer effects (one interviewer team per " *
        "cluster) and cluster-level differences in which known populations are present would also produce this ICC, so the clustered " *
        "simulator should be able to represent cluster-level response style as well as shared alters." :
        "no residual clustering beyond region was detected. Keep the model only as a simulation stress test and label it so.")
    e2 = row("eig2_share"); e3 = row("eig3_share"); sdc = row("sd_offdiag_cor")
    beyond = [r.observed > r.negbin_q975 for r in (e2, e3, sdc)]
    println(io, "- **Block structure among known populations:** ", any(beyond) ?
        "the 2nd/3rd residual eigenvalues ($(fmt(e2.observed)), $(fmt(e3.observed))) and/or the spread of the pairwise " *
        "correlations ($(fmt(sdc.observed))) exceed the NegBin null. Give the known populations block structure (ω_known). " *
        "The leading eigenvalue is not used: with the +½ offsets it partly tracks degree, and the null reproduces that." :
        "the residual eigen-structure beyond the first component is consistent with the overdispersed null. Make ω_known diffuse.")
    println(io, "- **Size-dependent reporting (κ):** ", conc.ci_hi < 1 ?
        "the concavity slope is below 1, the Killworth (2003) pattern. Keep κ > 0." :
        (conc.ci_lo > 1 ? "the slope is above 1, which is unexpected. Check the known-population sizes." : "the slope is consistent with 1. Set κ = 0."))
    h = row("heap_index")
    println(io, "- **Heaping:** ", sig(h.negbin_p) && h.observed > h.negbin_q975 ?
        "there is excess mass at multiples of 5 and 10 relative to the null. Keep the heaping operator; the observed shares set h₅ and h₁₀." :
        "no heaping beyond the null. Drop the heaping operator.")
    tz = posfits.slope_excess_zero / posfits.slope_excess_zero_se
    tr = posfits.slope_mean_resid / posfits.slope_mean_resid_se
    println(io, "- **Fatigue (γ):** item-level slopes within item type: excess zeros $(fmt(posfits.slope_excess_zero)) ",
            "(SE $(fmt(posfits.slope_excess_zero_se)), t = $(fmt(tz))); mean residual $(fmt(posfits.slope_mean_resid)) ",
            "(SE $(fmt(posfits.slope_mean_resid_se)), t = $(fmt(tr))); df = $(posfits.df). ",
            (abs(tz) > 2.1 || abs(tr) > 2.1) ?
            "There is a position trend at the item level. Keep γ, but it is identified only from items 1–25, while the hidden items are asked last (q402–405), so p_k is sensitive to extrapolating γ." :
            "Item-to-item heterogeneity swamps any position trend. The parametric-null p-values in the table are anti-conservative here, because the nulls have no item heterogeneity. Set γ = 0 in the main specification, use γ only in a sensitivity run, and note that the hidden items are asked last (q402–405).")
    od = row("mean_dispersion")
    println(io, "- **Overdispersion:** mean ω = $(fmt(od.observed)) (Poisson null 95% up to $(fmt(od.poisson_q975))). ",
            "Overdispersion beyond the degree is ", od.observed > od.poisson_q975 ? "present. Every simulator needs a barrier or overdispersion component." : "absent.")
    println(io, "\nCaveats: position is confounded with item type (positions 14–25 are all first names); the plug-in nulls condition on d̂, ",
            "which carries Poisson noise; and the published known-population sizes are themselves measured with error, which can ",
            "tilt the concavity slope.")
end
println("Done → $OUT")
