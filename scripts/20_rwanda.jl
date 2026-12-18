# Apply trained ensembles to the ESPHS data (P6): a structural sensitivity analysis
# across the simulator ladders, with an out-of-distribution (OOD) check and the
# basic NSUM benchmark.
#
#   julia --project=. -t 16 scripts/20_rwanda.jl [config ...]
#   RWANDA_OUT=results/rwanda_decomposition julia ... scripts/20_rwanda.jl <configs>   (other output dir)
#   (default: standard_esphs_K4x sbm_esphs clustered_esphs seqrecall_esphs seqrecall_vis_esphs
#    seqrecall_latent_esphs seqrecall_latent_vis_esphs;
#    configs without trained members are skipped)
#
# For each config, on the public ESPHS file (n = 2405, no top-coding, unweighted, as in training):
#   - NBE ensemble quantiles for θ = (μ_d, σ_d, log p_k), and hidden sizes N_k = p_k × 10M
#   - NPE draws, labelled with the config's G2 verdict (from results/assess/<config>/summary.md)
#   - OOD: ESPHS's position in the learned summary space of each member, as a percentile of
#     prior-predictive data sets (ood_reference/ood_percentile); flagged if > 0.99. Also the
#     expert summaries whose prior-predictive two-sided p-value is < 0.01.
# Benchmarks: basic NSUM (R, weighted, top-coded at 30: results/rwanda/basic_nsum_estimates.csv),
# the Julia Killworth estimate (weighted, no top-coding), and the likelihood baselines fitted by
# scripts/22_baselines_esphs.jl (results/rwanda/baselines.csv), if present.
#
# Outputs: results/rwanda/{neural_estimates,ood,ood_expert}.csv, forest.png, summary.md, or the
# same files under $RWANDA_OUT (relative to the repository root) if it is set, so that the
# decomposition and sensitivity runs do not overwrite the main results. Each config is applied
# to the ESPHS responses that match its design (experiment_data): the public file, or the DHS
# microdata of its version for the *_dhs_* configs (data/DHS must be present).

using NeuralNSUM, Random, Statistics, DataFrames, CSV, Printf
using CUDA
using CairoMakie

const USE_GPU = get(ENV, "USE_GPU", "1") == "1" && CUDA.functional()
USE_GPU && use_cuda!()   # Flux.gpu is a no-op without this (see use_cuda!)
const N_REF = parse(Int, get(ENV, "N_REF", "1000"))
const NPE_DRAWS = 4000
root = normpath(joinpath(@__DIR__, ".."))
OUT = joinpath(root, get(ENV, "RWANDA_OUT", joinpath("results", "rwanda")))
mkpath(OUT)
configs = isempty(ARGS) ? ["standard_esphs_K4x", "sbm_esphs", "clustered_esphs", "seqrecall_esphs", "seqrecall_vis_esphs",
                            "seqrecall_latent_esphs", "seqrecall_latent_vis_esphs"] : ARGS

data, _ = load_esphs()
batch = ard_batch(data)
Npop = data.design.total_population
hidden = data.design.hidden_names
probs = Float64.(DEFAULT_PROBS)

"G2 verdict for the NPE of a config, read from its assessment summary."
function npe_verdict(c)
    f = joinpath(root, "results", "assess", c, "summary.md")
    isfile(f) || return "unassessed"
    l = filter(x -> startswith(x, "- **NPE**"), readlines(f))
    isempty(l) ? "unassessed" : occursin("PASS", l[1]) ? "passed G2" : "failed G2"
end

est_rows = NamedTuple[]; ood_rows = NamedTuple[]; oodx_rows = NamedTuple[]
done = String[]
for c in configs
    ex = load_experiment(c)
    if !isdir(model_dir(c))
        println("skipping $c (no trained members)"); continue
    end
    cdata = experiment_data(ex)          # the public file, or the DHS microdata for *_dhs_* designs
    if ex.design.n != cdata.design.n || ex.design.cluster != cdata.design.cluster || ex.design.p_known != cdata.design.p_known ||
       ex.design.hidden_names != hidden
        println("skipping $c (its design does not match its ESPHS data, or has other hidden populations)"); continue
    end
    cbatch = ard_batch(cdata)
    nbes, npes = load_members(ex)
    names = parameter_names(ex.prior, ex.design)
    d = length(names)
    println("$c: $(length(nbes)) NBE / $(length(npes)) NPE members")
    # NBE
    Q = posterior_quantiles_batch(nbes, cbatch, ex.prior; use_gpu = USE_GPU)[:, :, 1]
    function addrow(est, r, q)    # q: quantiles at probs
        isz = r > 2
        tr(x) = isz ? exp(x) * Npop : x
        push!(est_rows, (config = c, model = model_name(ex.model), estimator = est, parameter = names[r],
                         scale = isz ? "size" : "theta",
                         median = tr(q[5]), q025 = tr(q[1]), q05 = tr(q[2]), q25 = tr(q[4]), q75 = tr(q[6]),
                         q95 = tr(q[8]), q975 = tr(q[9]),
                         theta_median = q[5], theta_q025 = q[1], theta_q975 = q[9]))
    end
    for r in 1:d
        addrow("NBE", r, Q[r, :])
    end
    # NPE
    if !isempty(npes)
        dr = posterior_draws(npes, cbatch, ex.prior, NPE_DRAWS; use_gpu = USE_GPU)[1]
        verdict = npe_verdict(c)
        for r in 1:d
            addrow("NPE ($verdict)", r, quantile(dr[r, :], probs))
        end
    end
    # OOD in each member's learned summary space
    a = ex.cfg["assess"]
    _, Yref = simulate_test_set(ex.model, ex.design, ex.prior; N = N_REF, seed = a["seed"] + 1)
    refbatch = ard_batch(Yref, ExpertConfig(ex.design))
    for (m, e) in enumerate(nbes)
        ref = ood_reference(summary_features(e, refbatch; use_gpu = USE_GPU))
        pct = ood_percentile(ref, vec(summary_features(e, cbatch; use_gpu = USE_GPU)))
        push!(ood_rows, (config = c, member = m, percentile = pct, flagged = pct > 0.99))
    end
    # expert summaries: two-sided prior-predictive p-values
    enames = expert_names(ExpertConfig(ex.design))
    for (k, nm) in enumerate(enames)
        v = refbatch.S[k, :]; o = cbatch.S[k, 1]
        p = min(1.0, 2 * min((1 + sum(v .>= o)) / (length(v) + 1), (1 + sum(v .<= o)) / (length(v) + 1)))
        push!(oodx_rows, (config = c, summary = nm, observed = o, ref_q025 = quantile(v, 0.025),
                          ref_q975 = quantile(v, 0.975), p = p))
    end
    push!(done, c)
end
isempty(done) && error("no trained ESPHS-design configs found among: $(join(configs, ", "))")
est = DataFrame(est_rows); ood = DataFrame(ood_rows); oodx = DataFrame(oodx_rows)
write_results(joinpath(OUT, "neural_estimates.csv"), est)
write_results(joinpath(OUT, "ood.csv"), ood)
write_results(joinpath(OUT, "ood_expert.csv"), oodx)

# ---- benchmarks ----------------------------------------------------------------------
bench = NamedTuple[]
bf = joinpath(OUT, "basic_nsum_estimates.csv")
if isfile(bf)
    b = CSV.read(bf, DataFrame)
    for r in eachrow(b)
        push!(bench, (label = "basic NSUM (R, weighted, top-coded at $(Int(r.topcode)))", population = r.population,
                      median = r.point, q025 = r.ci_lo, q975 = r.ci_hi, q25 = NaN, q75 = NaN))
    end
end
blf = joinpath(OUT, "baselines.csv")              # likelihood baselines from scripts/22_baselines_esphs.jl
if isfile(blf)
    bl = CSV.read(blf, DataFrame)
    for r in eachrow(bl[bl.scale .== "size", :])
        push!(bench, (label = "HMC $(r.method)$(r.converged ? "" : " (not converged)")", population = replace(r.parameter, "log_" => ""),
                      median = r.median, q025 = r.q025, q975 = r.q975, q25 = r.q25, q75 = r.q75))
    end
end
d̂ = killworth_degrees(data)
pk = killworth_prevalence(Matrix(hidden_block(data)), d̂; weights = data.design.weights)
for (k, h) in enumerate(hidden)
    push!(bench, (label = "Killworth (Julia, weighted, no top-coding)", population = h,
                  median = pk[k] * Npop, q025 = NaN, q975 = NaN, q25 = NaN, q75 = NaN))
end
bench = DataFrame(bench)

# ---- forest plot ------------------------------------------------------------------------
const BLUE, ORANGE, GRAY, INK, INK2 = colorant"#257de0", colorant"#f47230", colorant"#9c9c9c", colorant"#191919", colorant"#666666"
set_theme!(Theme(fontsize = 12, textcolor = INK,
                 Axis = (ygridvisible = false, xgridcolor = (:black, 0.06), topspinevisible = false,
                         rightspinevisible = false, xticklabelcolor = INK2, yticklabelcolor = INK2,
                         spinewidth = 0.8, titlealign = :left, titlesize = 13)))
fig = Figure(size = (1500, 160 + 60 * (2 * length(done) + 2) ))
Label(fig[0, 1:4], "ESPHS hidden-population sizes by simulator (NBE ensemble: median, 50% and 95% credible intervals; NPE in orange where trained). Gray: likelihood baselines and basic NSUM.",
      halign = :left, color = INK2, fontsize = 12)
for (j, h) in enumerate(hidden)
    ax = Axis(fig[1, j], title = h, xscale = log10, xlabel = "size (log scale)", yreversed = true,
              yticklabelsvisible = j == 1)
    labs = String[]; y = 0
    for c in done
        for estname in unique(est.estimator[est.config .== c])
            s = est[(est.config .== c) .& (est.estimator .== estname) .& (est.parameter .== "log_" * h), :]
            nrow(s) == 0 && continue
            y += 1
            push!(labs, startswith(estname, "NBE") ? c : "  " * estname)
            col = startswith(estname, "NBE") ? BLUE : ORANGE
            r = s[1, :]
            lines!(ax, [r.q025, r.q975], [y, y], color = (col, 0.5), linewidth = 2)
            lines!(ax, [r.q25, r.q75], [y, y], color = col, linewidth = 6)
            scatter!(ax, [r.median], [y], color = :white, strokecolor = col, strokewidth = 2, markersize = 9)
        end
    end
    for lab in unique(bench.label)
        s = bench[(bench.label .== lab) .& (bench.population .== h), :]
        nrow(s) == 0 && continue
        y += 1
        push!(labs, lab)
        r = s[1, :]
        isfinite(r.q025) && lines!(ax, [r.q025, r.q975], [y, y], color = (GRAY, 0.6), linewidth = 2)
        isfinite(r.q25) && lines!(ax, [r.q25, r.q75], [y, y], color = GRAY, linewidth = 6)
        scatter!(ax, [r.median], [y], color = GRAY, marker = :diamond, markersize = 11)
    end
    ax.yticks = (1:y, labs)
    ylims!(ax, y + 0.7, 0.3)
end
save(joinpath(OUT, "forest.png"), fig; px_per_unit = 1.5)

# ---- summary --------------------------------------------------------------------------------
fmt(x) = !isfinite(x) ? "—" : x >= 1000 ? @sprintf("%.0f", x) : @sprintf("%.3f", x)
open(joinpath(OUT, "summary.md"), "w") do io
    println(io, "# ESPHS: hidden-population sizes across simulators\n")
    println(io, "Generated by `scripts/20_rwanda.jl`, commit `$(git_commit())`. Data: public ESPHS file (n = $(data.design.n), $(nclusters(data.design)) clusters), no top-coding, unweighted pooling (as in training). Sizes are p_k × $(Int(Npop)).\n")
    println(io, "## Out-of-distribution check\n")
    println(io, "| config | learned-summary percentile per member | flagged (> 0.99) | expert summaries with prior-predictive p < 0.01 |")
    println(io, "|---|---|---|---|")
    for c in done
        o = ood[ood.config .== c, :]
        x = oodx[(oodx.config .== c) .& (oodx.p .< 0.01), :summary]
        println(io, "| $c | ", join([@sprintf("%.3f", p) for p in o.percentile], ", "), " | $(sum(o.flagged))/$(nrow(o)) | ",
                isempty(x) ? "none" : join(x, ", "), " |")
    end
    println(io, "\nA flagged ESPHS means the data lie outside what that simulator generates under its prior; its estimates are then extrapolations, and should be read as such.\n")
    println(io, "## Hidden-population sizes (NBE ensemble median [95% CrI])\n")
    println(io, "| config | " * join(hidden, " | ") * " |")
    println(io, "|---|" * repeat("---|", length(hidden)))
    for c in done, estname in unique(est.estimator[est.config .== c])
        cells = map(hidden) do h
            s = est[(est.config .== c) .& (est.estimator .== estname) .& (est.parameter .== "log_" * h), :]
            nrow(s) == 0 ? "—" : "$(fmt(s.median[1])) [$(fmt(s.q025[1])), $(fmt(s.q975[1]))]"
        end
        println(io, "| $c ($estname) | " * join(cells, " | ") * " |")
    end
    for lab in unique(bench.label)
        cells = map(hidden) do h
            s = bench[(bench.label .== lab) .& (bench.population .== h), :]
            nrow(s) == 0 ? "—" : isfinite(s.q025[1]) ? "$(fmt(s.median[1])) [$(fmt(s.q025[1])), $(fmt(s.q975[1]))]" : fmt(s.median[1])
        end
        println(io, "| $lab | " * join(cells, " | ") * " |")
    end
    println(io, "\n## Degree parameters (NBE ensemble median [95% CrI])\n")
    println(io, "| config | μ_d | σ_d |")
    println(io, "|---|---|---|")
    for c in done
        s = est[(est.config .== c) .& (est.estimator .== "NBE"), :]
        g(p) = (r = s[s.parameter .== p, :][1, :]; "$(fmt(r.median)) [$(fmt(r.q025)), $(fmt(r.q975))]")
        println(io, "| $c | $(g("mu_d")) | $(g("sigma_d")) |")
    end
    println(io, "\nNPE rows carry their G2 verdict; report an NPE only if it passed. Caveats: the estimators ignore the design weights (the simulators generate exchangeable respondents); the basic NSUM benchmark is weighted and top-coded at 30.")
end
println(read(joinpath(OUT, "summary.md"), String))
