# Misspecification matrix (P5): every trained ensemble tested on data from every other
# simulator, and on its own simulator's data with a feature that no simulator includes.
#
#   julia --project=. -t 16 scripts/21_misspec.jl [config ...]
#   (default: standard_esphs_K4x sbm_esphs clustered_esphs seqrecall_esphs seqrecall_vis_esphs
#    seqrecall_latent_esphs seqrecall_latent_vis_esphs;
#    untrained configs are skipped; all configs must share the design and prior)
#   N_TEST=500 (data sets per test generator), USE_GPU=1
#
# Test generators:
#   model:<config>      data from that config's simulator (the diagonal is the well-specified case)
#   own+topcode30       the trained model's own data, top-coded at 30 (as in the networkreporting vignette)
#   own+heaping         own data with every count ≥ 5 heaped (to 5s w.p. 0.8, 10s w.p. 0.8 if ≥ 10)
#   own+transmission50  own data with hidden-population counts thinned Bin(y, 0.5): visibility the model doesn't know
# For each (trained, generator): NBE ensemble coverage at 90/95% for every parameter, the bias
# and RMSE of the median, the mean width, and the OOD flag rate (the share of test data sets
# above the 0.99 percentile of the trained model's own prior-predictive learned-summary
# distribution, member 1). A high flag rate means the misspecification would be detectable on
# real data; a low one with poor coverage is the dangerous case.
#
# Outputs: results/misspec/{matrix.csv, coverage90.png, summary.md}.

using NeuralNSUM, Random, Statistics, DataFrames, Printf
using CUDA
using CairoMakie

const USE_GPU = get(ENV, "USE_GPU", "1") == "1" && CUDA.functional()
USE_GPU && use_cuda!()   # Flux.gpu is a no-op without this (see use_cuda!)
const N_TEST = parse(Int, get(ENV, "N_TEST", "500"))
const SEED = 20261210
root = normpath(joinpath(@__DIR__, ".."))
OUT = joinpath(root, "results", "misspec")
mkpath(OUT)
configs = isempty(ARGS) ? ["standard_esphs_K4x", "sbm_esphs", "clustered_esphs", "seqrecall_esphs", "seqrecall_vis_esphs",
                            "seqrecall_latent_esphs", "seqrecall_latent_vis_esphs"] : ARGS
configs = filter(c -> isdir(model_dir(c)), configs)
length(configs) >= 1 || error("no trained configs")
exps = [load_experiment(c) for c in configs]
design, prior = exps[1].design, exps[1].prior
for e in exps
    (e.design.n == design.n && e.design.cluster == design.cluster && e.design.p_known == design.p_known) ||
        error("$(e.name) has a different design")
    parameter_bounds(e.prior) == parameter_bounds(prior) || error("$(e.name) has a different prior")
end
names = parameter_names(prior, design)
d = length(names); Kk = K_known(design)
probs = Float64.(DEFAULT_PROBS)
ec = ExpertConfig(design)
println("Misspecification matrix: $(length(configs)) trained configs, N = $N_TEST per generator, GPU = $USE_GPU")

# ---- perturbations ---------------------------------------------------------------------
heap_all(rng, Y) = map(y -> y >= 5 ? NeuralNSUM.heap(rng, Float64(y); h5 = 0.8, h10 = 0.8) : y, Y)
function perturb(kind, Y, rng)
    kind == "topcode30" && return min.(Y, 30)
    kind == "heaping" && return heap_all(rng, Y)
    if kind == "transmission50"
        Z = copy(Y)
        for k in (Kk + 1):size(Y, 2), i in axes(Y, 1)
            Z[i, k] = NeuralNSUM._rbinom(rng, Y[i, k], 0.5)
        end
        return Z
    end
    error("unknown perturbation $kind")
end
const PERTURBATIONS = ["topcode30", "heaping", "transmission50"]

# ---- test sets: one θ set shared by all generators -------------------------------------
Θ = reduce(hcat, [sample_theta(prior, Xoshiro(SEED + j)) for j in 1:N_TEST])
function gen_data(model, tag)
    Ys = Vector{Matrix{Int}}(undef, N_TEST)
    Threads.@threads for j in 1:N_TEST
        Ys[j] = simulate(model, Θ[:, j], design; rng = Xoshiro(hash((tag, j), UInt64(SEED))))
    end
    Ys
end
base = Dict(c => gen_data(e.model, c) for (c, e) in zip(configs, exps))
gens = vcat(["model:" * c for c in configs], ["own+" * p for p in PERTURBATIONS])

rows = NamedTuple[]
for (c, e) in zip(configs, exps)
    nbes, _ = load_members(e)
    # OOD reference: the trained model's own prior predictive, in member 1's learned summary space
    _, Yref = simulate_test_set(e.model, design, prior; N = 1000, seed = e.cfg["assess"]["seed"] + 1)
    ref = ood_reference(summary_features(nbes[1], ard_batch(Yref, ec); use_gpu = USE_GPU))
    for g in gens
        Ys = if startswith(g, "model:")
            base[g[7:end]]
        else
            kind = g[5:end]
            [perturb(kind, base[c][j], Xoshiro(hash((kind, c, j), UInt64(SEED)))) for j in 1:N_TEST]
        end
        b = ard_batch(Ys, ec)
        Q = posterior_quantiles_batch(nbes, b, prior; use_gpu = USE_GPU)
        flags = ood_percentile(ref, summary_features(nbes[1], b; use_gpu = USE_GPU)) .> 0.99
        cov = coverage_summary(Θ, Q, probs; names)
        for r in eachrow(cov)
            r.level in (0.9, 0.95) || continue
            push!(rows, (trained = c, generator = g, parameter = r.parameter, level = r.level,
                         coverage = r.coverage, mc_se = r.mc_se, mean_width = r.mean_width,
                         bias = r.bias, rmse = r.rmse, ood_flag_rate = mean(flags), N = N_TEST))
        end
        @printf "  trained %-20s on %-28s 90%% coverage (mean over θ) %.3f, OOD flagged %.2f\n" c g mean(cov.coverage[isapprox.(cov.level, 0.9)]) mean(flags)
    end
end
M = DataFrame(rows)
write_results(joinpath(OUT, "matrix.csv"), M)

# ---- heatmaps ----------------------------------------------------------------------------
const INK, INK2 = colorant"#191919", colorant"#666666"
set_theme!(Theme(fontsize = 12, textcolor = INK, Axis = (titlealign = :left, titlesize = 13,
                 xticklabelcolor = INK2, yticklabelcolor = INK2)))
hid = names[3:end]
cell(c, g, ps, col) = mean(M[(M.trained .== c) .& (M.generator .== g) .& in.(M.parameter, Ref(ps)) .& isapprox.(M.level, 0.9), col])
fig = Figure(size = (300 + 110 * length(gens), 260 + 70 * length(configs) * 2))
panels = [("90% coverage, hidden log p_k (mean over k); nominal 0.90", hid, :coverage, true),
          ("90% coverage, μ_d and σ_d (mean)", names[1:2], :coverage, true),
          ("OOD flag rate (share of test data sets flagged)", names, :ood_flag_rate, false)]
for (pi, (title, ps, col, diverging)) in enumerate(panels)
    Z = [cell(c, g, ps, col) for c in configs, g in gens]
    ax = Axis(fig[pi, 1], title = title, xticks = (1:length(gens), gens), yticks = (1:length(configs), "trained: " .* configs),
              xticklabelrotation = π / 6, yreversed = true)
    if diverging
        # diverging around the nominal 0.9: warm = under-coverage (anti-conservative), cool = over-coverage
        cm = cgrad([colorant"#c4501a", colorant"#efefef", colorant"#1757ac"], [0.0, 0.9 / 1.0, 1.0])
        hm = heatmap!(ax, permutedims(Z), colormap = cm, colorrange = (0.0, 1.0))
    else
        hm = heatmap!(ax, permutedims(Z), colormap = cgrad([colorant"#efefef", colorant"#257de0"]), colorrange = (0.0, 1.0))
    end
    for i in axes(Z, 1), j in axes(Z, 2)
        text!(ax, j, i; text = @sprintf("%.2f", Z[i, j]), align = (:center, :center), fontsize = 11, color = INK)
    end
    Colorbar(fig[pi, 2], hm, width = 10)
end
save(joinpath(OUT, "coverage90.png"), fig; px_per_unit = 1.5)

# ---- summary ---------------------------------------------------------------------------------
open(joinpath(OUT, "summary.md"), "w") do io
    println(io, "# Misspecification matrix\n")
    println(io, "Generated by `scripts/21_misspec.jl`, commit `$(git_commit())`, seed $SEED. Design: ESPHS (n = $(design.n)); prior: `esphs_sim_prior`; N = $N_TEST test data sets per generator, with the same θ for every generator. NBE ensembles; 90% credible intervals.\n")
    println(io, "Rows: trained model. Columns: data-generating process. Cells: mean 90% coverage over the hidden log p_k, with the OOD flag rate in parentheses. MC SE ≈ $(@sprintf("%.3f", sqrt(0.09 / N_TEST))) per parameter.\n")
    println(io, "| trained \\ data | " * join(gens, " | ") * " |")
    println(io, "|---|" * repeat("---|", length(gens)))
    for c in configs
        println(io, "| $c | " * join([@sprintf("%.2f (%.2f)", cell(c, g, hid, :coverage), cell(c, g, names, :ood_flag_rate)) for g in gens], " | ") * " |")
    end
    println(io, "\nDiagonal (well-specified; should match the G2 assessment): " *
            join(["$c $(@sprintf("%.2f", cell(c, "model:" * c, hid, :coverage)))" for c in configs], ", ") * ".")
    println(io, "\n**Dangerous cells** (off-diagonal: hidden 90% coverage < 0.80 while fewer than 20% of data sets are flagged as OOD):\n")
    bad = [(c, g) for c in configs for g in gens
           if g != "model:" * c && cell(c, g, hid, :coverage) < 0.8 && cell(c, g, names, :ood_flag_rate) < 0.2]
    if isempty(bad)
        println(io, "none.")
    else
        for (c, g) in bad
            println(io, "- trained $c, data $g: coverage $(@sprintf("%.2f", cell(c, g, hid, :coverage))), flagged $(@sprintf("%.2f", cell(c, g, names, :ood_flag_rate)))")
        end
    end
    println(io, "\nPer-parameter coverage, bias, RMSE and width are in matrix.csv. Expect failures off the diagonal; reporting them is the point of the experiment.")
end
println(read(joinpath(OUT, "summary.md"), String))
