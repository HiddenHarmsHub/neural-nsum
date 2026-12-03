# Gate G2: assess the trained ensemble of an experiment on its fixed test set.
#
#   julia --project=. -t 16 scripts/11_assess.jl <config>
#
# NBE (ensemble, quantile-averaged):
#   coverage at 50/80/90/95% with Monte Carlo SEs, interval width, contraction,
#   point metrics of the median, coverage binned by the expected hidden count
#   λ_k = n E[d] p_k (the detection limit), and per-member coverage.
# NPE (ensemble mixture; only if trained):
#   the same coverage table from its draws, SBC ranks with a χ² uniformity test
#   per parameter, and TARP.
# HMC (if output/hmc/<config>/ exists):
#   HMC coverage on its subset (all fits, and converged fits only), the neural
#   estimators on the same subset, and width ratios neural/HMC.
#
# G2 rule (per estimator): for every parameter and level, |coverage − nominal|
# ≤ 3·sqrt(nominal(1 − nominal)/N). For the NPE, in addition: every SBC
# p-value > 0.01/d (Bonferroni), and TARP max |ECP − α| below the KS 95%
# critical value 1.36/sqrt(N). Under-coverage (anti-conservative) and
# over-coverage (inefficient) are reported separately.
#
# Outputs: results/assess/<config>/{coverage,binned_coverage,members,sbc,tarp,hmc_comparison}.csv,
# calibration.png and summary.md.

using NeuralNSUM, Random, Statistics, DataFrames, Printf, BSON
using NeuralEstimators: quantileloss
using CUDA
using CairoMakie

length(ARGS) >= 1 || error("usage: scripts/11_assess.jl <config>")
ex = load_experiment(ARGS[1])
const USE_GPU = get(ENV, "USE_GPU", "1") == "1" && CUDA.functional()
USE_GPU && use_cuda!()   # Flux.gpu is a no-op without this (see use_cuda!)
a = ex.cfg["assess"]
OUT = normpath(joinpath(@__DIR__, "..", "results", "assess", ex.name))
mkpath(OUT)
cfg = Dict(:config => ex.name, :N_test => a["N_test"], :test_seed => a["seed"], :gpu => USE_GPU)
names = parameter_names(ex.prior, ex.design)
d = nparams(ex.prior)
probs = Float64.(DEFAULT_PROBS)

nbes, npes = load_members(ex)
println("$(ex.name): $(length(nbes)) NBE members, $(length(npes)) NPE members; GPU = $USE_GPU")
t_sim = @elapsed (Θ, Ys) = simulate_test_set(ex.model, ex.design, ex.prior; N = a["N_test"], seed = a["seed"])
batch = ard_batch(Ys, ExpertConfig(ex.design))
N = size(Θ, 2)
prior_q = prior_quantiles(ex.prior, probs; rng = Xoshiro(1))
λ = reduce(hcat, [expected_hidden_counts(Θ[:, j], ex.design) for j in 1:N])     # K × N

# ---- NBE ------------------------------------------------------------------------
t_nbe = @elapsed Q = posterior_quantiles_batch(nbes, batch, ex.prior; use_gpu = USE_GPU)
cov_nbe = coverage_summary(Θ, Q, probs; names, prior_q)
cov_nbe.estimator .= "NBE"
println("NBE inference: $(round(1000t_nbe / N; digits = 2)) ms per data set (ensemble of $(length(nbes)))")

# test-set quantile loss on the unbounded scale (the training loss), for the ensemble and each member
Ub = Float32.(to_unbounded(BoundedTransform(ex.prior), Θ))
qraw(e) = reduce(hcat, [NeuralNSUM._apply(e, NeuralNSUM.getobs(batch, collect(r)), USE_GPU) for r in Iterators.partition(1:N, 128)])
raws = [qraw(e) for e in nbes]
scores = DataFrame(estimator = vcat("NBE ensemble", ["NBE member $m" for m in eachindex(nbes)]),
                   quantile_loss = vcat(Float64(quantileloss(sum(raws) ./ length(raws), Ub, nbes[1].probs)),
                                        [Float64(quantileloss(r, Ub, nbes[1].probs)) for r in raws]))

members = vcat([begin
    Qm = posterior_quantiles_batch(e, batch, ex.prior; use_gpu = USE_GPU)
    c = coverage_summary(Θ, Qm, probs; names, prior_q)
    c.member .= m
    c
end for (m, e) in enumerate(nbes)]...)

binned = vcat([begin
    k = r - 2
    vcat([begin
        lo, hi = NeuralNSUM.interval_at(Q, probs, lvl)
        b = binned_coverage(Θ[r, :], lo[r, :], hi[r, :], log10.(λ[k, :]); nbins = 10)
        b.parameter .= names[r]; b.level .= lvl; b.estimator .= "NBE"
        b
    end for lvl in (0.9, 0.95)]...)
end for r in 3:d]...)

# ---- NPE --------------------------------------------------------------------------
cov_npe = DataFrame(); sbc = DataFrame(); tarp_res = nothing; draws = nothing
if !isempty(npes)
    t_npe = @elapsed draws = posterior_draws(npes, batch, ex.prior, a["npe_draws"]; use_gpu = USE_GPU)
    println("NPE inference: $(round(1000t_npe / N; digits = 2)) ms per data set ($(a["npe_draws"]) draws)")
    Qn = draws_to_quantiles(draws, probs)
    cov_npe = coverage_summary(Θ, Qn, probs; names, prior_q)
    cov_npe.estimator .= "NPE"
    ranks = sbc_ranks(Θ, draws)
    sbc = sbc_uniformity(ranks, a["npe_draws"])
    sbc.parameter = names[sbc.param]
    tarp_res = tarp(Θ, draws; rng = Xoshiro(a["seed"] + 1))
    for r in 3:d
        k = r - 2
        for lvl in (0.9, 0.95)
            lo, hi = NeuralNSUM.interval_at(Qn, probs, lvl)
            b = binned_coverage(Θ[r, :], lo[r, :], hi[r, :], log10.(λ[k, :]); nbins = 10)
            b.parameter .= names[r]; b.level .= lvl; b.estimator .= "NPE"
            append!(binned, b)
        end
    end
end

# ---- HMC comparison ------------------------------------------------------------------
hmc_cmp = DataFrame()
# configs that share a test set (same model, design, prior and assess seed) can reuse HMC fits
hdir = normpath(joinpath(@__DIR__, "..", "output", "hmc", get(a, "hmc_from", ex.name)))
if isdir(hdir)
    res = Dict{Int, Any}()
    for f in filter(endswith(".bson"), readdir(hdir))
        merge!(res, BSON.load(joinpath(hdir, f))[:results])
    end
    J = sort(collect(keys(res)))
    if !isempty(J)
        conv = [res[j].converged for j in J]
        Qh = draws_to_quantiles([Float64.(res[j].draws) for j in J], probs)
        sub(Qx) = Qx[:, :, J]
        neural = Any[("NBE", sub(Q))]
        isempty(npes) || push!(neural, ("NPE", sub(draws_to_quantiles(draws, probs))))
        rows = DataFrame[]
        for (lab, Qx) in vcat(Any[("HMC", Qh)], neural)
            for (subset, keep) in (("all", trues(length(J))), ("hmc_converged", conv))
                c = coverage_summary(Θ[:, J[keep]], Qx[:, :, keep], probs; names, prior_q)
                c.estimator .= lab; c.subset .= subset
                push!(rows, c)
            end
        end
        hmc_cmp = vcat(rows...)
        # assess.hmc_params = "hidden": compare the hidden prevalences only (the exact sampler
        # cannot mix μ_d, σ_d under SeqRecallNSUM; see scripts/12_hmc.jl)
        hmc_rows = get(a, "hmc_params", "theta") == "hidden" ? (3:d) : (1:d)       # θ = [μ_d, σ_d, log p…]
        hmc_cmp = hmc_cmp[in.(hmc_cmp.parameter, Ref(names[hmc_rows])), :]
        # width ratios neural / HMC, per data set, summarised by the median
        for (lab, Qx) in neural
            for lvl in (0.9, 0.95), r in hmc_rows
                lo, hi = NeuralNSUM.interval_at(Qx, probs, lvl)
                loh, hih = NeuralNSUM.interval_at(Qh, probs, lvl)
                ratio = (hi[r, :] .- lo[r, :]) ./ (hih[r, :] .- loh[r, :])
                push!(hmc_cmp, (parameter = names[r], level = lvl, coverage = NaN, mc_se = NaN,
                                mean_width = NaN, contraction = NaN, bias = NaN, mae = NaN, rmse = NaN, cor = NaN,
                                m = length(J), estimator = lab * "/HMC width ratio (median)",
                                subset = "all", median_ratio = median(ratio[conv]));
                      cols = :union)
            end
        end
        println("HMC: $(length(J)) fits, $(sum(conv)) converged, median $(round(median(res[j].seconds for j in J); digits = 1)) s per fit")
    end
end

# ---- tractable competitors (output/baselines/<config>/<method>/) -----------------------------
# Each competitor is scored on its own fitted subset: its coverage, and the NBE's on the same
# data sets. A competitor that is not the true model is expected to miss coverage; that is
# the comparison that motivates the neural estimators.
comp = DataFrame()
bdir = normpath(joinpath(@__DIR__, "..", "output", "baselines", ex.name))
if isdir(bdir)
    for method in sort(filter(x -> isdir(joinpath(bdir, x)), readdir(bdir)))
        res = Dict{Int, Any}()
        for f in filter(endswith(".bson"), readdir(joinpath(bdir, method)))
            merge!(res, BSON.load(joinpath(bdir, method, f))[:results])
        end
        J = sort(collect(keys(res)))
        isempty(J) && continue
        conv = [res[j].converged for j in J]
        Qb = draws_to_quantiles([Float64.(res[j].draws) for j in J], probs)
        for (lab, Qx) in ((method, Qb), ("NBE (same data sets)", Q[:, :, J]))
            c = coverage_summary(Θ[:, J], Qx, probs; names, prior_q)
            c.estimator .= lab; c.method .= method; c.converged_share .= mean(conv)
            c.median_seconds .= median(res[j].seconds for j in J)
            global comp = vcat(comp, c; cols = :union)
        end
        println("Competitor $method: $(length(J)) fits, $(sum(conv)) converged, median $(round(median(res[j].seconds for j in J); digits = 1)) s per fit")
    end
end

# ---- G2 verdicts ----------------------------------------------------------------------
function g2(cov)
    isempty(cov) && return (pass = missing, worst = NaN, under = String[], over = String[])
    tol = 3 .* sqrt.(cov.level .* (1 .- cov.level) ./ N)
    dev = cov.coverage .- cov.level
    under = ["$(r.parameter)@$(r.level)" for (r, t) in zip(eachrow(cov), tol) if r.coverage - r.level < -t]
    over = ["$(r.parameter)@$(r.level)" for (r, t) in zip(eachrow(cov), tol) if r.coverage - r.level > t]
    (pass = isempty(under) && isempty(over), worst = maximum(abs, dev), under, over)
end
v_nbe = g2(cov_nbe)
v_npe = g2(cov_npe)
sbc_ok = isempty(sbc) ? missing : all(sbc.p .> 0.01 / d)
tarp_crit = 1.36 / sqrt(N)
tarp_ok = isnothing(tarp_res) ? missing : tarp_res.max_dev < tarp_crit
npe_pass = isempty(npes) ? missing : (v_npe.pass && sbc_ok && tarp_ok)

# ---- write --------------------------------------------------------------------------
write_results(joinpath(OUT, "coverage.csv"), vcat(cov_nbe, cov_npe; cols = :union); seed = a["seed"], config = cfg)
write_results(joinpath(OUT, "binned_coverage.csv"), binned; seed = a["seed"], config = cfg)
write_results(joinpath(OUT, "scores.csv"), scores; seed = a["seed"], config = cfg)
write_results(joinpath(OUT, "members.csv"), members; seed = a["seed"], config = cfg)
isempty(sbc) || write_results(joinpath(OUT, "sbc.csv"), sbc; seed = a["seed"], config = cfg)
isnothing(tarp_res) || write_results(joinpath(OUT, "tarp.csv"), DataFrame(alpha = tarp_res.αs, ecp = tarp_res.ecp); seed = a["seed"], config = cfg)
isempty(hmc_cmp) || write_results(joinpath(OUT, "hmc_comparison.csv"), hmc_cmp; seed = a["seed"], config = cfg)
isempty(comp) || write_results(joinpath(OUT, "competitors.csv"), comp; seed = a["seed"], config = cfg)

# ---- figure ---------------------------------------------------------------------------
const BLUE, ORANGE, GRAY, INK, INK2 = colorant"#257de0", colorant"#f47230", colorant"#9c9c9c", colorant"#191919", colorant"#666666"
set_theme!(Theme(fontsize = 12, textcolor = INK,
                 Axis = (xgridcolor = (:black, 0.06), ygridcolor = (:black, 0.06), topspinevisible = false,
                         rightspinevisible = false, xticklabelcolor = INK2, yticklabelcolor = INK2,
                         spinewidth = 0.8, titlealign = :left, titlesize = 13)))
fig = Figure(size = (1400, 420 * cld(d, 4) + 420))
ylo = min(0.45, minimum(vcat(cov_nbe.coverage, isempty(cov_npe) ? Float64[] : cov_npe.coverage)) - 0.05)
for r in 1:d
    ax = Axis(fig[cld(r, 4), mod1(r, 4)], title = names[r], xlabel = "nominal", ylabel = "coverage",
              limits = (0.45, 1.0, ylo, 1.0))
    lv = [0.5, 0.8, 0.9, 0.95]
    band!(ax, lv, lv .- 3 .* sqrt.(lv .* (1 .- lv) ./ N), lv .+ 3 .* sqrt.(lv .* (1 .- lv) ./ N), color = (GRAY, 0.25))
    lines!(ax, lv, lv, color = INK2, linewidth = 0.8)
    for (cov, col, lab) in ((cov_nbe, BLUE, "NBE"), (cov_npe, ORANGE, "NPE"))
        isempty(cov) && continue
        s = sort(cov[cov.parameter .== names[r], :], :level)
        scatterlines!(ax, s.level, s.coverage, color = col, markersize = 8, linewidth = 2, label = lab)
    end
    r == 1 && axislegend(ax, position = :lt, framevisible = false)
end
row = cld(d, 4) + 1
ax = Axis(fig[row, 1:2], title = "NBE 90% coverage by expected hidden count λ_k", xlabel = "log10 λ_k (bin median)", ylabel = "coverage")
hlines!(ax, 0.9, color = INK2, linewidth = 0.8)
cols = [BLUE, ORANGE, colorant"#4a9d5b", colorant"#8a5fbf"]
for (k, r) in enumerate(3:d)
    s = binned[(binned.parameter .== names[r]) .& (binned.level .== 0.9) .& (binned.estimator .== "NBE"), :]
    scatterlines!(ax, s.x_mid, s.coverage, color = cols[mod1(k, 4)], label = names[r], markersize = 7, linewidth = 2)
end
axislegend(ax, position = :rb, framevisible = false)
if !isnothing(tarp_res)
    ax = Axis(fig[row, 3:4], title = "NPE TARP expected coverage", xlabel = "credibility level α", ylabel = "ECP", aspect = 1)
    band!(ax, tarp_res.αs, tarp_res.αs .- tarp_crit, tarp_res.αs .+ tarp_crit, color = (GRAY, 0.25))
    lines!(ax, [0, 1], [0, 1], color = INK2, linewidth = 0.8)
    lines!(ax, tarp_res.αs, tarp_res.ecp, color = ORANGE, linewidth = 2)
end
save(joinpath(OUT, "calibration.png"), fig; px_per_unit = 1.5)

# ---- summary ----------------------------------------------------------------------------
f3(x) = @sprintf("%.3f", x)
open(joinpath(OUT, "summary.md"), "w") do io
    println(io, "# G2 assessment: $(ex.name)\n")
    println(io, "Generated by `scripts/11_assess.jl`, commit `$(git_commit())`. Model `$(model_name(ex.model))`, n = $(ex.design.n), $(nclusters(ex.design)) clusters. Test set: N = $N from the prior (seed $(a["seed"])). Ensemble: $(length(nbes)) NBE / $(length(npes)) NPE members.\n")
    println(io, "## Verdicts\n")
    println(io, "- **NBE**: ", v_nbe.pass ? "PASS" : "FAIL", " (worst |coverage − nominal| = $(f3(v_nbe.worst)); tolerance 3 MC SE)",
            isempty(v_nbe.under) ? "" : "; under-covers: " * join(v_nbe.under, ", "),
            isempty(v_nbe.over) ? "" : "; over-covers: " * join(v_nbe.over, ", "))
    if !isempty(npes)
        println(io, "- **NPE**: ", npe_pass ? "PASS" : "FAIL", ". Coverage ", v_npe.pass ? "ok" : "fails",
                " (worst $(f3(v_npe.worst))", isempty(v_npe.under) ? "" : "; under: " * join(v_npe.under, ", "),
                isempty(v_npe.over) ? "" : "; over: " * join(v_npe.over, ", "), "); SBC ", sbc_ok ? "ok" : "fails",
                " (min p = $(f3(minimum(sbc.p))), threshold $(f3(0.01 / d))); TARP ", tarp_ok ? "ok" : "fails",
                " (max dev $(f3(tarp_res.max_dev)), critical $(f3(tarp_crit))).")
        println(io, "  The NPE is reported only if it passes (G2).")
    end
    println(io, "\n## Coverage (nominal → empirical, MC SE ≈ $(f3(sqrt(0.95 * 0.05 / N))) at 95%)\n")
    println(io, "| parameter | estimator | 50% | 80% | 90% | 95% | width 90% | contraction 90% | median bias | median RMSE |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|")
    for cov in (cov_nbe, cov_npe), p in names
        isempty(cov) && continue
        s = cov[cov.parameter .== p, :]
        get(l) = s[isapprox.(s.level, l), :][1, :]
        println(io, "| $p | $(s.estimator[1]) | ", join([f3(get(l).coverage) for l in (0.5, 0.8, 0.9, 0.95)], " | "),
                " | $(f3(get(0.9).mean_width)) | $(f3(get(0.9).contraction)) | $(f3(get(0.9).bias)) | $(f3(get(0.9).rmse)) |")
    end
    println(io, "\nPer-member NBE 95% coverage (range across members): ",
            join(["$p $(f3(minimum(members[(members.parameter .== p) .& isapprox.(members.level, 0.95), :coverage])))–$(f3(maximum(members[(members.parameter .== p) .& isapprox.(members.level, 0.95), :coverage])))" for p in names], "; "), ".\n")
    if !isempty(hmc_cmp)
        println(io, "## Comparison with HMC (same data sets)\n")
        println(io, "| parameter | HMC 90% (all / converged) | NBE 90% | NPE 90% | NBE/HMC width (90%) | NPE/HMC width (90%) |")
        println(io, "|---|---|---|---|---|---|")
        cv(lab, sub, p) = (s = hmc_cmp[(hmc_cmp.estimator .== lab) .& (coalesce.(hmc_cmp.subset, "") .== sub) .& (hmc_cmp.parameter .== p) .& isapprox.(hmc_cmp.level, 0.9), :]; nrow(s) == 0 ? "—" : f3(s.coverage[1]))
        wr(lab, p) = (s = hmc_cmp[(hmc_cmp.estimator .== lab * "/HMC width ratio (median)") .& (hmc_cmp.parameter .== p) .& isapprox.(hmc_cmp.level, 0.9), :]; nrow(s) == 0 ? "—" : f3(s.median_ratio[1]))
        for p in names
            println(io, "| $p | $(cv("HMC", "all", p)) / $(cv("HMC", "hmc_converged", p)) | $(cv("NBE", "all", p)) | $(cv("NPE", "all", p)) | $(wr("NBE", p)) | $(wr("NPE", p)) |")
        end
        println(io)
    end
    if !isempty(comp)
        println(io, "## Tractable competitors (each on its own fitted data sets)\n")
        println(io, "| method | parameter | competitor 90% | NBE 90% (same data) | competitor 90% width | NBE 90% width | converged | median s/fit |")
        println(io, "|---|---|---|---|---|---|---|---|")
        for m in unique(comp.method), p in names
            g(lab) = comp[(comp.method .== m) .& (comp.estimator .== lab) .& (comp.parameter .== p) .& isapprox.(comp.level, 0.9), :][1, :]
            cm, nb = g(m), g("NBE (same data sets)")
            println(io, "| $m | $p | $(f3(cm.coverage)) | $(f3(nb.coverage)) | $(f3(cm.mean_width)) | $(f3(nb.mean_width)) | $(f3(cm.converged_share)) | $(round(cm.median_seconds; digits = 1)) |")
        end
        println(io)
    end
    println(io, "Files: coverage.csv, binned_coverage.csv (by log10 λ_k), members.csv, scores.csv, sbc.csv, tarp.csv, hmc_comparison.csv, competitors.csv, calibration.png.")
end
println(read(joinpath(OUT, "summary.md"), String))
