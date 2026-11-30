# Collect the network-size / budget sweep on the positive control into one table and figure.
#
#   julia --project=. scripts/13_sweep_summary.jl [config ...]     (default: every pc_sweep_* config)
#
# Needs, for each config: output/models/<config>/member_1/train.toml (from 10_train.jl) and
# results/assess/<config>/{scores,coverage,hmc_comparison}.csv (from 11_assess.jl, with
# pc_standard_sub500's HMC fits). As a noise yardstick it uses the spread of member test losses
# in results/assess/pc_standard_sub500/scores.csv, if that exists.
#
# Outputs: results/sweep/pc_sweep.csv, pc_sweep.png, summary.md.

using NeuralNSUM, CSV, DataFrames, Statistics, Printf, TOML
using CairoMakie

root = normpath(joinpath(@__DIR__, ".."))
configs = isempty(ARGS) ?
    sort([splitext(f)[1] for f in readdir(joinpath(root, "config", "experiments")) if startswith(f, "pc_sweep_")]) : ARGS
OUT = joinpath(root, "results", "sweep")
mkpath(OUT)

rows = NamedTuple[]
for c in configs
    tfile = joinpath(model_dir(c), "member_1", "train.toml")
    adir = joinpath(root, "results", "assess", c)
    if !isfile(tfile) || !isfile(joinpath(adir, "scores.csv"))
        println("skipping $c (not trained or not assessed)"); continue
    end
    t = TOML.parsefile(tfile)
    ex = load_experiment(c)
    sc = CSV.read(joinpath(adir, "scores.csv"), DataFrame)
    cov = CSV.read(joinpath(adir, "coverage.csv"), DataFrame)
    cov = cov[cov.estimator .== "NBE", :]
    dev = maximum(abs.(cov.coverage .- cov.level))
    c90 = cov[isapprox.(cov.level, 0.9), :]
    hf = joinpath(adir, "hmc_comparison.csv")
    wr = NaN; wr_max = NaN
    if isfile(hf)
        h = CSV.read(hf, DataFrame)
        h = h[(h.estimator .== "NBE/HMC width ratio (median)") .& isapprox.(h.level, 0.9), :]
        if nrow(h) > 0
            wr = mean(h.median_ratio); wr_max = maximum(h.median_ratio)
        end
    end
    curve = get(t, "nbe_curve", Dict())
    push!(rows, (config = c, params = t["nbe_params"], K = ex.cfg["nbe"]["K"],
                 width = ex.cfg["network"]["width"], depth = ex.cfg["network"]["depth"],
                 test_quantile_loss = sc.quantile_loss[1],
                 best_val_loss = get(curve, "best_val_loss", NaN),
                 epochs_run = get(curve, "epochs_run", missing),
                 minutes_per_epoch = get(curve, "minutes_per_epoch", NaN),
                 train_minutes = t["minutes"]["nbe"],
                 worst_coverage_dev = dev, mean_coverage_90 = mean(c90.coverage),
                 mean_width_90 = mean(c90.mean_width),
                 nbe_hmc_width_ratio_90 = wr, nbe_hmc_width_ratio_90_max = wr_max,
                 gpu = get(t, "gpu", "?")))
end
isempty(rows) && error("nothing to summarise")
df = DataFrame(rows)
sort!(df, [:K, :params])
write_results(joinpath(OUT, "pc_sweep.csv"), df; config = Dict(:configs => join(configs, ",")))

# noise yardstick: spread of member test losses in the 5-member positive control
noise = NaN
pcs = joinpath(root, "results", "assess", "pc_standard_sub500", "scores.csv")
if isfile(pcs)
    s = CSV.read(pcs, DataFrame)
    m = s[startswith.(s.estimator, "NBE member"), :quantile_loss]
    length(m) > 1 && (noise = std(m))
end

# ---- figure ---------------------------------------------------------------------
const BLUE, ORANGE, GRAY, INK, INK2 = colorant"#257de0", colorant"#f47230", colorant"#9c9c9c", colorant"#191919", colorant"#666666"
set_theme!(Theme(fontsize = 12, textcolor = INK,
                 Axis = (xgridcolor = (:black, 0.06), ygridcolor = (:black, 0.06), topspinevisible = false,
                         rightspinevisible = false, xticklabelcolor = INK2, yticklabelcolor = INK2,
                         spinewidth = 0.8, titlealign = :left, titlesize = 13)))
size_runs = df[df.K .== minimum(df.K), :]
budget_runs = df[df.width .== 128, :]
fig = Figure(size = (1400, 400))
panels = [(:test_quantile_loss, "Test quantile loss (lower is better)"),
          (:nbe_hmc_width_ratio_90, "NBE/HMC 90% width ratio (1 = HMC)"),
          (:worst_coverage_dev, "Worst |coverage − nominal|"),
          (:minutes_per_epoch, "Minutes per epoch")]
for (j, (col, title)) in enumerate(panels)
    ax = Axis(fig[1, j], title = title, xlabel = "NBE parameters", xscale = log10)
    scatterlines!(ax, size_runs.params, size_runs[!, col], color = BLUE, markersize = 9, linewidth = 2, label = "size (K = $(minimum(df.K)))")
    for r in eachrow(df[(df.width .== 128) .& (df.K .> minimum(df.K)), :])
        scatter!(ax, [r.params], [r[col]], color = ORANGE, marker = :diamond, markersize = 12)
        text!(ax, r.params, r[col]; text = " K×$(r.K ÷ minimum(df.K))", color = INK2, fontsize = 10, align = (:left, :center))
    end
    col === :nbe_hmc_width_ratio_90 && hlines!(ax, 1, color = INK2, linewidth = 0.8)
    if col === :test_quantile_loss && isfinite(noise)
        m0 = size_runs[size_runs.width .== 128, col]
        isempty(m0) || band!(ax, [minimum(df.params) / 1.5, maximum(df.params) * 1.5], fill(m0[1] - 2noise, 2), fill(m0[1] + 2noise, 2), color = (GRAY, 0.25))
    end
    j == 1 && axislegend(ax, position = :rt, framevisible = false)
end
save(joinpath(OUT, "pc_sweep.png"), fig; px_per_unit = 1.5)

# ---- summary -----------------------------------------------------------------------
f3(x) = x isa Number && isfinite(x) ? @sprintf("%.3f", x) : "—"
open(joinpath(OUT, "summary.md"), "w") do io
    println(io, "# Network size and budget sweep (positive control, single members)\n")
    println(io, "Generated by `scripts/13_sweep_summary.jl`, commit `$(git_commit())`. Model: standard Poisson NSUM at the 500-respondent ESPHS subdesign. Test set: the same 1000 data sets as pc_standard_sub500; HMC width ratios use its 200 HMC fits.\n")
    println(io, "| config | params | K/epoch | test loss | best val loss | NBE/HMC width 90% (mean / max) | worst coverage dev | epochs | min/epoch | GPU |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|")
    for r in eachrow(df)
        println(io, "| $(r.config) | $(r.params) | $(r.K) | $(f3(r.test_quantile_loss)) | $(f3(r.best_val_loss)) | $(f3(r.nbe_hmc_width_ratio_90)) / $(f3(r.nbe_hmc_width_ratio_90_max)) | $(f3(r.worst_coverage_dev)) | $(coalesce(r.epochs_run, "—")) | $(f3(r.minutes_per_epoch)) | $(r.gpu) |")
    end
    println(io, "\nNoise yardstick: sd of member test losses in the 5-member positive control = $(f3(noise)) (gray band in the figure: M ± 2 sd). Differences smaller than this are seed noise.")
    println(io, "\nReading: pick the smallest network whose test loss and width ratio are within noise of the best; prefer more budget over more parameters if the K×2/K×4 runs gain more than the larger sizes.")
end
println(read(joinpath(OUT, "summary.md"), String))
