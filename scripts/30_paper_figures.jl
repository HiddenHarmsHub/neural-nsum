# Figures of the AoAS paper (docs/paper/aoas_paper.tex), drawn from the results files.
#
#   julia --project=. scripts/30_paper_figures.jl
#
# Models without results yet (e.g. the combined model before its HPC runs) are skipped, and the
# script says which. Model names follow the paper: random degree, stochastic block, clustered,
# response and combined models.
#
# Figure 2, calibration:
#   (a) coverage of 90% intervals on the positive controls, exact posterior against NBE and NPE;
#   (b) median ratio of neural to exact 90% interval widths on the same surveys;
#   (c) NBE 90% interval width for the log prevalences by expected hidden count λ_k, ESPHS design;
#   (d) coverage minus nominal level at the ESPHS design, one panel per model.
# Figure 3, adequacy: (a) ESPHS's percentile in each member's learned summary space; (b) the hand-crafted
#   summaries outside each model's prior predictive range. With leave-one-out results
#   (scripts/23_loo.jl) also fig3_loo, the back estimates against the published sizes.
# Figure 5, decomposition: the factor by which each component multiplies the estimated sizes. Interim
#   version from the nested models already fitted; the full version from results/rwanda_decomposition/.
# Figure 4, Rwanda sizes: NBE posterior medians with 50% and 95% intervals under each model, with
#   basic scale-up and the converged likelihood fits to ESPHS. Models that most ensemble members flag
#   as out of distribution are drawn grey and dashed, labelled with the number of members that flag them.
#
# Prior predictive figure: for each diagnostic statistic, the 50% and 95% prior predictive
#   intervals and median under each model at the ESPHS design, against the ESPHS value.
#
# Inputs:  results/assess/<config>/{hmc_comparison,coverage,binned_coverage}.csv
#          results/rwanda/{neural_estimates,ood,basic_nsum_estimates,baselines}.csv
#          results/prior_predictive/summary.csv
# Outputs: results/paper_figures/fig2_calibration.{pdf,png}, fig3_adequacy.{pdf,png}, fig4_sizes.{pdf,png},
#          fig5_decomposition[_interim].{pdf,png}, fig3_loo.{pdf,png} (when available),
#          fig_prior_predictive.{pdf,png}, and the plotted numbers as fig2_data.csv, fig4_data.csv
#          and fig_prior_predictive_data.csv; the supplement's prior predictive tables as
#          tab_prior_predictive.tex. The results tables are written by scripts/31_paper_tables.jl.
# Figures are sized in points at the AoAS text width (406 pt) and saved with 1 unit = 1 pt, so
# their text prints at the size set here when included at \textwidth.

using NeuralNSUM: write_results
using CSV, DataFrames, Statistics, Printf
using CairoMakie

const ROOT = normpath(joinpath(@__DIR__, ".."))
const RES = joinpath(ROOT, "results")
const OUT = joinpath(RES, "paper_figures")
mkpath(OUT)

# ---- palette and theme --------------------------------------------------------------------------
# Categorical slots 1–7 of the dataviz reference palette, in their fixed order (validated with
# validate_palette.js; adjacent pairs pass in light mode); colour follows the model in every figure.
# Text and chrome use the reference inks, never a series colour.
const INK, INK2 = colorant"#191919", colorant"#666666"
const GRID, AXISC, WASH, WHITE = colorant"#e7e7e7", colorant"#c2c2c2", colorant"#efefef", colorant"#ffffff"

const ALL_MODELS = [
    (cfg = "standard_esphs_K4x",         label = "Random degree",             short = "Random degree",     col = colorant"#257de0"),
    (cfg = "sbm_esphs",                  label = "Stochastic block",          short = "Block model",       col = colorant"#f47230"),
    (cfg = "clustered_esphs",            label = "Clustered",                 short = "Clustered",         col = colorant"#00b894"),
    (cfg = "seqrecall_esphs",            label = "Response",                  short = "Response",          col = colorant"#f2a600"),
    (cfg = "seqrecall_vis_esphs",        label = "Response, visibility prior", short = "Resp., visibility", col = colorant"#ee7fac"),
    (cfg = "seqrecall_latent_esphs",     label = "Combined",                  short = "Combined",          col = colorant"#008a17"),
    (cfg = "seqrecall_latent_vis_esphs", label = "Combined, visibility prior", short = "Comb., visibility", col = colorant"#6a4ce2"),
]
const PCS = [  # positive controls, coloured as the model they share
    (cfg = "pc_standard_sub500",  label = "Random degree (n = 515)",    col = ALL_MODELS[1].col),
    (cfg = "pc_sbm_sub500",       label = "Stochastic block (n = 515)", col = ALL_MODELS[2].col),
    (cfg = "pc_seqrecall_sub150", label = "Response (n = 153)",         col = ALL_MODELS[4].col),
]
const PARAMS = [("mu_d", rich("μ", subscript("d"))), ("sigma_d", rich("σ", subscript("d"))),
                ("log_sex.workers", "Sex workers"), ("log_clients", "Clients"),
                ("log_msm", "MSM"), ("log_idu", "IDU")]
const POPS = [("sex.workers", "Sex workers"), ("clients", "Clients"), ("msm", "MSM"), ("idu", "IDU")]
const PRIOR_WIDTH90 = 0.9 * 3 * log(10)          # 90% width of log p under log10 p ~ U(-4.5, -1.5)
const N_POP = 1e7
const PRIOR_SIZE = (10^-4.5 * N_POP, 10^-1.5 * N_POP)

set_theme!(Theme(
    fontsize = 7.5, textcolor = INK,
    Axis = (xgridcolor = GRID, ygridcolor = GRID, xgridwidth = 0.5, ygridwidth = 0.5,
            topspinevisible = false, rightspinevisible = false, leftspinecolor = AXISC,
            bottomspinecolor = AXISC, spinewidth = 0.5, xtickcolor = AXISC, ytickcolor = AXISC,
            xticksize = 2.5, yticksize = 2.5, xtickwidth = 0.5, ytickwidth = 0.5,
            xticklabelcolor = INK2, yticklabelcolor = INK2, xlabelcolor = INK2, ylabelcolor = INK2,
            xticklabelsize = 6.5, yticklabelsize = 6.5, xlabelsize = 7, ylabelsize = 7,
            xlabelpadding = 2, ylabelpadding = 2, xticklabelpad = 1, yticklabelpad = 1,
            titlealign = :left, titlesize = 7.5, titlefont = :bold, titlegap = 3, titlecolor = INK),
    Legend = (framevisible = false, labelsize = 7, labelcolor = INK2, patchsize = (7, 7),
              padding = (0, 0, 0, 0), colgap = 7, patchlabelgap = 2, rowgap = 0),
))

# marker styles: NBE filled with a surface ring, NPE hollow, exact a grey diamond
nbe!(ax, x, y, col; ms = 4.6) = scatter!(ax, x, y; color = col, markersize = ms, strokecolor = WHITE, strokewidth = 0.5)
npe!(ax, x, y, col; ms = 4.2) = scatter!(ax, x, y; color = WHITE, markersize = ms, strokecolor = col, strokewidth = 0.9)
exact!(ax, x, y; ms = 4.6) = scatter!(ax, x, y; color = INK2, marker = :diamond, markersize = ms, strokecolor = WHITE, strokewidth = 0.4)

readres(parts...) = CSV.read(joinpath(RES, parts...), DataFrame)
mcse3(level, m) = 3 * sqrt(level * (1 - level) / m)

# =================================================================================================
# Figure 2
# =================================================================================================
MODELS = filter(md -> isfile(joinpath(RES, "assess", md.cfg, "coverage.csv")), ALL_MODELS)
for md in setdiff(ALL_MODELS, MODELS)
    println("Figure 2: no assessment results for $(md.cfg) yet; skipped")
end
fig2 = DataFrame(panel = String[], model = String[], parameter = String[], estimator = String[],
                 x = Float64[], value = Float64[], lo = Float64[], hi = Float64[])

# ---- (a), (b): positive controls ----------------------------------------------------------------
rows_ab = NamedTuple[]          # one per plotted parameter: y position, model, parameter
headers = Tuple{Float64, String}[]
yticks_ab = (Float64[], Any[])
let y = 0.0
    for pc in PCS
        h = readres("assess", pc.cfg, "hmc_comparison.csv")
        y += 1.0
        push!(headers, (y, pc.label))
        y += 0.6
        for (p, plab) in PARAMS
            sub = h[(h.parameter .== p) .& (h.level .== 0.9), :]
            any(sub.estimator .== "HMC") || continue          # sequential: prevalences only
            y += 1.0
            push!(yticks_ab[1], y); push!(yticks_ab[2], plab)
            # converged exact fits only, matching the width ratios (11_assess.jl takes their median over these)
            cov = Dict(e => only(sub[(sub.estimator .== e) .& (sub.subset .== "hmc_converged"), :coverage]) for e in ("HMC", "NBE", "NPE"))
            m = only(sub[(sub.estimator .== "HMC") .& (sub.subset .== "hmc_converged"), :m])
            rat = Dict(e => only(sub[sub.estimator .== "$e/HMC width ratio (median)", :median_ratio]) for e in ("NBE", "NPE"))
            push!(rows_ab, (y = y, pc = pc, p = p, cov = cov, rat = rat, m = m))
            for e in ("HMC", "NBE", "NPE")
                push!(fig2, ("a_coverage90_converged", pc.cfg, p, e == "HMC" ? "exact" : e, 0.9, cov[e],
                             -mcse3(0.9, m), mcse3(0.9, m)))
            end
            for e in ("NBE", "NPE")
                push!(fig2, ("b_width_ratio", pc.cfg, p, e, NaN, rat[e], NaN, NaN))
            end
        end
        y += 0.5
    end
end
ymax_ab = maximum(r.y for r in rows_ab) + 0.7

# ---- (c): width by λ_k --------------------------------------------------------------------------
# λ_k = n E[d] p_k at the true θ (11_assess.jl). Bins are deciles of λ_k for each population; the line
# is the mean over the four populations of each decile's mean width, the band their range.
lam = Dict{String, DataFrame}()
for md in MODELS
    b = readres("assess", md.cfg, "binned_coverage.csv")
    b = b[(b.estimator .== "NBE") .& (b.level .== 0.9) .& startswith.(b.parameter, "log_"), :]
    g = combine(groupby(b, :bin), :x_mid => mean => :x, :mean_width => mean => :w,
                :mean_width => minimum => :wlo, :mean_width => maximum => :whi)
    sort!(g, :bin)
    lam[md.cfg] = g
    for r in eachrow(g)
        push!(fig2, ("c_width_by_lambda", md.cfg, "mean over log prevalences", "NBE", r.x, r.w, r.wlo, r.whi))
    end
end

# ---- (d): coverage minus nominal at the ESPHS design --------------------------------------------
LEVELS = [0.5, 0.8, 0.9, 0.95]
covd = Dict{String, DataFrame}()
for md in MODELS
    c = readres("assess", md.cfg, "coverage.csv")
    covd[md.cfg] = c
    for r in eachrow(c)
        r.level in LEVELS || continue
        push!(fig2, ("d_coverage_dev", md.cfg, r.parameter, r.estimator, r.level, r.coverage - r.level,
                     -mcse3(r.level, r.m), mcse3(r.level, r.m)))
    end
end

f2 = Figure(size = (406, 340), figure_padding = (2, 4, 2, 2))
top = f2[1, 1] = GridLayout()
bot = f2[2, 1] = GridLayout()
leg = f2[3, 1] = GridLayout()

# (a)
axa = Axis(top[1, 1], title = "(a) 90% coverage, exact controls", yreversed = true,
           yticks = yticks_ab, xticks = [0.85, 0.9, 0.95], limits = ((0.82, 0.99), (0.4, ymax_ab)),
           xlabel = "Coverage", ygridvisible = false)
for r in rows_ab                     # band for each row, since the number of converged fits differs
    s = mcse3(0.9, r.m)
    poly!(axa, Rect(0.9 - s, r.y - 0.5, 2s, 1.0), color = WASH)
end
vlines!(axa, 0.9, color = AXISC, linewidth = 0.5)
for (y, lab) in headers
    text!(axa, 0.822, y; text = lab, font = :bold, fontsize = 6.5, color = INK, align = (:left, :center))
end
for r in rows_ab
    exact!(axa, [r.cov["HMC"]], [r.y - 0.3])
    nbe!(axa, [r.cov["NBE"]], [r.y], r.pc.col)
    npe!(axa, [r.cov["NPE"]], [r.y + 0.3], r.pc.col)
end

# (b)
axb = Axis(top[1, 2], title = "(b) Width / exact width", yreversed = true, yticks = yticks_ab,
           limits = ((0.95, 1.62), (0.4, ymax_ab)), xticks = [1.0, 1.2, 1.4, 1.6],
           xlabel = "Ratio of 90% widths", ygridvisible = false)
hideydecorations!(axb)
vlines!(axb, 1.0, color = AXISC, linewidth = 0.5)
for r in rows_ab
    nbe!(axb, [r.rat["NBE"]], [r.y - 0.15], r.pc.col)
    npe!(axb, [r.rat["NPE"]], [r.y + 0.15], r.pc.col)
end
linkyaxes!(axa, axb)

# (c)
axc = Axis(top[1, 3], title = "(c) Interval width, ESPHS design", yscale = log10,
           xlabel = rich("Expected total count, log", subscript("10"), " λ", subscript("k")),
           ylabel = "Mean 90% width, log prevalence", limits = ((0.7, 4.3), (0.035, 10)),
           yticks = ([0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5"]))
hlines!(axc, PRIOR_WIDTH90, color = AXISC, linewidth = 0.6)
text!(axc, 4.25, PRIOR_WIDTH90; text = "prior", color = INK2, fontsize = 6.5, align = (:right, :bottom), offset = (0, 1))
for md in MODELS
    g = lam[md.cfg]
    band!(axc, g.x, g.wlo, g.whi, color = (md.col, 0.14))
    lines!(axc, g.x, g.w, color = md.col, linewidth = 1.3)
end
colsize!(top, 1, Relative(0.37)); colsize!(top, 2, Relative(0.22))
colgap!(top, 1, 4); colgap!(top, 2, 12)

# (d)
xoff_nbe = range(-0.34, -0.06, length = 6)
xoff_npe = range(0.06, 0.34, length = 6)
axd = Axis[]
for (j, md) in enumerate(MODELS)
    ax = Axis(bot[1, j], title = j == 1 ? "(d) Coverage − nominal, ESPHS design\n$(md.short)" : "\n" * md.short,
              titlesize = length(MODELS) > 5 ? 6.5 : 7.5,
              xticks = (1:4, ["50", "80", "90", "95"]), limits = ((0.45, 4.55), (-0.075, 0.085)),
              xlabel = "Nominal %", ylabel = j == 1 ? "Coverage − nominal" : "", xgridvisible = false,
              yticks = [-0.05, 0, 0.05])
    j > 1 && hideydecorations!(ax, grid = false)
    c = covd[md.cfg]
    for (i, lv) in enumerate(LEVELS)
        s = mcse3(lv, first(c.m))
        poly!(ax, Rect(i - 0.42, -s, 0.84, 2s), color = WASH)
    end
    hlines!(ax, 0, color = AXISC, linewidth = 0.5)
    for (i, lv) in enumerate(LEVELS), (k, (p, _)) in enumerate(PARAMS)
        r(e) = only(c[(c.parameter .== p) .& (c.level .== lv) .& (c.estimator .== e), :coverage]) - lv
        nbe!(ax, [i + xoff_nbe[k]], [r("NBE")], md.col; ms = 3.6)
        npe!(ax, [i + xoff_npe[k]], [r("NPE")], md.col; ms = 3.4)
    end
    push!(axd, ax)
end
linkyaxes!(axd...)
colgap!(bot, 4)

# legend: model colours, then estimator shapes (in ink, since shape carries the estimator)
Legend(leg[1, 1], [MarkerElement(marker = :circle, color = md.col, markersize = 5) for md in MODELS],
       [md.label for md in MODELS], orientation = :horizontal, tellwidth = false,
       nbanks = length(MODELS) > 5 ? 2 : 1)
Legend(leg[2, 1], [MarkerElement(marker = :circle, color = INK2, strokecolor = WHITE, strokewidth = 0.5, markersize = 5),
                   MarkerElement(marker = :circle, color = WHITE, strokecolor = INK2, strokewidth = 0.9, markersize = 4.6),
                   MarkerElement(marker = :diamond, color = INK2, markersize = 5),
                   PolyElement(color = WASH)],
       ["NBE", "NPE", "Exact posterior", "±3 Monte Carlo s.e."], orientation = :horizontal, tellwidth = false)
rowgap!(leg, 1)
rowsize!(f2.layout, 1, Relative(0.6))
rowgap!(f2.layout, 1, 6); rowgap!(f2.layout, 2, 4)

save(joinpath(OUT, "fig2_calibration.pdf"), f2; pt_per_unit = 1)
save(joinpath(OUT, "fig2_calibration.png"), f2; px_per_unit = 4)
write_results(joinpath(OUT, "fig2_data.csv"), fig2)

# =================================================================================================
# Figure 4
# =================================================================================================
ne = readres("rwanda", "neural_estimates.csv")
ood = readres("rwanda", "ood.csv")
basic = readres("rwanda", "basic_nsum_estimates.csv")
bl = readres("rwanda", "baselines.csv")

MODELS = filter(md -> any(ne.config .== md.cfg) && any(ood.config .== md.cfg), ALL_MODELS)
for md in setdiff(ALL_MODELS, MODELS)
    println("Figure 4: no Rwanda estimates for $(md.cfg) yet; skipped")
end
nflag(cfg) = count(ood[ood.config .== cfg, :flagged])
flagged(cfg) = 2 * nflag(cfg) > count(ood.config .== cfg)        # most members flag ESPHS

fig4 = DataFrame(row = Int[], label = String[], kind = String[], population = String[], median = Float64[],
                 lo95 = Float64[], lo50 = Float64[], hi50 = Float64[], hi95 = Float64[], flagged = String[])
REFS = [("basic", "Scale-up estimator"), ("standard_poisson", "Random degree, exact"),
        ("cluster_re", "Cluster random effects"), ("concave_heap", "Concave with heaping")]
yref0 = length(MODELS) + 0.8
for (pop, _) in POPS
    for (i, md) in enumerate(MODELS)
        r = only(ne[(ne.config .== md.cfg) .& (ne.estimator .== "NBE") .& (ne.parameter .== "log_$pop") .& (ne.scale .== "size"), :])
        push!(fig4, (i, md.label, "model", pop, r.median, r.q025, r.q25, r.q75, r.q975, "$(nflag(md.cfg))/5"))
    end
    for (j, (m, lab)) in enumerate(REFS)
        if m == "basic"
            r = only(basic[basic.population .== pop, :])
            push!(fig4, (length(MODELS) + j, lab, "reference", pop, r.point, r.ci_lo, NaN, NaN, r.ci_hi, ""))
        else
            r = only(bl[(bl.method .== m) .& (bl.parameter .== "log_$pop") .& (bl.scale .== "size"), :])
            r.converged || error("baseline $m did not converge; drop it from REFS")
            push!(fig4, (length(MODELS) + j, lab, "reference", pop, r.median, r.q025, r.q25, r.q75, r.q975, ""))
        end
    end
end
ypos(row) = row <= length(MODELS) ? Float64(row) : yref0 + (row - length(MODELS) - 1)
ylabels4 = vcat([flagged(md.cfg) ? "$(md.label)\nflagged by $(nflag(md.cfg)) of 5" : md.label for md in MODELS],
                [lab for (_, lab) in REFS])
yt4 = ([ypos(i) for i in 1:length(ylabels4)], ylabels4)
ylim4 = (0.4, ypos(length(ylabels4)) + 0.6)
xlim4 = (80.0, 6e5)

f4 = Figure(size = (406, 70 + 15 * length(ylabels4)), figure_padding = (2, 6, 2, 2))
axs4 = Axis[]
for (j, (pop, plab)) in enumerate(POPS)
    ax = Axis(f4[1, j], title = plab, xscale = log10, yreversed = true, yticks = yt4,
              xticks = ([1e2, 1e3, 1e4, 1e5], ["100", "1K", "10K", "100K"]),
              limits = (xlim4, ylim4), ygridvisible = false)
    j > 1 && hideydecorations!(ax)
    vspan!(ax, xlim4[1], PRIOR_SIZE[1], color = WASH)               # outside the prior support
    vspan!(ax, PRIOR_SIZE[2], xlim4[2], color = WASH)
    hlines!(ax, length(MODELS) + 0.4, color = AXISC, linewidth = 0.5)
    for r in eachrow(fig4[fig4.population .== pop, :])
        y = ypos(r.row)
        if r.kind == "model"
            md = MODELS[r.row]
            if flagged(md.cfg)      # out of distribution: grey, dashed, so the extrapolation doesn't read as an estimate
                linesegments!(ax, [r.lo95, r.hi95], [y, y], color = AXISC, linewidth = 1.0, linestyle = :dash)
                linesegments!(ax, [r.lo50, r.hi50], [y, y], color = AXISC, linewidth = 3.2)
                nbe!(ax, [r.median], [y], AXISC; ms = 5.2)
            else
                linesegments!(ax, [r.lo95, r.hi95], [y, y], color = md.col, linewidth = 1.0)
                linesegments!(ax, [r.lo50, r.hi50], [y, y], color = md.col, linewidth = 3.2)
                nbe!(ax, [r.median], [y], md.col; ms = 5.2)
            end
        else
            linesegments!(ax, [r.lo95, r.hi95], [y, y], color = INK2, linewidth = 1.0)
            isnan(r.lo50) || linesegments!(ax, [r.lo50, r.hi50], [y, y], color = INK2, linewidth = 3.2)
            exact!(ax, [r.median], [y]; ms = 5.2)
        end
    end
    push!(axs4, ax)
end
linkyaxes!(axs4...)
colgap!(f4.layout, 5)
Label(f4[2, 1:4], "Estimated size in 2011, with N = 10 million (log scale)", color = INK2, fontsize = 7,
      tellwidth = false, padding = (0, 0, 0, 0))
Legend(f4[3, 1:4],
       [[LineElement(color = INK2, linewidth = 1.0, points = Point2f[(0, 0.5), (1, 0.5)]),
         LineElement(color = INK2, linewidth = 3.2, points = Point2f[(0.25, 0.5), (0.75, 0.5)]),
         MarkerElement(marker = :circle, color = INK2, strokecolor = WHITE, strokewidth = 0.5, markersize = 5)],
        [LineElement(color = AXISC, linewidth = 1.0, linestyle = :dash, points = Point2f[(0, 0.5), (1, 0.5)]),
         MarkerElement(marker = :circle, color = AXISC, strokecolor = WHITE, strokewidth = 0.5, markersize = 5)],
        MarkerElement(marker = :diamond, color = INK2, markersize = 5),
        PolyElement(color = WASH)],
       ["Median, 50% and 95% intervals", "ESPHS out of distribution", "Scale-up and likelihood fits", "Outside the prior"],
       orientation = :horizontal, tellwidth = false, patchsize = (12, 7), nbanks = 2)
rowgap!(f4.layout, 1, 2); rowgap!(f4.layout, 2, 3)

save(joinpath(OUT, "fig4_sizes.pdf"), f4; pt_per_unit = 1)
save(joinpath(OUT, "fig4_sizes.png"), f4; px_per_unit = 4)
write_results(joinpath(OUT, "fig4_data.csv"), fig4)

# =================================================================================================
# Figure 3: model adequacy. Interim version, from the out-of-distribution check of 20_rwanda.jl:
#   (a) ESPHS's percentile among 1,000 prior predictive surveys in each ensemble member's learned
#       summary space (flagged above 0.99);
#   (b) the hand-crafted summaries whose two-sided prior predictive p-value is below 0.01.
# When results/loo/<primary>/back_estimates.csv has neural back estimates (scripts/23_loo.jl),
# fig3_loo is drawn as well: back estimate against published size for each known population.
# =================================================================================================
oodx = readres("rwanda", "ood_expert.csv")
MODELS3 = filter(md -> any(ood.config .== md.cfg) && any(oodx.config .== md.cfg), ALL_MODELS)
SUMMARY_LABELS = Dict("sd_log1p_dhat" => "S.d. of log degree", "log_mean_item6" => "Mean response, priests",
                      "heap5_ge10" => "Heaping, 10 or more", "concavity_slope" => "Reporting slope",
                      "resid_cor_mean" => "Mean correlation", "resid_cor_sd" => "Spread of correlations",
                      "resid_eig1" => "First eigenvalue", "resid_eig2" => "Second eigenvalue",
                      "resid_eig3" => "Third eigenvalue", "icc_resid_pooled" => "Cluster correlation",
                      "icc_log_degree" => "Cluster correlation, degree")
ext = oodx[in.(oodx.config, Ref([md.cfg for md in MODELS3])) .& (oodx.p .< 0.01), :]
xsum = sort(unique(ext.summary); by = s -> -count(==(s), ext.summary))          # most often extreme first
fig3 = DataFrame(panel = String[], model = String[], item = String[], value = Float64[])
f3 = Figure(size = (406, 150), figure_padding = (2, 6, 2, 2))
ylab3 = [md.label for md in MODELS3]
ax3a = Axis(f3[1, 1], title = "(a) Learned summary", yreversed = true, ygridvisible = false,
            yticks = (1:length(MODELS3), ylab3), limits = ((-0.02, 1.02), (0.4, length(MODELS3) + 0.6)),
            xticks = ([0, 0.5, 0.99], ["0", "0.5", "0.99"]), xlabel = "Percentile of ESPHS")
vlines!(ax3a, 0.99, color = INK2, linewidth = 0.6, linestyle = :dash)
for (i, md) in enumerate(MODELS3)
    o = ood[ood.config .== md.cfg, :]
    for (m, r) in enumerate(eachrow(o))
        y = i + (m - (nrow(o) + 1) / 2) * 0.12                                   # members side by side
        nbe!(ax3a, [r.percentile], [y], md.col; ms = 4.2)
        push!(fig3, ("a", md.cfg, "member $m", r.percentile))
    end
end
ax3b = Axis(f3[1, 2], title = "(b) Hand-crafted summaries outside the prior predictive range", yreversed = true,
            yticks = (1:length(MODELS3), ylab3), xticks = (1:length(xsum), [get(SUMMARY_LABELS, s, s) for s in xsum]),
            xticklabelrotation = π / 4, xticklabelsize = 6, limits = ((0.5, length(xsum) + 0.5), (0.4, length(MODELS3) + 0.6)),
            xgridvisible = false, ygridvisible = false)
hideydecorations!(ax3b)
for (i, md) in enumerate(MODELS3), (j, s) in enumerate(xsum)
    r = only(oodx[(oodx.config .== md.cfg) .& (oodx.summary .== s), :])
    hit = r.p < 0.01
    poly!(ax3b, Rect2f(j - 0.44, i - 0.42, 0.88, 0.84), color = hit ? md.col : WASH,
          strokecolor = WHITE, strokewidth = 0.5)
    push!(fig3, ("b", md.cfg, s, r.p))
end
colsize!(f3.layout, 1, Relative(0.3)); colgap!(f3.layout, 6)
save(joinpath(OUT, "fig3_adequacy.pdf"), f3; pt_per_unit = 1)
save(joinpath(OUT, "fig3_adequacy.png"), f3; px_per_unit = 4)
write_results(joinpath(OUT, "fig3_data.csv"), fig3)

const PRIMARY = "seqrecall_latent_vis_esphs_sd25"
loof = joinpath(RES, "loo", PRIMARY, "back_estimates.csv")
if isfile(loof) && any(startswith.(readres("loo", PRIMARY, "back_estimates.csv").estimator, "NBE"))
    loo = readres("loo", PRIMARY, "back_estimates.csv")
    fl = Figure(size = (406, 190), figure_padding = (2, 6, 2, 2))
    for (j, (kind, title)) in enumerate([("group", "Groups"), ("first name", "First names")])
        ax = Axis(fl[1, j], title = title, xscale = log10, yscale = log10, xlabel = "Published size",
                  ylabel = j == 1 ? "Back estimate" : "", aspect = 1)
        s = loo[loo.kind .== kind, :]
        lo, hi = 0.3 * minimum(s.truth), 3 * maximum(s.truth)
        lines!(ax, [lo, hi], [lo, hi], color = AXISC, linewidth = 0.6)
        for r in eachrow(s[s.estimator .== "NBE", :])
            linesegments!(ax, [r.truth, r.truth], [r.q025, r.q975], color = (ALL_MODELS[7].col, 0.5), linewidth = 1.0)
            nbe!(ax, [r.truth], [r.median], ALL_MODELS[7].col)
        end
        b = s[s.estimator .== "basic scale-up", :]
        exact!(ax, b.truth, b.median)
    end
    save(joinpath(OUT, "fig3_loo.pdf"), fl; pt_per_unit = 1)
    save(joinpath(OUT, "fig3_loo.png"), fl; px_per_unit = 4)
else
    println("Figure 3: no neural leave-one-out back estimates for $PRIMARY yet; drew the interim adequacy figure only")
end

# =================================================================================================
# Figure 5: what moves the estimates. Each point is the factor by which a component multiplies the
# NBE median size of a key population: the median under the model with the component over the
# median under the model without it. Final version: the primary model against each decomposition
# config (results/rwanda_decomposition/, from 20_rwanda.jl with RWANDA_OUT). Interim version, until
# then: the pairs of nested models already fitted (results/rwanda/).
# =================================================================================================
DECOMP = [("Hidden visibility shift", "seqrecall_latent_esphs_sd25"),          # (component, model without it)
          ("Barrier effects (a = ρ_d = 0)", "seqrecall_vis_esphs_sd25"),
          ("Community exposure", PRIMARY * "_no_communities"),
          ("Cluster-level degree", PRIMARY * "_no_cluster_degree"),
          ("Recall bias, visibility spread", PRIMARY * "_no_recall_bias"),
          ("Incomplete recall", PRIMARY * "_no_recall"),
          ("Counting or estimating, heaping", PRIMARY * "_no_switch"),
          ("Cluster-by-item reporting", PRIMARY * "_no_item_cluster"),
          ("Fatigue across the gap", PRIMARY * "_no_gap_fatigue")]
decf = joinpath(RES, "rwanda_decomposition", "neural_estimates.csv")
dne = isfile(decf) ? CSV.read(decf, DataFrame) : DataFrame(config = String[])
if any(dne.config .== PRIMARY)
    pairs5 = [(lab, PRIMARY, without) for (lab, without) in DECOMP if any(dne.config .== without)]
    src5 = dne; interim5 = false
else
    pairs5 = [("Hidden visibility shift,\ncombined model", "seqrecall_latent_vis_esphs", "seqrecall_latent_esphs"),
              ("Hidden visibility shift,\nresponse model", "seqrecall_vis_esphs", "seqrecall_esphs"),
              ("Barrier effects and\ncluster-level degree", "seqrecall_latent_vis_esphs", "seqrecall_vis_esphs")]
    src5 = ne; interim5 = true
    println("Figure 5: no decomposition results yet; drew the interim version from the nested models already fitted")
end
nbemed(d, cfg, pop) = only(d[(d.config .== cfg) .& (d.estimator .== "NBE") .& (d.parameter .== "log_$pop") .& (d.scale .== "size"), :median])
fig5 = DataFrame(component = String[], with = String[], without = String[], population = String[], factor = Float64[])
for (lab, w, wo) in pairs5, (pop, _) in POPS
    push!(fig5, (replace(lab, "\n" => " "), w, wo, pop, nbemed(src5, w, pop) / nbemed(src5, wo, pop)))
end
f5 = Figure(size = (406, 40 + 16 * length(pairs5)), figure_padding = (2, 6, 2, 2))
xl5 = (min(0.5, 0.7 * minimum(fig5.factor)), max(35.0, 1.4 * maximum(fig5.factor)))
axs5 = Axis[]
for (j, (pop, plab)) in enumerate(POPS)
    ax = Axis(f5[1, j], title = plab, xscale = log10, yreversed = true, ygridvisible = false,
              yticks = (1:length(pairs5), first.(pairs5)), limits = (xl5, (0.4, length(pairs5) + 0.6)),
              xticks = ([1, 3, 10], ["1", "3", "10"]))        # inner ticks only, so labels don't meet across panels
    j > 1 && hideydecorations!(ax)
    vlines!(ax, 1.0, color = AXISC, linewidth = 0.6)
    s = fig5[fig5.population .== pop, :]
    for (i, r) in enumerate(eachrow(s))
        linesegments!(ax, [1.0, r.factor], [i, i], color = (ALL_MODELS[7].col, 0.5), linewidth = 1.0)
        nbe!(ax, [r.factor], [i], ALL_MODELS[7].col; ms = 5.0)
    end
    push!(axs5, ax)
end
colgap!(f5.layout, 5)
Label(f5[2, 1:4], "Factor by which the component multiplies the estimated size (log scale)", color = INK2,
      fontsize = 7, tellwidth = false, padding = (0, 0, 0, 0))
rowgap!(f5.layout, 1, 2)
save(joinpath(OUT, interim5 ? "fig5_decomposition_interim.pdf" : "fig5_decomposition.pdf"), f5; pt_per_unit = 1)
save(joinpath(OUT, interim5 ? "fig5_decomposition_interim.png" : "fig5_decomposition.png"), f5; px_per_unit = 4)
write_results(joinpath(OUT, interim5 ? "fig5_data_interim.csv" : "fig5_data.csv"), fig5)

# =================================================================================================
# Prior predictive figure
# =================================================================================================
# The models of the prior predictive check (scripts/02_prior_predictive.jl). There the response
# model has h = 0 and s_τ ~ U(0, 1), and the combined model the informative visibility prior and
# s_τ ~ U(0, 1.5), as in its main config. Intervals are drawn in one colour: the y axis names the model.
pp = readres("prior_predictive", "summary.csv")
PP_MODELS = [("standard_binomial", "Random degree"), ("sbm", "Stochastic block"),
             ("clustered_blocks", "Clustered"), ("clustered_latent", "Clustered, latent space"),
             ("recall_subset", "Recall"), ("seqrecall", "Response"),
             ("seqrecall_latent", "Combined, visibility prior")]
PP_STATS = [("icc_pooled", "Cluster correlation", identity),
            ("sd_offdiag_cor", "Spread of correlations", identity),
            ("eig2_share", "Second eigenvalue", identity),
            ("eig3_share", "Third eigenvalue", identity),
            ("concavity_slope", "Reporting slope", identity),
            ("heap_share5_10plus", "Heaped share", identity),
            ("heap_index", "Heaping index", Makie.pseudolog10),
            ("mean_dispersion", "Overdispersion", Makie.pseudolog10),
            ("pos_slope_excess_zero", "Position, zeros", identity),
            ("pos_slope_mean_resid", "Position, residual", identity),
            ("known_zero_rate", "Zero rate", identity),
            ("mean_log1p_total", "Log(1 + row total)", identity)]
PP_LOGTICKS = Dict("heap_index" => ([1, 10, 100], ["1", "10", "100"]),
                   "mean_dispersion" => ([1, 3, 10, 30], ["1", "3", "10", "30"]))
for (m, _) in PP_MODELS
    any(pp.model .== m) || error("prior predictive summary has no model $m")
end
ppd = pp[in.(pp.model, Ref(first.(PP_MODELS))) .& in.(pp.statistic, Ref(first.(PP_STATS))), :]
PPCOL = colorant"#257de0"
ncol = 4
fpp = Figure(size = (406, 330), figure_padding = (2, 6, 2, 2))
for (j, (st, title, sc)) in enumerate(PP_STATS)
    r, c = fldmod1(j, ncol)
    sub = pp[pp.statistic .== st, :]
    ax = Axis(fpp[r, c], title = title, titlesize = 6.5, xscale = sc, yreversed = true,
              yticks = (1:length(PP_MODELS), last.(PP_MODELS)), ygridvisible = false,
              xticks = get(PP_LOGTICKS, st, LinearTicks(3)),
              limits = (nothing, (0.4, length(PP_MODELS) + 0.6)), xticklabelsize = 6)
    c > 1 && hideydecorations!(ax)
    for (i, (m, _)) in enumerate(PP_MODELS)
        q = only(sub[sub.model .== m, :])
        linesegments!(ax, [q.q025, q.q975], [i, i], color = (PPCOL, 0.45), linewidth = 1.0)
        linesegments!(ax, [q.q25, q.q75], [i, i], color = PPCOL, linewidth = 3.0)
        scatter!(ax, [q.q50], [i]; color = PPCOL, markersize = 4.2, strokecolor = WHITE, strokewidth = 0.5)
    end
    vlines!(ax, first(sub.observed), color = INK, linewidth = 0.9)
end
colgap!(fpp.layout, 6); rowgap!(fpp.layout, 6)
Legend(fpp[4, 1:ncol],
       [[LineElement(color = (PPCOL, 0.45), linewidth = 1.0, points = Point2f[(0, 0.5), (1, 0.5)]),
         LineElement(color = PPCOL, linewidth = 3.0, points = Point2f[(0.25, 0.5), (0.75, 0.5)]),
         MarkerElement(marker = :circle, color = PPCOL, strokecolor = WHITE, strokewidth = 0.5, markersize = 4.6)],
        LineElement(color = INK, linewidth = 0.9, points = Point2f[(0.5, 0), (0.5, 1)])],
       ["Prior predictive median, 50% and 95% intervals", "ESPHS"],
       orientation = :horizontal, tellwidth = false, patchsize = (12, 7))
save(joinpath(OUT, "fig_prior_predictive.pdf"), fpp; pt_per_unit = 1)
save(joinpath(OUT, "fig_prior_predictive.png"), fpp; px_per_unit = 4)
write_results(joinpath(OUT, "fig_prior_predictive_data.csv"), ppd)

# -------------------------------------------------------------------------------------------------
# Supplement Tables S3.x (tab:pp1, tab:pp2): 95% prior predictive intervals of all 15 statistics,
# written as LaTeX rows to tab_prior_predictive.tex and pasted into aoas_supplement.tex.
PP_TAB_STATS = [("icc_pooled", "Intra-cluster correlation"), ("mean_offdiag_cor", "Mean of correlations"),
                ("sd_offdiag_cor", "S.d.\\ of correlations"), ("eig1_share", "First eigenvalue share"),
                ("eig2_share", "Second eigenvalue share"), ("eig3_share", "Third eigenvalue share"),
                ("concavity_slope", "Reporting slope"), ("heap_share5_10plus", "Share \$\\ge 10\$ at a multiple of 5"),
                ("heap_share10_20plus", "Share \$\\ge 20\$ at a multiple of 10"), ("heap_index", "Heaping index"),
                ("mean_dispersion", "Mean overdispersion"), ("pos_slope_mean_resid", "Position slope, residual"),
                ("pos_slope_excess_zero", "Position slope, zeros"), ("known_zero_rate", "Zero rate, known items"),
                ("mean_log1p_total", "Mean \$\\log(1 + \\text{row total})\$")]
PP_TAB_PARTS = [["standard_binomial", "sbm", "clustered_blocks", "clustered_latent"],
                ["recall_subset", "seqrecall", "seqrecall_latent"]]
PP_TAB_NAMES = Dict("standard_binomial" => "Random degree", "sbm" => "Stochastic block",
                    "clustered_blocks" => "Clustered", "clustered_latent" => "Clustered, latent",
                    "recall_subset" => "Recall", "seqrecall" => "Response", "seqrecall_latent" => "Combined")
fmt_tex(x) = abs(x) >= 100 ? @sprintf("%.0f", x) : abs(x) >= 10 ? @sprintf("%.1f", x) :
             abs(x) >= 1 ? @sprintf("%.2f", x) : @sprintf("%.3f", x)
open(joinpath(OUT, "tab_prior_predictive.tex"), "w") do io
    println(io, "% Generated by scripts/30_paper_figures.jl from results/prior_predictive/summary.csv.")
    println(io, "% Bold intervals exclude the ESPHS value (covered_95 = false).")
    for (part, models) in enumerate(PP_TAB_PARTS)
        println(io, "% part ", part)
        println(io, "Statistic & ESPHS & ", join([PP_TAB_NAMES[m] for m in models], " & "), " \\\\")
        println(io, "\\hline")
        for (st, lab) in PP_TAB_STATS
            sub = pp[pp.statistic .== st, :]
            cells = map(models) do m
                q = only(sub[sub.model .== m, :])
                iv = "[" * fmt_tex(q.q025) * ", " * fmt_tex(q.q975) * "]"
                q.covered_95 ? "\$" * iv * "\$" : "\$\\mathbf{" * iv * "}\$"
            end
            println(io, lab, " & \$", fmt_tex(first(sub.observed)), "\$ & ", join(cells, " & "), " \\\\")
        end
    end
end

println("wrote ", OUT)
