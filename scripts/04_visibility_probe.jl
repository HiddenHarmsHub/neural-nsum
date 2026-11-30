# An empirical prior for the hidden-population visibility shift h, from the DHS
# section 5 probe alters ("name cards").
#
#   julia --project=. -t 8 scripts/04_visibility_probe.jl
#   NBOOT=500 julia ...         (quicker)
#
# Idea
# ----
# ARD gives, for each population k, the share of respondents' networks reported
# as being in k: f_k = Σ_i w_i y_ik / Σ_i w_i d_i. The probe alters give, for a
# specific named person, a direct yes/no/don't-know assessment of the same
# behaviours, and of smoking. "Women who smoke" is also an ARD known population
# (q205), asked about the same female probe alters. So the double ratio
#
#   D_k = (f_k / f_smoke) / (g_k / π_smoke)
#
# compares how much ARD under-reports k against a per-person assessment,
# relative to a known population. g_k is the probe-implied share of the network
# in k, and π_smoke is the share of female probe alters who smoke. In D_k, the
# respondents' degrees, the degree ratio (which affects ARD and probe alters
# alike) and the card-name sampling cancel.
#
# Under SeqRecallNSUM, log τ_k = −ψ log(p_k/p_ref) + h_k for a hidden k. If the
# reporting curve is part of ARD reporting,
#   h_k = log D_k + ψ log(p_k / p_smoke),   with p_k / p_smoke ≈ g_k / π_smoke.
# If the curve is instead part of network structure (the degree ratio), it
# cancels in D_k and h_k = log D_k. Both are reported: the "curve" variants.
#
# Men-only behaviours (MSM, clients) need the male/female network share ratio
# r = s_M/s_F. It is estimated from the 6 male and 6 female ARD name items,
# which have known sizes, and the census sex ratio:
#   r = (f_male names / f_female names) · (Σ p_female names / Σ p_male names) · (N_M / N_F).
# Then g_k = r·π_k,men + π_k,women, in units of the female network share.
#
# Variants: "don't know" excluded / treated as no / treated as yes; "ever" vs
# past 12 months; curve adjustment on/off. Uncertainty comes from a cluster
# bootstrap (respondents and their probe alters resampled together by cluster),
# with weights qweight.
#
# Outputs, in results/visibility/:
#   h_estimates.csv   every variant × population × version: estimate, bootstrap interval, sd, yes counts
#   h_prior.csv       the recommended prior per hidden population (Normal on h_k)
#   h_estimates.png   dot-and-interval figure
#   summary.md

using NeuralNSUM, Random, Statistics, DataFrames, Printf
using CairoMakie

const SEED  = 20261203
const NBOOT = parse(Int, get(ENV, "NBOOT", "2000"))
const SEX_RATIO = 0.93   # N_M / N_F, Rwanda 2012 census (5.06M men / 5.45M women). An assumption; it enters log r additively.
const OUT = joinpath(@__DIR__, "..", "results", "visibility")
mkpath(OUT)

const MALE_NAMES = ["nsengimana", "twahirwa", "nsabimana", "ndayambaje", "bizimana", "ndagijimana"]
const FEMALE_NAMES = ["murekatete", "mukandekezi", "mukamana", "nyiraneza", "nyirahabimana", "mukandayisenga"]

# hidden population → (ARD column, probe behaviour, which alter sexes count)
const TARGETS = [("sex.workers", :sell, (:female,)), ("clients", :buy, (:male,)),
                 ("msm", :msm, (:male,)), ("idu", :inject, (:male, :female))]
const TIMEFRAMES = (:ever, :past12)
const DKRULES = (:exclude, :as_no, :as_yes)

# Prepare one version: ARD matrix, weights and clusters, and probe alters with numeric codes.
function prepare(version)
    data, s = load_esphs_dhs(version = version)
    pa = probe_alters(s; version)
    cols = vcat(data.design.known_names, data.design.hidden_names)
    idx(c) = findfirst(==(c), cols)
    (; version, data, Y = data.Y, w = data.design.weights, cl = data.design.cluster,
       p = data.design.p_known, Kk = K_known(data.design), idx,
       pa, pa_cl = pa.cluster, pa_w = pa.weight)
end

# yes and total under a "don't know" rule, weighted
function probe_share(st::AbstractVector{Symbol}, w::AbstractVector, rule::Symbol)
    yes = sum(w[st .== :yes]; init = 0.0); no = sum(w[st .== :no]; init = 0.0); dk = sum(w[st .== :dk]; init = 0.0)
    rule === :exclude ? yes / (yes + no) : rule === :as_no ? yes / (yes + no + dk) : (yes + dk) / (yes + no + dk)
end

# All estimates for one (re)sample. `ri` and `ai` are row indices into the ARD and probe tables.
function estimates(P, ri, ai)
    Y = view(P.Y, ri, :); w = P.w[ri]
    tot(c) = sum(w .* Y[:, P.idx(c)])
    f_smoke = tot("woman.smoke")
    # male/female network share ratio from the name items
    r = (sum(tot, MALE_NAMES) / sum(tot, FEMALE_NAMES)) *
        (sum(P.p[P.idx(n)] for n in FEMALE_NAMES) / sum(P.p[P.idx(n)] for n in MALE_NAMES)) * SEX_RATIO
    pa = view(P.pa, ai, :); pw = P.pa_w[ai]
    fem = pa.alter_sex .== :female
    sm = pa.smoker
    okf = fem .& .!ismissing.(sm)
    π_smoke = sum(pw[okf] .* sm[okf]) / sum(pw[okf])
    # reporting-curve slope ψ = 1 − concavity slope on the known populations (unweighted, as in G1)
    Yk = Y[:, 1:P.Kk]
    lm = log.(vec(mean(Yk; dims = 1)) .+ 1e-12); lp = log.(P.p)
    ψ = 1 - cov(lp, lm) / var(lp)
    out = NamedTuple[]
    for (pop, beh, sexes) in TARGETS, tf in TIMEFRAMES, rule in DKRULES
        col = Symbol(beh, tf === :ever ? "_ever" : "_12m")
        g = 0.0
        for sx in sexes
            sel = (pa.alter_sex .== sx) .& (pa[!, col] .!= :missing)
            share = probe_share(pa[sel, col], pw[sel], rule)
            g += sx === :male ? r * share : share
        end
        logD = log(tot(pop) / f_smoke) - log(g / π_smoke)
        lp_ratio = log(g / π_smoke)
        for curve in (false, true)
            push!(out, (population = pop, timeframe = tf, dk = rule, curve = curve,
                        h = curve ? logD + ψ * lp_ratio : logD))
        end
    end
    out, (; r, ψ, π_smoke)
end

function run(version)
    P = prepare(version)
    est, aux = estimates(P, 1:size(P.Y, 1), 1:nrow(P.pa))
    clusters = unique(P.cl)
    rows_by_cl = Dict(c => findall(==(c), P.cl) for c in clusters)
    alters_by_cl = Dict(c => findall(==(c), P.pa_cl) for c in clusters)
    boots = Matrix{Float64}(undef, NBOOT, length(est))
    auxb = Matrix{Float64}(undef, NBOOT, 3)
    Threads.@threads for b in 1:NBOOT
        rng = Xoshiro(SEED + b + (version === :meal ? 0 : 10^6))
        draw = rand(rng, clusters, length(clusters))
        ri = reduce(vcat, (rows_by_cl[c] for c in draw))
        ai = reduce(vcat, (alters_by_cl[c] for c in draw))
        e, a = estimates(P, ri, ai)
        boots[b, :] .= getfield.(e, :h)
        auxb[b, :] .= (a.r, a.ψ, a.π_smoke)
    end
    # raw yes counts, for judging how much a row can carry
    nyes = Dict{Tuple{String, Symbol}, Int}()
    for (pop, beh, sexes) in TARGETS, tf in TIMEFRAMES
        col = Symbol(beh, tf === :ever ? "_ever" : "_12m")
        nyes[(pop, tf)] = count((P.pa[!, col] .== :yes) .& in.(P.pa.alter_sex, Ref(sexes)))
    end
    df = DataFrame(map(enumerate(est)) do (j, e)
        v = filter(isfinite, boots[:, j])
        q(x) = length(v) < 0.9NBOOT ? NaN : quantile(v, x)    # undefined when most replicates have no yeses
        merge((version = String(version),), e,
              (boot_q025 = q(0.025), boot_q975 = q(0.975), boot_sd = length(v) < 0.9NBOOT ? NaN : std(v),
               boot_nonfinite = NBOOT - length(v), n_yes = nyes[(e.population, e.timeframe)]))
    end)
    aux_df = DataFrame(version = String(version), quantity = ["r = s_M/s_F", "ψ", "π_smoke (female alters)"],
                       estimate = [aux.r, aux.ψ, aux.π_smoke],
                       boot_q025 = [quantile(auxb[:, j], 0.025) for j in 1:3],
                       boot_q975 = [quantile(auxb[:, j], 0.975) for j in 1:3])
    df, aux_df
end

println("Cluster bootstrap, $NBOOT replicates per version…")
res = [run(v) for v in (:meal, :standard)]
est = vcat(first.(res)...)
aux = vcat(last.(res)...)
cfg = Dict(:nboot => NBOOT, :sex_ratio => SEX_RATIO, :weights => "qweight", :anchor => "woman.smoke (q205) vs probe smoker",
           :names_male => join(MALE_NAMES, ","), :names_female => join(FEMALE_NAMES, ","))
write_results(joinpath(OUT, "h_estimates.csv"), est; seed = SEED, config = cfg)
write_results(joinpath(OUT, "h_auxiliary.csv"), aux; seed = SEED, config = cfg)

# ---- residual scatter of known populations about the reporting curve (s_τ) ------
data_meal, _ = load_esphs_dhs(version = :meal)
fit = concavity(data_meal; nboot = 1)
s_tau = std(fit.resid)

# ---- recommended prior --------------------------------------------------------------
# Primary variant: "don't know" excluded, curve-adjusted, past 12 months for FSW and
# clients (closest to the ARD wording), ever for MSM and IDU (too few 12-month yeses).
# The Meal version matches the public file. The sd combines:
#   bootstrap sd (primary variant)
#   + the spread across variants (DK rule × curve × timeframe × version)
#   + s_τ (the smoking anchor's own deviation from the curve)
# Rows with fewer than 10 yeses are flagged as weakly informed. They still use
# their own estimate: their large variant spread (curve on/off matters most for
# the rarest populations) enters the sd. The pooled FSW/clients prior is
# reported alongside as an alternative. It is not the default, because for
# MSM and IDU the probe data point to lower visibility than FSW/clients.
# Borrowing the pooled value would let the reporting curve inflate their
# visibility several-fold.
primary_tf = Dict("sex.workers" => :past12, "clients" => :past12, "msm" => :ever, "idu" => :ever)
prior = DataFrame(map(TARGETS) do (pop, _, _)
    m = est[(est.population .== pop) .& (est.version .== "meal") .& (est.timeframe .== primary_tf[pop]) .&
            (est.dk .== :exclude) .& est.curve, :][1, :]
    allv = filter(isfinite, est[est.population .== pop, :h])
    spread = std(allv)
    sd = sqrt((isfinite(m.boot_sd) ? m.boot_sd^2 : 0.0) + spread^2 + s_tau^2)
    (population = pop, timeframe = String(primary_tf[pop]), n_yes = m.n_yes, h_primary = m.h,
     boot_sd = m.boot_sd, variant_sd = spread, s_tau = s_tau, prior_mean = m.h, prior_sd = sd,
     informative = m.n_yes >= 10 && m.boot_nonfinite == 0 && isfinite(m.boot_sd))
end)
pool = prior[prior.informative, :]
pooled_mean = sum(pool.prior_mean ./ pool.prior_sd .^ 2) / sum(1 ./ pool.prior_sd .^ 2)
pooled_sd = sqrt(1 / sum(1 ./ pool.prior_sd .^ 2) + var(pool.prior_mean))   # between-population spread added
prior.alt_pooled_mean .= pooled_mean
prior.alt_pooled_sd .= sqrt(pooled_sd^2 + s_tau^2 + 0.5^2)   # + 0.5 for borrowing across populations
write_results(joinpath(OUT, "h_prior.csv"), prior; seed = SEED, config = merge(cfg, Dict(:s_tau => s_tau)))

# ---- figure ---------------------------------------------------------------------
const BLUE, ORANGE, GRAY, INK, INK2 = colorant"#257de0", colorant"#f47230", colorant"#9c9c9c", colorant"#191919", colorant"#666666"
set_theme!(Theme(fontsize = 12, textcolor = INK,
                 Axis = (ygridvisible = false, xgridcolor = (:black, 0.06), topspinevisible = false,
                         rightspinevisible = false, xticklabelcolor = INK2, yticklabelcolor = INK2,
                         spinewidth = 0.8, titlealign = :left, titlesize = 13)))
fig = Figure(size = (1300, 620))
Label(fig[0, 1:4], "Visibility shift h_k (log scale; 0 = hidden population reported like a known one on the curve). Dots: estimate; lines: 95% cluster bootstrap. Blue = Meal, orange = Standard; filled = curve-adjusted.",
      halign = :left, color = INK2, fontsize = 12)
labs = String[]
for (j, (pop, _, _)) in enumerate(TARGETS)
    ax = Axis(fig[1, j], title = pop, xlabel = "h", yreversed = true, yticklabelsvisible = j == 1)
    sub = est[est.population .== pop, :]
    ylabs = String[]
    y = 0
    for tf in TIMEFRAMES, rule in DKRULES
        y += 1
        push!(ylabs, "$(tf), DK $(rule)")
        for (vi, (v, col)) in enumerate((("meal", BLUE), ("standard", ORANGE))), curve in (false, true)
            r = sub[(sub.version .== v) .& (sub.timeframe .== tf) .& (sub.dk .== rule) .& (sub.curve .== curve), :][1, :]
            yy = y + (vi - 1.5) * 0.36 + (curve ? 0.09 : -0.09)
            isfinite(r.boot_q025) && lines!(ax, [r.boot_q025, r.boot_q975], [yy, yy], color = (col, 0.5), linewidth = 1.5)
            scatter!(ax, [r.h], [yy], color = curve ? col : :white, strokecolor = col, strokewidth = 1.5, markersize = 7)
        end
    end
    pr = prior[prior.population .== pop, :][1, :]
    vspan!(ax, pr.prior_mean - 2pr.prior_sd, pr.prior_mean + 2pr.prior_sd, color = (GRAY, 0.15))
    vlines!(ax, 0, color = INK2, linewidth = 0.8)
    ax.yticks = (1:length(ylabs), ylabs)
    pop in ("msm", "idu") ? xlims!(ax, -7, 3) : xlims!(ax, -3, 1.5)
end
Label(fig[2, 1:4], "Gray band: recommended prior ±2 sd. MSM and IDU have fewer than 10 yeses (weakly informed); their curve on/off spread is in the sd.",
      halign = :left, color = INK2, fontsize = 11)
save(joinpath(OUT, "h_estimates.png"), fig; px_per_unit = 1.5)

# ---- report --------------------------------------------------------------------------
f2(x) = @sprintf("%.2f", x)
open(joinpath(OUT, "summary.md"), "w") do io
    println(io, "# Hidden-population visibility h from the section 5 probe alters\n")
    println(io, "Generated by `scripts/04_visibility_probe.jl`, commit `$(git_commit())`, seed $SEED, $NBOOT cluster-bootstrap replicates per version. Data: DHS microdata (data/DHS, not in git), weighted by qweight.\n")
    println(io, "**Estimand.** h_k = log τ_k − (reporting curve at p_k): how much less (h < 0) or more (h > 0) the hidden population k is reported in ARD than a known population of the same size, after calibrating ARD against a direct per-person assessment of the same alters. The anchor is women who smoke (ARD item q205, known size; probe attribute \"smoker\" for the same female alters).\n")
    println(io, "## Auxiliary quantities\n")
    println(io, "| version | quantity | estimate | 95% bootstrap |")
    println(io, "|---|---|---|---|")
    for r in eachrow(aux)
        println(io, "| $(r.version) | $(r.quantity) | $(f2(r.estimate)) | [$(f2(r.boot_q025)), $(f2(r.boot_q975))] |")
    end
    println(io, "\ns_τ (residual sd of the 22 known populations about the reporting curve, Meal) = $(f2(s_tau)).\n")
    println(io, "## Primary variant (DK excluded, curve-adjusted)\n")
    println(io, "| population | timeframe | version | n yes | h | 95% bootstrap |")
    println(io, "|---|---|---|---|---|---|")
    for pop in first.(TARGETS), v in ("meal", "standard")
        r = est[(est.population .== pop) .& (est.version .== v) .& (est.timeframe .== primary_tf[pop]) .&
                (est.dk .== :exclude) .& est.curve, :][1, :]
        println(io, "| $pop | $(r.timeframe) | $v | $(r.n_yes) | $(f2(r.h)) | [$(f2(r.boot_q025)), $(f2(r.boot_q975))] |")
    end
    println(io, "\n## Sensitivity to the variant (Meal)\n")
    println(io, "| population | timeframe | DK rule | h (no curve) | h (curve-adjusted) |")
    println(io, "|---|---|---|---|---|")
    for pop in first.(TARGETS), tf in TIMEFRAMES, rule in DKRULES
        s = est[(est.population .== pop) .& (est.version .== "meal") .& (est.timeframe .== tf) .& (est.dk .== rule), :]
        println(io, "| $pop | $tf | $rule | $(f2(s.h[.!s.curve][1])) | $(f2(s.h[s.curve][1])) |")
    end
    println(io, "\n## Recommended prior: h_k ~ Normal(mean, sd)\n")
    println(io, "| population | n yes | mean | sd | basis | alternative: pooled FSW/clients |")
    println(io, "|---|---|---|---|---|---|")
    for r in eachrow(prior)
        println(io, "| $(r.population) | $(r.n_yes) | $(f2(r.prior_mean)) | $(f2(r.prior_sd)) | own estimate (Meal, $(r.timeframe))$(r.informative ? "" : ", **weakly informed**") | N($(f2(r.alt_pooled_mean)), $(f2(r.alt_pooled_sd))) |")
    end
    println(io, "\nThe sd adds the bootstrap sd, the spread across all variants and both versions, and s_τ for the anchor's own deviation from the curve.\n")
    println(io, "## Assumptions and caveats\n")
    println(io, "- **Probe transmission.** The probe answers have their own transmission error: a respondent may say \"no\" for an alter whose behaviour they don't know. h is therefore relative to per-person assessment, not to truth. If probe transmission is incomplete, the true ARD visibility is lower still, so h is an upper bound in that sense. The DK-as-yes variant is the most generous to awareness.")
    println(io, "- **Representativeness of probe alters.** They are people with the names on the cards. The best-known and second-best-known alters are closer ties than a random alter, so they are more likely to have their behaviour known.")
    println(io, "- **Wording.** The ARD items (\"female sex workers\", \"clients of sex workers\", \"men who have sex with men\", \"drug users\") differ from the probe behaviours (sold sex, paid for sex, sex with men, injected drugs; ever or past 12 months). IDU is the weakest match: ARD asks about drug users, the probe about injecting.")
    println(io, "- **Sex ratio.** The male/female network ratio r comes from the ARD name items and the census sex ratio $(SEX_RATIO). It affects only the men-only populations, additively in log r.")
    println(io, "- **The reporting curve.** Whether the curve belongs to ARD reporting or to network structure is not identified; the curve on/off spread is in the prior sd.")
end
println(read(joinpath(OUT, "summary.md"), String))
