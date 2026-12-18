# The cross-arm visibility prior: h_k estimated from the Standard arm of ESPHS only, for models
# fitted to the Meal arm (the public file). Households were randomised between the two arms, so
# no scale-up response of the arm being fitted is used in its prior. The prior of
# scripts/04_visibility_probe.jl (results/visibility/h_prior.csv) is computed from the Meal arm's
# own hidden-population responses f_k, which the model then fits a second time.
#
#   julia --project=. scripts/07_visibility_cross_arm.jl
#
# Reads results/visibility/h_estimates.csv (scripts/04_visibility_probe.jl) and the DHS microdata
# (both arms, for the curve residuals). Writes results/visibility/h_prior_cross_arm.csv, read by
# `hidden_shift = "visibility_prior_cross_arm"`.
#
# Prior for each hidden population k: Normal(mean, sd²) with
#   mean = the Standard-arm estimate of the primary variant (don't know excluded, curve-adjusted;
#          past 12 months for sex workers and clients, ever for MSM and IDU), as in h_prior.csv;
#   sd² = sampling² + variant² + s_τ² + transfer², where
#     sampling = the cluster-bootstrap sd of that estimate, or 1/sqrt(yes count) when the
#                bootstrap is undefined (too few yeses; the Poisson approximation, which gives
#                0.14 for Meal sex workers against a bootstrap sd of 0.14),
#     variant  = the spread of the Standard-arm estimates across the variants (don't-know rule,
#                time frame, curve adjustment),
#     s_τ      = the scatter of the Standard arm's known populations about its reporting curve
#                (the anchor's own deviation),
#     transfer = the sd across the 22 known populations of the difference between their
#                residuals about the two arms' reporting curves: how much an item's visibility
#                differs between the definitions of knowing. It uses the Meal arm's
#                known-population responses only, never its hidden-population responses.

using NeuralNSUM, CSV, DataFrames, Statistics

V = joinpath(@__DIR__, "..", "results", "visibility")
est = CSV.read(joinpath(V, "h_estimates.csv"), DataFrame)
primary_tf = Dict("sex.workers" => "past12", "clients" => "past12", "msm" => "ever", "idu" => "ever")

data_m, _ = load_esphs_dhs(version = :meal)
data_s, _ = load_esphs_dhs(version = :standard)
data_m.design.known_names == data_s.design.known_names || error("arms differ in their known populations")
rm_ = concavity(data_m; nboot = 1).resid
rs_ = concavity(data_s; nboot = 1).resid
s_tau = std(rs_)
transfer = std(rs_ .- rm_)

rows = map(["sex.workers", "msm", "idu", "clients"]) do pop
    sel = (est.version .== "standard") .& (est.population .== pop)
    m = est[sel .& (est.timeframe .== primary_tf[pop]) .& (est.dk .== "exclude") .& (est.curve .== true), :][1, :]
    variant = std(filter(isfinite, est[sel, :h]))
    sampling = isfinite(m.boot_sd) ? m.boot_sd : 1 / sqrt(max(m.n_yes, 1))
    sd = sqrt(sampling^2 + variant^2 + s_tau^2 + transfer^2)
    (population = pop, timeframe = primary_tf[pop], n_yes = m.n_yes, h_primary = m.h,
     sampling_sd = sampling, sampling_from_bootstrap = isfinite(m.boot_sd), variant_sd = variant,
     s_tau = s_tau, transfer_sd = transfer, prior_mean = m.h, prior_sd = sd)
end
prior = DataFrame(rows)
# the pooled alternative, from sex workers and clients, as in scripts/04_visibility_probe.jl
pool = prior[in.(prior.population, Ref(["sex.workers", "clients"])), :]
pm = sum(pool.prior_mean ./ pool.prior_sd .^ 2) / sum(1 ./ pool.prior_sd .^ 2)
psd = sqrt(1 / sum(1 ./ pool.prior_sd .^ 2) + var(pool.prior_mean))
prior.alt_pooled_mean .= pm
prior.alt_pooled_sd .= sqrt(psd^2 + s_tau^2 + 0.5^2)
write_results(joinpath(V, "h_prior_cross_arm.csv"), prior)
show(prior[:, [:population, :n_yes, :prior_mean, :sampling_sd, :variant_sd, :s_tau, :transfer_sd, :prior_sd]], allrows = true)
println()
