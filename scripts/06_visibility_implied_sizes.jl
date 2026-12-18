# The sizes of the hidden populations that the section 5 probe module implies on its own.
#
# The curve adjustment of the visibility prior (scripts/04_visibility_probe.jl) uses
#   h_k(curve) − h_k(no curve) = ψ log(p_k / p_smoke),  with p_k / p_smoke ≈ g_k / π_smoke,
# where g_k and π_smoke are the shares of the same named alters assessed as members of k and as
# women who smoke. So exp{(h_curve − h_nocurve) / ψ} recovers g_k / π_smoke, and the implied size is
# N_smoke · g_k / π_smoke. Because the prior mean of h_k is computed from the ARD rate f_k of the
# hidden population, f_k largely cancels from the posterior of p_k under a model with this prior,
# whose median for a well-informed population should then be close to this implied size
# (paper Section 6.1).
#
#   julia --project=. scripts/06_visibility_implied_sizes.jl
#
# Reads results/visibility/h_estimates.csv and h_auxiliary.csv (Meal, don't know excluded, the
# primary timeframe of h_prior.csv). Writes results/visibility/implied_sizes.csv.

using CSV, DataFrames, NeuralNSUM

root = joinpath(@__DIR__, "..")
V = joinpath(root, "results", "visibility")
est = CSV.read(joinpath(V, "h_estimates.csv"), DataFrame)
aux = CSV.read(joinpath(V, "h_auxiliary.csv"), DataFrame)
pri = CSV.read(joinpath(V, "h_prior.csv"), DataFrame)
ψ = only(aux[(aux.version .== "meal") .& (aux.quantity .== "ψ"), :estimate])
kp = CSV.read(joinpath(root, "data", "networkreporting_knownpop.csv"), DataFrame)
N_smoke = only(kp[kp[!, 1] .== "woman.smoke", 2])

rows = NamedTuple[]
for r in eachrow(pri)
    sel = (est.version .== "meal") .& (est.population .== r.population) .&
          (est.timeframe .== r.timeframe) .& (est.dk .== "exclude")
    hc = only(est[sel .& (est.curve .== true), :h]); hn = only(est[sel .& (est.curve .== false), :h])
    ratio = exp((hc - hn) / ψ)
    push!(rows, (population = r.population, timeframe = r.timeframe, n_yes = r.n_yes,
                 h_curve = hc, h_nocurve = hn, psi = ψ, ratio_to_smoke = ratio,
                 implied_size = ratio * N_smoke, N_smoke = N_smoke))
end
df = DataFrame(rows)
write_results(joinpath(V, "implied_sizes.csv"), df)
show(df[:, [:population, :timeframe, :n_yes, :ratio_to_smoke, :implied_size]], allrows = true); println()
