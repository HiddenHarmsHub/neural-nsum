# Smoke test of the HMC baseline on one small, well-specified data set.
#   julia --project=. -t 4 scripts/smoke_hmc.jl
using NeuralNSUM, Random, DataFrames
include(joinpath(@__DIR__, "..", "baselines", "hmc_standard.jl"))

rng = Xoshiro(20261130)
prior = default_sim_prior()
design = toy_design(n = 60)
θ = sample_theta(prior, rng)
data = simulate_data(StandardNSUM(count = :poisson), θ, design; rng)
draws, chain, secs = fit_hmc_standard(data, prior; n_warmup = 200, n_samples = 200, n_chains = 2, rng)
ok, rmax, emin = hmc_diagnostics_ok(chain, 3; ess = 50.0)
Q = draws_to_quantiles([draws], DEFAULT_PROBS)
println("θ true       = ", round.(θ; digits = 3))
println("HMC median   = ", round.(Q[:, 5, 1]; digits = 3))
println("HMC 95% lo   = ", round.(Q[:, 1, 1]; digits = 3))
println("HMC 95% hi   = ", round.(Q[:, end, 1]; digits = 3))
println("R̂max = $(round(rmax; digits = 3)), ESSmin = $(round(emin; digits = 0)), ok = $ok, $(round(secs; digits = 1)) s")
