# Fit the likelihood baselines to the ESPHS data (public file, no top-coding), with the
# same prior as the neural estimators (esphs_sim_prior). The results join the forest plot of
# scripts/20_rwanda.jl.
#
#   julia --project=. -t 4 scripts/22_baselines_esphs.jl [method ...]
#   (default: standard_poisson sbm_poisson cluster_re concave_heap)
#
# Each fit: 4 chains × (2000 warmup + 2000 draws), target_accept 0.9. Diagnostics (R̂, bulk ESS
# on θ) are reported next to the estimates; a non-converged fit is flagged, not dropped.
# sbm_poisson uses SBMNSUM(count = :poisson) with its default nuisance priors.
#
# Output: results/rwanda/baselines.csv (appended to or replaced per method), and
# output/baselines/esphs/<method>.bson (the draws).

using NeuralNSUM, Random, Statistics, DataFrames, CSV, BSON, Printf
include(joinpath(@__DIR__, "..", "baselines", "baselines.jl"))

methods = isempty(ARGS) ? ["standard_poisson", "sbm_poisson", "cluster_re", "concave_heap"] : ARGS
root = normpath(joinpath(@__DIR__, ".."))
data, _ = load_esphs()
prior = esphs_sim_prior(K_hidden(data.design))
names = parameter_names(prior, data.design)
Npop = data.design.total_population
probs = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]
models = Dict("sbm_poisson" => SBMNSUM(count = :poisson))
outcsv = joinpath(root, "results", "rwanda", "baselines.csv")
old = isfile(outcsv) ? CSV.read(outcsv, DataFrame) : DataFrame()
mkpath(joinpath(root, "output", "baselines", "esphs"))

rows = NamedTuple[]
for (mi, m) in enumerate(methods)
    println("Fitting $m to ESPHS (n = $(data.design.n))…")
    draws, chain, secs = fit_baseline(m, data, prior, get(models, m, nothing); n_warmup = 2000, n_samples = 2000,
                                      n_chains = 4, target_accept = 0.9, rng = Xoshiro(20261220 + mi))
    ok, rmax, emin = hmc_diagnostics_ok(chain, K_hidden(data.design))
    BSON.bson(joinpath(root, "output", "baselines", "esphs", "$m.bson"), Dict(:draws => Float32.(draws)))
    @printf "  %s: %.1f min, R̂max %.3f, ESSmin %.0f, %s\n" m secs / 60 rmax emin (ok ? "converged" : "NOT converged")
    for r in eachindex(names)
        q = quantile(draws[r, :], probs)
        isz = r > 2
        tr(x) = isz ? exp(x) * Npop : x
        push!(rows, (method = m, parameter = names[r], scale = isz ? "size" : "theta",
                     median = tr(q[4]), q025 = tr(q[1]), q05 = tr(q[2]), q25 = tr(q[3]), q75 = tr(q[5]),
                     q95 = tr(q[6]), q975 = tr(q[7]), rhat = rmax, ess = emin, converged = ok, minutes = secs / 60))
    end
end
new = DataFrame(rows)
if !isempty(old)
    old = old[.!in.(old.method, Ref(methods)), :]        # replace re-fitted methods
    new = vcat(old, new; cols = :union)
end
write_results(outcsv, new; seed = 20261220,
              config = Dict(:methods => join(unique(new.method), ","), :prior => "esphs_sim_prior()",
                            :data => "public ESPHS file, no top-coding", :chains => "4 × (2000 + 2000)"))
println("Saved → $outcsv")
