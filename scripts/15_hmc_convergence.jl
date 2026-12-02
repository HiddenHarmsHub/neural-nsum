# Which HMC gold-standard fits fail the convergence check (R̂ < 1.01, bulk ESS > 400), and why?
#
#   julia --project=. -t 4 scripts/15_hmc_convergence.jl <config> [method]
#
# Reads every output/hmc/<config>/task_*.bson (or output/baselines/<config>/<method>/), recomputes
# R̂ and bulk ESS per parameter from the saved draws (4 chains × 1000, stored chain by chain), and
# relates failure to the true θ and the data: expected hidden counts λ_k = n E[d] p_k (detection
# limit λ_k < 5), observed hidden totals, and σ_d. Run it after copying the fits from the cluster
# (./transfer_bluebear.sh --copy). The test set is regenerated from the config's seed.
#
# Output: results/hmc_convergence/<config>[_<method>].csv (one row per fit) and a printed summary.

using NeuralNSUM, Random, Statistics, BSON, DataFrames, Printf, MCMCChains

length(ARGS) >= 1 || error("usage: scripts/15_hmc_convergence.jl <config> [method]")
const CONFIG = ARGS[1]
const METHOD = length(ARGS) >= 2 ? ARGS[2] : ""
const NCHAINS = 4

ex = load_experiment(CONFIG)
a = ex.cfg["assess"]
root = normpath(joinpath(@__DIR__, ".."))
dir = isempty(METHOD) ? joinpath(root, "output", "hmc", ex.name) : joinpath(root, "output", "baselines", ex.name, METHOD)
files = filter(f -> occursin(r"^task_\d+\.bson$", f), readdir(dir))
isempty(files) && error("no task_*.bson in $dir; copy the fits from the cluster first")
fits = Dict{Int, Any}()
for f in files
    merge!(fits, BSON.load(joinpath(dir, f))[:results])
end
N = maximum(keys(fits))
Θ, Ys = simulate_test_set(ex.model, ex.design, ex.prior; N, seed = a["seed"])
Kk, Kh = K_known(ex.design), K_hidden(ex.design)
pnames = vcat(["mu_d", "sigma_d"], ["logp$k" for k in 1:Kh])

"Per-parameter R̂ and bulk ESS from d × (iterations·chains) draws stored chain by chain."
function per_param(draws)
    d, M = size(draws)
    it = M ÷ NCHAINS
    arr = Array{Float64}(undef, it, d, NCHAINS)
    for i in 1:d, c in 1:NCHAINS
        arr[:, i, c] .= draws[i, ((c - 1) * it + 1):(c * it)]
    end
    df = DataFrame(summarystats(Chains(arr, Symbol.(pnames))))
    df.rhat, df.ess_bulk
end

rows = NamedTuple[]
for j in sort(collect(keys(fits)))
    r = fits[j]
    rh, es = per_param(r.draws)
    θ = Θ[:, j]
    λ = expected_hidden_counts(θ, ex.design)
    obs = vec(sum(Ys[j][:, (Kk + 1):end]; dims = 1))
    worst = argmax(rh)
    push!(rows, (; dataset = j, converged = r.converged, attempts = r.attempts, seconds = r.seconds,
                 param = hasproperty(r, :param) ? r.param : "",
                 rhat_max = maximum(rh), ess_min = minimum(es), worst_param = pnames[worst],
                 mu_d = θ[1], sigma_d = θ[2], min_lambda = minimum(λ), min_obs_hidden = minimum(obs),
                 n_below_detection = count(<(5), λ),
                 [Symbol("rhat_", p) => rh[i] for (i, p) in enumerate(pnames)]...,
                 [Symbol("ess_", p) => es[i] for (i, p) in enumerate(pnames)]...))
end
df = DataFrame(rows)

tag = isempty(METHOD) ? ex.name : "$(ex.name)_$METHOD"
write_results(joinpath(root, "results", "hmc_convergence", "$tag.csv"), df;
              seed = a["seed"], config = Dict(:config => ex.name, :method => isempty(METHOD) ? "gold" : METHOD))

pct(x) = @sprintf("%5.1f%%", 100 * mean(x))
println("$tag: $(nrow(df)) fits, $(count(df.converged)) converged ($(pct(df.converged)))")
if any(!isempty, df.param)
    println("\nLog-degree form of the kept fit:")
    for p in unique(df.param)
        m = df.param .== p
        @printf "  %-10s %3d fits, converged %s\n" p count(m) pct(df.converged[m])
    end
end
println("\nWhich parameter has the worst R̂ (failed fits):")
fl = df[.!df.converged, :]
for p in pnames
    n = count(==(p), fl.worst_param)
    n > 0 && @printf "  %-8s %3d\n" p n
end
println("\nFailure rate by the smallest expected hidden count λ_min = n E[d] min p_k:")
for (lo, hi) in ((0, 5), (5, 20), (20, 100), (100, Inf))
    s = df[(df.min_lambda .>= lo) .& (df.min_lambda .< hi), :]
    nrow(s) == 0 && continue
    @printf "  λ_min ∈ [%3g, %4g): %3d fits, failed %s\n" lo hi nrow(s) pct(.!s.converged)
end
println("\nFailure rate by σ_d tercile:")
q = quantile(df.sigma_d, [1 / 3, 2 / 3])
for (lab, m) in (("low", df.sigma_d .< q[1]), ("mid", q[1] .<= df.sigma_d .< q[2]), ("high", df.sigma_d .>= q[2]))
    @printf "  σ_d %-4s: %3d fits, failed %s\n" lab count(m) pct(.!df.converged[m])
end
nrow(fl) > 0 && println("\nFailed fits: R̂max quantiles 50/90/max = ",
                        round.(quantile(fl.rhat_max, [0.5, 0.9, 1.0]), digits = 3),
                        ", ESSmin 10/50% = ", round.(Int, quantile(fl.ess_min, [0.1, 0.5])))
