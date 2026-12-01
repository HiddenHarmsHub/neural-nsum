# Likelihood-based baselines (NUTS) on the first N_hmc data sets of an experiment's
# fixed test set.
#
#   julia --project=. -t 4 scripts/12_hmc.jl <config> <task> <ntasks> [method]
#
# method (see baselines/baselines.jl): standard_poisson, sbm_poisson, cluster_re, concave_heap.
# Default: the config model's exact (gold-standard) method, if it has one
# (StandardNSUM(:poisson) → standard_poisson, SBMNSUM(:poisson) → sbm_poisson).
#
# Task k (1-based) fits data sets k, k + ntasks, … ≤ N_hmc. Each fit is 4 chains ×
# (1000 warmup + 1000 draws) at target_accept 0.8. If R̂ ≥ 1.01 or bulk ESS ≤ 400 on θ,
# it is refitted once with 2000 warmup and target_accept 0.95, and the result is flagged.
# Tasks resume from their own output file.
#
# Output: the gold-standard method → output/hmc/<config>/task_<k>.bson (read by 11_assess.jl
# as "HMC"); other methods → output/baselines/<config>/<method>/task_<k>.bson (read as
# competitors). Each file is a Dict mapping j to (draws = d × 4000 Float32 on the θ scale,
# rhat, ess, seconds, converged, attempts).

using NeuralNSUM, Random, Statistics, BSON, Printf
include(joinpath(@__DIR__, "..", "baselines", "baselines.jl"))

length(ARGS) >= 3 || error("usage: scripts/12_hmc.jl <config> <task> <ntasks> [method]")
const CONFIG, TASK, NTASKS = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])

ex = load_experiment(CONFIG)
a = ex.cfg["assess"]
gold = gold_method(ex.model)
method = length(ARGS) >= 4 ? ARGS[4] : something(gold, "")
isempty(method) && error("$(model_name(ex.model)) has no exact method; pass one of $(join(sort(collect(keys(BASELINES))), ", "))")
is_gold = method == gold
is_gold || println("Note: $method is not exact for $(model_name(ex.model)); it is run as a competitor.")

Θ, Ys = simulate_test_set(ex.model, ex.design, ex.prior; N = a["N_test"], seed = a["seed"])
idx = collect(TASK:NTASKS:min(get(a, "N_hmc", 0), a["N_test"]))
root = normpath(joinpath(@__DIR__, ".."))
outdir = is_gold ? joinpath(root, "output", "hmc", ex.name) : joinpath(root, "output", "baselines", ex.name, method)
mkpath(outdir)
outfile = joinpath(outdir, "task_$TASK.bson")
results = isfile(outfile) ? BSON.load(outfile)[:results] : Dict{Int, Any}()   # resume
Kh = K_hidden(ex.design)
println("$method for $(ex.name): task $TASK/$NTASKS, $(length(idx)) data sets, threads = $(Threads.nthreads())")

for j in idx
    haskey(results, j) && continue
    data = ARDData(Ys[j], ex.design)
    attempts = 0; draws = nothing; ok = false; rmax = NaN; emin = NaN; secs = 0.0
    for (warm, ta) in ((1000, 0.8), (2000, 0.95))
        attempts += 1
        draws, chain, s = fit_baseline(method, data, ex.prior, ex.model; n_warmup = warm, n_samples = 1000,
                                       n_chains = 4, target_accept = ta, rng = Xoshiro(a["seed"] + 100j + attempts))
        secs += s
        ok, rmax, emin = hmc_diagnostics_ok(chain, Kh)
        ok && break
    end
    results[j] = (draws = Float32.(draws), rhat = rmax, ess = emin, seconds = secs, converged = ok, attempts)
    BSON.bson(outfile, Dict(:results => results))            # save after every data set
    @printf "  data set %4d: %s  R̂max %.3f  ESSmin %5.0f  %6.1f s  (%d attempt%s)\n" j (ok ? "ok  " : "FAIL") rmax emin secs attempts (attempts > 1 ? "s" : "")
end
println("Done: $(count(r -> r.converged, values(results)))/$(length(results)) converged → $outfile")
