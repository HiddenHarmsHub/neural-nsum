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
# For standard_poisson and sbm_poisson the refit also switches the log-degrees from centred to
# non-centred: the two forms fail in opposite regimes (centred when σ_d is small or the data
# are weak, non-centred when σ_d is large; results/hmc_convergence/), and define the same
# posterior. If both attempts fail, the one with the lower R̂ is kept.
# For seqrecall_exact, convergence is judged on the hidden prevalences only: μ_d (and σ_d) lie
# on a degree–recall–κ ridge that the data do not resolve and the exact sampler cannot mix
# (pc_seqrecall_sub150 test set 1: μ_d R̂ 1.72 after 4.6 h), while the prevalences mix well
# and are nearly uncorrelated with it. The assessment then compares prevalences only
# (assess.hmc_params = "hidden" in the config).
# Tasks resume from their own output file.
#
# Output: the gold-standard method → output/hmc/<config>/task_<k>.bson (read by 11_assess.jl
# as "HMC"); other methods → output/baselines/<config>/<method>/task_<k>.bson (read as
# competitors). Each file is a Dict mapping j to (draws = d × 4·n_samples Float32 on the θ scale,
# rhat, ess, seconds, converged, attempts, param), where param is "centred"/"noncentred"
# (the log-degree form of the kept fit) or "" for methods without that choice, and checked is
# "theta" or "hidden" (the parameters the convergence check used).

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
# attempts: (warmup, draws per chain, target_accept, centred log-degrees; nothing = the method has
# no such choice). The SBM refit draws 2000 per chain: with the form switch, 84% of its fits
# converged and almost all the rest missed only on ESS (median 314 against 400), which grows
# with the number of draws. The standard refit converged 100% with 1000.
const PLAN = method == "sbm_poisson"      ? ((1000, 1000, 0.8, true), (2000, 2000, 0.95, false)) :
             method == "standard_poisson" ? ((1000, 1000, 0.8, true), (2000, 1000, 0.95, false)) :
                                            ((1000, 1000, 0.8, nothing), (2000, 1000, 0.95, nothing))
const HIDDEN_ONLY = method == "seqrecall_exact"
println("$method for $(ex.name): task $TASK/$NTASKS, $(length(idx)) data sets, threads = $(Threads.nthreads())")

for j in idx
    haskey(results, j) && continue
    data = ARDData(Ys[j], ex.design)
    attempts = 0; secs = 0.0; best = nothing
    for (warm, nsamp, ta, cen) in PLAN
        attempts += 1
        kw = cen === nothing ? (;) : (; centred = cen)
        d, chain, s = fit_baseline(method, data, ex.prior, ex.model; n_warmup = warm, n_samples = nsamp,
                                   n_chains = 4, target_accept = ta, rng = Xoshiro(a["seed"] + 100j + attempts), kw...)
        secs += s
        ok_, r_, e_ = hmc_diagnostics_ok(chain, Kh; hidden_only = HIDDEN_ONLY)
        if best === nothing || ok_ || r_ < best.rmax          # keep the better attempt
            best = (draws = d, ok = ok_, rmax = r_, emin = e_,
                    param = cen === nothing ? "" : cen ? "centred" : "noncentred")
        end
        ok_ && break
    end
    ok, rmax, emin = best.ok, best.rmax, best.emin
    results[j] = (draws = Float32.(best.draws), rhat = rmax, ess = emin, seconds = secs, converged = ok, attempts,
                  param = best.param, checked = HIDDEN_ONLY ? "hidden" : "theta")
    BSON.bson(outfile, Dict(:results => results))            # save after every data set
    @printf "  data set %4d: %s  R̂max %.3f  ESSmin %5.0f  %6.1f s  (%d attempt%s)  %s\n" j (ok ? "ok  " : "FAIL") rmax emin secs attempts (attempts > 1 ? "s" : "") best.param
end
println("Done: $(count(r -> r.converged, values(results)))/$(length(results)) converged → $outfile")
