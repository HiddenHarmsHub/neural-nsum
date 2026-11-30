# HMC (NUTS) baseline on the first N_hmc data sets of an experiment's fixed test
# set. It is the gold standard for the positive control (pc_standard_sub500),
# where the model is exactly the conditionally independent Poisson NSUM that
# baselines/hmc_standard.jl fits.
#
#   julia --project=. -t 4 scripts/12_hmc.jl <config> <task> <ntasks>
#
# Task k (1-based) fits data sets k, k + ntasks, k + 2·ntasks, … ≤ N_hmc. On the
# HPC, slurm/hmc.sbatch runs this as a CPU array job (4 chains = 4 threads).
# Each data set: 4 chains × (1000 warmup + 1000 draws), target_accept 0.8. If
# R̂ ≥ 1.01 or bulk ESS ≤ 400, it is refitted once with 2000 warmup and
# target_accept 0.95, and the result is flagged.
#
# Output: output/hmc/<config>/task_<k>.bson, a Dict mapping j to
# (draws = d × 4000 Float32 on the θ scale, rhat, ess, seconds, converged, attempts).

using NeuralNSUM, Random, Statistics, BSON, Printf
include(joinpath(@__DIR__, "..", "baselines", "hmc_standard.jl"))

length(ARGS) >= 3 || error("usage: scripts/12_hmc.jl <config> <task> <ntasks>")
const CONFIG, TASK, NTASKS = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])

ex = load_experiment(CONFIG)
a = ex.cfg["assess"]
if !(ex.model isa StandardNSUM && ex.model.count === :poisson)
    @warn "HMC fits Poisson standard NSUM; $(model_name(ex.model)) is not that model, so HMC is misspecified here"
end
Θ, Ys = simulate_test_set(ex.model, ex.design, ex.prior; N = a["N_test"], seed = a["seed"])
idx = collect(TASK:NTASKS:min(a["N_hmc"], a["N_test"]))
outdir = normpath(joinpath(@__DIR__, "..", "output", "hmc", ex.name))
mkpath(outdir)
outfile = joinpath(outdir, "task_$TASK.bson")
results = isfile(outfile) ? BSON.load(outfile)[:results] : Dict{Int, Any}()   # resume
Kh = K_hidden(ex.design)
println("HMC for $(ex.name): task $TASK/$NTASKS, $(length(idx)) data sets, threads = $(Threads.nthreads())")

for j in idx
    haskey(results, j) && continue
    data = ARDData(Ys[j], ex.design)
    attempts = 0; draws = nothing; ok = false; rmax = NaN; emin = NaN; secs = 0.0
    for (warm, ta) in ((1000, 0.8), (2000, 0.95))
        attempts += 1
        draws, chain, s = fit_hmc_standard(data, ex.prior; n_warmup = warm, n_samples = 1000,
                                           n_chains = 4, target_accept = ta, rng = Xoshiro(a["seed"] + 100j + attempts))
        secs += s
        ok, rmax, emin = hmc_diagnostics_ok(chain, Kh)
        ok && break
    end
    results[j] = (draws = Float32.(draws), rhat = rmax, ess = emin, seconds = secs, converged = ok, attempts)
    BSON.bson(outfile, Dict(:results => results))            # save after every data set
    @printf "  data set %4d: %s  R̂max %.3f  ESSmin %5.0f  %5.1f s  (%d attempt%s)\n" j (ok ? "ok  " : "FAIL") rmax emin secs attempts (attempts > 1 ? "s" : "")
end
println("Done: $(count(r -> r.converged, values(results)))/$(length(results)) converged → $outfile")
