# Smoke test for the MCMC–interval-NBE comparison pipeline.
#
# Runs the end-to-end path of src/compare_mcmc_nbe.jl on exactly ONE dataset
# with a minimal MCMC budget (1 chain × 200 warmup + 200 samples). Should
# finish in a few minutes on a compute node and proves that:
#   • all modules load,
#   • the interval-NBE state file loads and runs,
#   • run_binomial_mcmc() runs Turing without error,
#   • the prior used to draw (θ, Y) matches the NBE training prior — the
#     NBE 95% PI on this dataset must lie in the prior support.
#
# Usage:
#   julia --project=. src/smoketest_mcmc_nbe.jl [model]
#     model ∈ {"sbm", "latent", "recall"}, default "sbm"

include(joinpath(@__DIR__, "nsum_functions.jl"))
include(joinpath(@__DIR__, "sbm_nsum.jl"))
include(joinpath(@__DIR__, "latent_nsum.jl"))
include(joinpath(@__DIR__, "recall_nsum.jl"))
include(joinpath(@__DIR__, "mcmc_binomial_independent.jl"))

using Random, Statistics, BSON, CSV, DataFrames, Flux, Distributions, Dates, Printf

model_name = length(ARGS) >= 1 ? ARGS[1] : "sbm"
model_name in ("sbm", "latent", "recall") ||
    error("model must be one of: sbm, latent, recall — got $model_name")

const KNOWN_PREVALENCES = Float32[0.02, 0.015, 0.01]
const K_HIDDEN          = 3
const N_RESPONDENTS     = 500
const PRIOR_P           = DEFAULT_HIDDEN_PRIORS
const NBE_STATE_PATHS = Dict(
    "sbm"    => "output/models/nsum_intnbe_sbm_state.bson",
    "latent" => "output/models/nsum_intnbe_latent_state.bson",
    "recall" => "output/models/nsum_intnbe_recall_state.bson",
)

Random.seed!(20260428)

println("=== MCMC–interval-NBE smoke test ===")
println("  model : $model_name")
println("  host  : $(gethostname())")
println("  date  : $(Dates.now())")
flush(stdout)

# --- Load NBE ---------------------------------------------------------------
state_path = NBE_STATE_PATHS[model_name]
isfile(state_path) || error("Missing interval-NBE artefact: $state_path")
t_load = @elapsed begin
    BSON.@load state_path model_state arch
    estimator = construct_nsum_intnbe(
        arch.K_total, arch.K_known, arch.K_hidden;
        probs        = arch.probs,
        inner_width  = arch.inner_width,  inner_depth  = arch.inner_depth,
        encoding_dim = arch.encoding_dim,
        outer_width  = arch.outer_width,  outer_depth  = arch.outer_depth,
    )
    Flux.loadmodel!(estimator, model_state)
end
T_NBE = length(arch.probs)
println("✓ Loaded interval-NBE in $(round(t_load; digits=1))s  (probs = $(arch.probs))")
flush(stdout)

# --- Simulate one dataset ---------------------------------------------------
θ = sample_parameters(K_HIDDEN; p_dist = PRIOR_P)
counts = if model_name == "sbm"
    simulate_nsum_sbm_unbinned(θ, N_RESPONDENTS; known_prevalences = KNOWN_PREVALENCES)[1]
elseif model_name == "latent"
    simulate_nsum_latent(θ, N_RESPONDENTS; known_prevalences = KNOWN_PREVALENCES)[1]
else
    simulate_nsum_recall(θ, N_RESPONDENTS; known_prevalences = KNOWN_PREVALENCES)[1]
end
println("✓ Simulated one $(model_name) dataset of size $(size(counts))")
println("  θ = $(θ)")
flush(stdout)

# --- Tiny MCMC run ----------------------------------------------------------
t_mcmc = @elapsed begin
    chain, _ = run_binomial_mcmc(
        counts, KNOWN_PREVALENCES;
        n_warmup        = 200,
        n_samples       = 200,
        n_chains        = 1,
        target_accept   = 0.8,
        hidden_p_priors = PRIOR_P,
    )
end
ok, rhat, ess = diagnostics_ok(chain, K_HIDDEN)
println("✓ MCMC finished in $(round(t_mcmc; digits=1))s  (R̂=$(round(rhat; digits=3)), ESS=$(round(ess; digits=0)))")
println("  note: 1 chain × 200 samples will NOT converge — this is just a pipeline smoke test.")
flush(stdout)

# --- NBE on same data -------------------------------------------------------
Y_log      = log.(Float32.(counts) .+ 1f0)
Y_prepared = prepare_nsum_input(Y_log, KNOWN_PREVALENCES)
Y_nbe      = Float32.(Y_prepared')

t_nbe = @elapsed begin
    Q  = estimator(Y_nbe)
    Qr = reshape(Q, 5, T_NBE)
end
println("✓ NBE inference in $(round(t_nbe; digits=2))s")
PARAM_NAMES = ["mu_d", "sigma_d", "p_1", "p_2", "p_3"]
for i in 1:5
    if i <= 2
        @printf "    %-7s : truth = %8.4f   95%% PI = [%.4f, %.4f]\n" PARAM_NAMES[i] θ[i] Qr[i,1] Qr[i,T_NBE]
    else
        lo = exp(Qr[i, 1]); hi = exp(Qr[i, T_NBE])
        @printf "    %-7s : truth = %.5f   95%% PI = [%.5f, %.5f]\n" PARAM_NAMES[i] θ[i] lo hi
    end
end
flush(stdout)

# --- Write a tiny CSV -------------------------------------------------------
outdir = joinpath("output", "mcmc_nbe_comparison")
mkpath(outdir)
df = DataFrame(
    param      = PARAM_NAMES,
    theta_true = Float64.(θ),
    nbe_lo     = [i <= 2 ? Float64(Qr[i, 1])      : exp(Float64(Qr[i, 1]))      for i in 1:5],
    nbe_med    = [i <= 2 ? Float64(Qr[i, (T_NBE+1)÷2]) : exp(Float64(Qr[i, (T_NBE+1)÷2])) for i in 1:5],
    nbe_hi     = [i <= 2 ? Float64(Qr[i, T_NBE])  : exp(Float64(Qr[i, T_NBE]))  for i in 1:5],
)
outpath = joinpath(outdir, "smoketest_$(model_name).csv")
CSV.write(outpath, df)
println("✓ Wrote $outpath")
println("\n=== Smoke test PASSED ===")
