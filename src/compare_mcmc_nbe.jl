# Driver for the MCMC–interval-NBE coverage comparison (Section 5.1 of the
# paper). For a given generative model this script:
#   1. draws (θ, Y) from `DEFAULT_HIDDEN_PRIORS` (the prior the corresponding
#      interval-NBE was trained on),
#   2. fits the Binomial-independent NSUM model to Y with HMC (NUTS,
#      4 chains × 2000 iter, 1000 warmup),
#   3. checks diagnostics (R̂ < 1.01 and ESS > 400 on the five global
#      parameters), retrying up to twice with fresh draws on failure and
#      discarding the slot if still unconverged,
#   4. evaluates the trained interval-NBE on the same Y,
#   5. records 0/1 indicators for whether each true global parameter falls
#      inside the central 50%, 80%, and 95% MCMC credible intervals, and
#      inside the 95% interval-NBE prediction interval.
#
# The 200 datasets per generative model are split into 10 slabs of 20 for
# parallel execution. Run one slab at a time:
#
#   julia --project=. src/compare_mcmc_nbe.jl <model> <slab_index>
#     <model>      ∈ {"standard", "sbm", "latent", "recall"}
#     <slab_index> ∈ {0, …, 9}
#
# Each invocation writes one CSV:
#   output/mcmc_nbe_comparison/raw_<model>_slab<slab>.csv
#
# After all 40 (4 models × 10 slabs) slabs finish, run
#   julia --project=. src/aggregate_mcmc_nbe_comparison.jl
# to assemble the headline coverage table.

include(joinpath(@__DIR__, "nsum_functions.jl"))
include(joinpath(@__DIR__, "sbm_nsum.jl"))
include(joinpath(@__DIR__, "latent_nsum.jl"))
include(joinpath(@__DIR__, "recall_nsum.jl"))
include(joinpath(@__DIR__, "mcmc_binomial_independent.jl"))

using Random, Statistics, BSON, CSV, DataFrames, Flux, Distributions, Logging

# ============================================================================
# Parse CLI arguments
# ============================================================================

if length(ARGS) < 2
    error("Usage: julia --project=. src/compare_mcmc_nbe.jl <model> <slab_index>")
end

model_name = ARGS[1]
slab_idx   = parse(Int, ARGS[2])

model_name in ("sbm", "latent", "recall", "standard") ||
    error("model must be one of: sbm, latent, recall, standard — got $model_name")

# ============================================================================
# Shared configuration
# ============================================================================

const KNOWN_PREVALENCES = Float32[0.02, 0.015, 0.01]
const K_KNOWN           = length(KNOWN_PREVALENCES)
const K_HIDDEN          = 3
const N_RESPONDENTS     = 500

const N_DATASETS_TOTAL  = 200
const N_SLABS           = 10
const SLAB_SIZE         = N_DATASETS_TOTAL ÷ N_SLABS   # = 20

const MCMC_WARMUP       = 1000
const MCMC_SAMPLES      = 1000
const MCMC_CHAINS       = 4
const TARGET_ACCEPT     = 0.8

const MAX_RETRIES       = 2

const PRIOR_P           = DEFAULT_HIDDEN_PRIORS

# Per-model trained interval-NBE state file. Training prior must match
# DEFAULT_HIDDEN_PRIORS — the eval here re-simulates Y from this same prior.
const NBE_STATE_PATHS = Dict(
    "sbm"      => "output/models/nsum_intnbe_sbm_state.bson",
    "latent"   => "output/models/nsum_intnbe_latent_state.bson",
    "recall"   => "output/models/nsum_intnbe_recall_state.bson",
    "standard" => "output/models/nsum_intnbe_standard_state.bson",
)

const PARAM_NAMES = ["mu_d", "sigma_d", "p_1", "p_2", "p_3"]
const N_PARAMS    = 2 + K_HIDDEN

# Reproducible per (model, slab).
const SEED_BASE = Dict("sbm" => 40240406, "latent" => 40240504, "recall" => 40240604, "standard" => 40260605)
seed = SEED_BASE[model_name] + slab_idx
Random.seed!(seed)

println("=== MCMC–interval-NBE comparison ===")
println("  model         : $model_name")
println("  slab          : $slab_idx  (datasets $(slab_idx*SLAB_SIZE+1)–$((slab_idx+1)*SLAB_SIZE))")
println("  seed          : $seed")
println("  n respondents : $N_RESPONDENTS")
println("  MCMC          : $MCMC_CHAINS chains × $MCMC_SAMPLES samples, $MCMC_WARMUP warmup")
println("  retries       : up to $MAX_RETRIES per dataset")
println()

# ============================================================================
# Load the trained interval-NBE for this model
# ============================================================================

state_path = NBE_STATE_PATHS[model_name]
isfile(state_path) || error("Missing interval-NBE artefact: $state_path — train it first.")

BSON.@load state_path model_state arch
estimator = construct_nsum_intnbe(
    arch.K_total, arch.K_known, arch.K_hidden;
    probs        = arch.probs,
    inner_width  = arch.inner_width,  inner_depth  = arch.inner_depth,
    encoding_dim = arch.encoding_dim,
    outer_width  = arch.outer_width,  outer_depth  = arch.outer_depth,
)
Flux.loadmodel!(estimator, model_state)
const T_NBE = length(arch.probs)
println("Loaded interval-NBE from $state_path  (probs = $(arch.probs))")

# Sanity-check the probability levels we got — the only level we publish in
# the table is 95%, so the lower / upper indices are 1 / T_NBE.
arch.probs[1]     ≤ 0.05f0 || @warn "First τ is $(arch.probs[1]); expected ≈ 0.025"
arch.probs[T_NBE] ≥ 0.95f0 || @warn "Last τ is $(arch.probs[T_NBE]); expected ≈ 0.975"

# ============================================================================
# Per-model (θ, Y) generator. Returns natural-scale θ::Vector{Float32} and
# raw count matrix counts::Matrix{Int} of shape (n_respondents × K_total).
# ============================================================================

function draw_theta_and_counts(model::String)
    θ = sample_parameters(K_HIDDEN; p_dist = PRIOR_P)
    if model == "sbm"
        counts, _, _, _ = simulate_nsum_sbm_unbinned(
            θ, N_RESPONDENTS;
            known_prevalences = KNOWN_PREVALENCES,
        )
    elseif model == "latent"
        counts, _, _, _, _ = simulate_nsum_latent(
            θ, N_RESPONDENTS;
            known_prevalences = KNOWN_PREVALENCES,
        )
    elseif model == "recall"
        counts, _, _, _ = simulate_nsum_recall(
            θ, N_RESPONDENTS;
            known_prevalences = KNOWN_PREVALENCES,
        )
    else   # "standard" — well-specified Binomial-independent NSUM
        counts, _ = simulate_nsum_data_unbinned(
            θ, N_RESPONDENTS;
            known_prevalences = KNOWN_PREVALENCES,
        )
    end
    return θ, counts
end

# ============================================================================
# Format raw counts for the interval-NBE.
#
# Training fed the (n_features × n_respondents) Float32 matrix produced by
# qnbe_simulator(exp_p_simulator(nsum_simulator_<model>)). We replicate that
# pipeline here: log1p the counts, append known prevalences per respondent,
# transpose to features-first.
# ============================================================================

function counts_to_intnbe_input(counts::AbstractMatrix)
    Y_log      = log.(Float32.(counts) .+ 1f0)
    Y_prepared = prepare_nsum_input(Y_log, KNOWN_PREVALENCES)   # n × n_features
    return Float32.(Y_prepared')                                 # n_features × n
end

# ============================================================================
# Run NBE on one Y, return per-param 95% PI lower / upper / median, and
# coverage indicators against natural-scale θ. Prevalence quantiles come
# out on the log scale (training target); we exponentiate them for the
# coverage check, which preserves the level because exp is monotonic.
# ============================================================================

function nbe_quantiles_and_in95(estimator, counts::AbstractMatrix,
                                θ_natural::AbstractVector)
    Y      = counts_to_intnbe_input(counts)
    Q      = estimator(Y)
    Qr     = reshape(Q, N_PARAMS, T_NBE)            # rows=params, cols=quantiles
    lo_raw = Qr[:, 1]
    med    = Qr[:, (T_NBE + 1) ÷ 2]
    hi_raw = Qr[:, T_NBE]

    lo_nat = collect(Float64.(lo_raw))
    hi_nat = collect(Float64.(hi_raw))
    med_nat = collect(Float64.(med))
    for j in 3:N_PARAMS                              # log p_k → p_k
        lo_nat[j]  = exp(lo_raw[j])
        hi_nat[j]  = exp(hi_raw[j])
        med_nat[j] = exp(med[j])
    end

    in95 = zeros(Int, N_PARAMS)
    for j in 1:N_PARAMS
        in95[j] = (lo_nat[j] <= θ_natural[j] <= hi_nat[j]) ? 1 : 0
    end
    return (; lo_nat, med_nat, hi_nat, in95)
end

# ============================================================================
# Build one per-dataset row.
# Returns a Vector{NamedTuple} (one entry per global parameter) ready to push!
# into a DataFrame.
# ============================================================================

function process_dataset(dataset_id::Int, model::String)
    retries  = 0
    rhat_max = NaN
    ess_min  = NaN

    local θ, counts, chain, converged

    while retries <= MAX_RETRIES
        θ, counts = draw_theta_and_counts(model)

        # ----- MCMC -----
        chain, t_mcmc = try
            run_binomial_mcmc(
                counts, KNOWN_PREVALENCES;
                n_warmup        = MCMC_WARMUP,
                n_samples       = MCMC_SAMPLES,
                n_chains        = MCMC_CHAINS,
                target_accept   = TARGET_ACCEPT,
                hidden_p_priors = PRIOR_P,
            )
        catch err
            @warn "Dataset $dataset_id attempt $(retries+1): MCMC threw $err"
            retries += 1
            continue
        end

        converged, rhat_max, ess_min = diagnostics_ok(chain, K_HIDDEN)

        if converged
            println("  dataset $dataset_id: converged in $(round(t_mcmc; digits=1))s " *
                    "(R̂=$(round(rhat_max; digits=3)), ESS=$(round(ess_min; digits=0)), " *
                    "retries=$retries)")
            break
        else
            println("  dataset $dataset_id attempt $(retries+1): failed diagnostics " *
                    "(R̂=$(round(rhat_max; digits=3)), ESS=$(round(ess_min; digits=0)))")
            retries += 1
        end
    end

    if !(@isdefined chain) || !converged
        # Discarded slot — still record the attempt so the aggregator can
        # count discards.
        return [(
            dataset_id = dataset_id,
            param      = p,
            theta_true = (@isdefined θ) ? Float64(θ[i]) : NaN,
            in50_mcmc  = missing, in80_mcmc = missing, in95_mcmc = missing,
            in95_nbe   = missing,
            nbe_lo     = missing, nbe_med   = missing, nbe_hi   = missing,
            rhat_max   = rhat_max,
            ess_min    = ess_min,
            retries    = retries,
            discarded  = true,
        ) for (i, p) in enumerate(PARAM_NAMES)]
    end

    # ----- interval-NBE on the same Y -----
    θ_natural = Float64.(θ)
    nbe_out   = nbe_quantiles_and_in95(estimator, counts, θ_natural)

    mcmc_draws = extract_mcmc_param_samples(chain, K_HIDDEN)   # (n_params × n_draws)

    rows = NamedTuple[]
    for (i, pname) in enumerate(PARAM_NAMES)
        θ_true = θ_natural[i]
        m_ind  = central_coverage_indicators(mcmc_draws[i, :], θ_true)
        push!(rows, (
            dataset_id = dataset_id,
            param      = pname,
            theta_true = θ_true,
            in50_mcmc  = m_ind.in50, in80_mcmc = m_ind.in80, in95_mcmc = m_ind.in95,
            in95_nbe   = nbe_out.in95[i],
            nbe_lo     = nbe_out.lo_nat[i],
            nbe_med    = nbe_out.med_nat[i],
            nbe_hi     = nbe_out.hi_nat[i],
            rhat_max   = rhat_max,
            ess_min    = ess_min,
            retries    = retries,
            discarded  = false,
        ))
    end
    return rows
end

# ============================================================================
# Slab loop
# ============================================================================

dataset_ids = (slab_idx * SLAB_SIZE + 1):((slab_idx + 1) * SLAB_SIZE)
all_rows = NamedTuple[]

t_slab = @elapsed begin
    for dataset_id in dataset_ids
        rows = process_dataset(dataset_id, model_name)
        append!(all_rows, rows)
    end
end

println("\nSlab completed in $(round(t_slab / 60; digits = 1)) min.")

# ============================================================================
# Persist
# ============================================================================

outdir = joinpath("output", "mcmc_nbe_comparison")
mkpath(outdir)

df = DataFrame(all_rows)
outpath = joinpath(outdir, "raw_$(model_name)_slab$(slab_idx).csv")
CSV.write(outpath, df)
println("Wrote $outpath  ($(nrow(df)) rows, $(SLAB_SIZE) datasets)")
