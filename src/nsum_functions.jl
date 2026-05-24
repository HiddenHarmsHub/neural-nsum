# Core building blocks for the interval-NBE framework.
#
# This file is intentionally minimal: it exports only the helpers used by
# the training, evaluation, and Rwanda-application scripts that accompany
# the paper. The three intractable simulators live in their own files
# (`sbm_nsum.jl`, `latent_nsum.jl`, `recall_nsum.jl`); the well-specified
# Binomial-independent simulator is provided here for the positive-control
# experiments.

using Distributions, Flux
using NeuralEstimators

# ============================================================================
# Priors
# ============================================================================

"""
    DEFAULT_HIDDEN_PRIORS

Group-specific Beta priors on the three hidden-population prevalences. Using
distinct priors per hidden group breaks the permutation symmetry between
hidden columns and makes them individually identifiable. The specific
numbers below are an illustrative choice — users should replace them with
priors that reflect the populations under study.

    Beta(2, 200)   # mean ≈ 0.010
    Beta(2, 600)   # mean ≈ 0.0033
    Beta(1, 1000)  # mean ≈ 0.001
"""
const DEFAULT_HIDDEN_PRIORS = [Beta(2, 200), Beta(2, 600), Beta(1, 1000)]

"""
    sample_parameters(K_hidden; μ_d_dist, σ_d_dist, p_dist) -> Float32 vector

Draw one parameter vector `[μ_d, σ_d, p_1, …, p_{K_hidden}]` from the
training prior. `p_dist` may be a single `Distribution` (broadcast across
groups) or an `AbstractVector` of `K_hidden` distributions.
"""
function sample_parameters(
    K_hidden::Int;
    μ_d_dist = Uniform(5.0, 6.5),
    σ_d_dist = Uniform(0.3, 1.0),
    p_dist   = DEFAULT_HIDDEN_PRIORS,
)
    μ_d = rand(μ_d_dist)
    σ_d = rand(σ_d_dist)
    p   = _sample_p_hidden(p_dist, K_hidden)
    return Float32.(vcat(μ_d, σ_d, p))
end

function _sample_p_hidden(p_dist, K_hidden::Int)
    if p_dist isa AbstractVector
        length(p_dist) == K_hidden || error(
            "p_dist vector length ($(length(p_dist))) must equal K_hidden ($K_hidden)")
        return [rand(d) for d in p_dist]
    else
        return rand(p_dist, K_hidden)
    end
end

# ============================================================================
# Log-scale prevalence wrappers
#
# When the hidden-population priors span several orders of magnitude (e.g.
# Beta(2, 200) vs Beta(1, 1000), means 1e-2 vs 1e-3), training on the
# linear-scale p_k spends almost all of the network's representational
# budget on the largest p and crushes the smallest onto a near-point mass.
# These helpers wrap a (sampler, simulator) pair so that the NBE is
# trained on log(p_k). The simulator wrapper exponentiates before
# delegating to the underlying linear-scale simulator.
# ============================================================================

"""
    log_p_sampler(base_sampler; p_idx = 3:5)

Wrap a sampler so the rows in `p_idx` of the returned θ matrix are
replaced by their natural log.
"""
function log_p_sampler(base_sampler; p_idx = 3:5)
    return function(n_reps)
        θ = base_sampler(n_reps)
        θ[p_idx, :] .= log.(θ[p_idx, :])
        return θ
    end
end

"""
    exp_p_simulator(base_simulator; p_idx = 3:5)

Wrap a simulator so it accepts θ on the log-p scale (rows `p_idx`
exponentiated before delegation to the underlying linear-scale simulator).
"""
function exp_p_simulator(base_simulator; p_idx = 3:5)
    return function(θ_batch, m)
        θ_lin = copy(θ_batch)
        θ_lin[p_idx, :] .= exp.(θ_lin[p_idx, :])
        return base_simulator(θ_lin, m)
    end
end

# ============================================================================
# Standard (Binomial-independent) NSUM simulator
# ============================================================================

"""
    simulate_nsum_data_unbinned(params, n; known_prevalences) -> (counts, degrees_int)

Draw `n` respondents from the Binomial-independent NSUM model:
`d_i ~ LogNormal(μ_d, σ_d²)`, `y_{ik} | d_i ~ Binomial(d_i, p_k)`, with
the first `K_known` columns of `p` set to `known_prevalences` and the
remaining columns drawn from `p_hidden = params[3:end]`.

Returns the raw `n × K_total` integer count matrix and the integer
degrees vector.
"""
function simulate_nsum_data_unbinned(
    params::AbstractVector,
    n::Int;
    known_prevalences::AbstractVector,
)
    μ_d = Float64(params[1])
    σ_d = Float64(params[2])
    p_hidden = Float64.(params[3:end])

    K_known  = length(known_prevalences)
    K_hidden = length(p_hidden)
    K_total  = K_known + K_hidden

    all_prevalences = vcat(Float64.(known_prevalences), p_hidden)

    degrees_int = max.(1, round.(Int, rand(LogNormal(μ_d, σ_d), n)))
    counts = zeros(Int, n, K_total)
    for i in 1:n
        for k in 1:K_total
            counts[i, k] = rand(Binomial(degrees_int[i], all_prevalences[k]))
        end
    end
    return counts, degrees_int
end

# ============================================================================
# Encoding for the DeepSets network
# ============================================================================

"""
    prepare_nsum_input(Y, known_prevalences)

Append the `K_known`-vector of known prevalences to each respondent's row
of `Y` (which is expected to be on the `log(count + 1)` scale). Returns
an `n × (K_total + K_known)` Float32 matrix.
"""
function prepare_nsum_input(Y::AbstractMatrix, known_prevalences::AbstractVector)
    n = size(Y, 1)
    p_known_repeated = repeat(Float32.(known_prevalences)', n, 1)
    return hcat(Float32.(Y), p_known_repeated)
end

function prepare_nsum_input(Y::AbstractArray{T, 3}, known_prevalences::AbstractVector) where T
    n, K_total, batch_size = size(Y)
    K_known = length(known_prevalences)
    output = zeros(Float32, n, K_total + K_known, batch_size)
    for m in 1:batch_size
        output[:, :, m] = prepare_nsum_input(Y[:, :, m], known_prevalences)
    end
    return output
end

# ============================================================================
# Training-time simulator for the standard NSUM model
#
# Mirrors the structure of `nsum_simulator_sbm` / `nsum_simulator_latent` /
# `nsum_simulator_recall`: takes a batch of θ vectors, returns a
# `(features × n × batch)` Float32 array containing `log(count + 1)` and the
# known prevalences appended per respondent. Drop-in for `train(...)`.
# ============================================================================

"""
    nsum_simulator_standard(n, known_prevalences) -> simulator

Return a simulator function `(θ_batch, m) -> Y3d` for the Binomial-independent
NSUM model, in the format expected by `NeuralEstimators.train` after wrapping
with `qnbe_simulator`.
"""
function nsum_simulator_standard(n::Int, known_prevalences::AbstractVector)
    K_known = length(known_prevalences)
    return function(θ_batch, m)
        batch_size = size(θ_batch, 2)
        K_hidden   = size(θ_batch, 1) - 2
        K_total    = K_known + K_hidden
        n_features = K_total + K_known

        output = zeros(Float32, n_features, n, batch_size)
        for b in 1:batch_size
            counts, _ = simulate_nsum_data_unbinned(
                θ_batch[:, b], n; known_prevalences = known_prevalences,
            )
            Y_log      = log.(Float32.(counts) .+ 1f0)
            Y_prepared = prepare_nsum_input(Y_log, known_prevalences)
            output[:, :, b] = Y_prepared'
        end
        return output
    end
end

# ============================================================================
# Format adapters for NeuralEstimators' DeepSet
# ============================================================================

"""
    to_ne_format(Y3d)

Convert a `(features × n × batch)` Float32 array into the
`Vector{Matrix{Float32}}` format expected by NeuralEstimators.jl's `DeepSet`
(one element per dataset, replicates in the trailing dim).
"""
function to_ne_format(Y3d::AbstractArray{Float32, 3})
    return [Float32.(Y3d[:, :, b]) for b in axes(Y3d, 3)]
end

"""
    qnbe_simulator(base_simulator) -> wrapped simulator

Wrap a 3D-output NSUM simulator so its output matches the `Vector{Matrix}`
format expected by `NeuralEstimators.jl`'s `DeepSet` during training and
inference.
"""
qnbe_simulator(base_simulator) = (θ, m) -> to_ne_format(base_simulator(θ, m))

# ============================================================================
# Interval-NBE constructor
# ============================================================================

"""
    construct_nsum_intnbe(K_total, K_known, K_hidden; probs, kwargs...)

Construct the interval-NBE: a `QuantileEstimator` that returns the
requested quantiles per parameter via the cumulative-gap construction
`q_{τ_t} = q_{τ_1} + Σ_{j ≥ 2} g(v_{τ_j})`, which is monotone in τ by
construction (no quantile crossing).

With the default `probs = [0.025, 0.5, 0.975]` the estimator returns
lower / median / upper and is the NBE for reporting median + 95\\%
prediction intervals used throughout the paper.

# Keyword Arguments
- `probs`               vector of probability levels (default `[0.025, 0.5, 0.975]`)
- `inner_width`         encoder hidden width                (default `128`)
- `inner_depth`         number of encoder hidden layers      (default `2`)
- `encoding_dim`        DeepSets summary dimension          (default `64`)
- `outer_width`         outer-MLP hidden width              (default `128`)
- `outer_depth`         number of outer-MLP hidden layers    (default `2`)
- `g`                   strictly-positive gap function       (default `softplus`)

The output of the returned estimator on a single dataset is a vector of
length `T*d` (T = `length(probs)`, d = `2 + K_hidden`), reshaped row-wise
as `(d × T)`: row `i` holds the T quantiles of parameter `i`.
"""
function construct_nsum_intnbe(
    K_total::Int,
    K_known::Int,
    K_hidden::Int;
    probs        = Float32[0.025, 0.5, 0.975],
    inner_width  = 128,
    inner_depth  = 2,
    encoding_dim = 64,
    outer_width  = 128,
    outer_depth  = 2,
    g            = softplus,
)
    n_input = K_total + K_known
    d       = 2 + K_hidden

    # Inner (per-respondent) network ψ.
    inner = Any[Dense(n_input, inner_width, relu)]
    for _ in 1:(inner_depth - 1)
        push!(inner, Dense(inner_width, inner_width, relu))
    end
    push!(inner, Dense(inner_width, encoding_dim, relu))
    ψ = Chain(inner...)

    # Outer (post-aggregation) network ϕ. Monotonicity in τ is handled by
    # the cumulative-gap construction inside QuantileEstimator, so a plain
    # MLP suffices here.
    outer = Any[Dense(encoding_dim, outer_width, relu)]
    for _ in 1:(outer_depth - 1)
        push!(outer, Dense(outer_width, outer_width, relu))
    end
    push!(outer, Dense(outer_width, d))
    ϕ = Chain(outer...)

    network = DeepSet(ψ, ϕ)
    return QuantileEstimator(network; probs = Float32.(probs), g = g, i = nothing)
end
