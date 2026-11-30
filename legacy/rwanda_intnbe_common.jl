# Shared infrastructure for the Rwanda interval-NBE analyses across the
# SBM, latent-space, and recall-subset data-generating processes.
#
# Rwanda configuration:
#   n = 2,406 respondents,  K_known = 22,  K_hidden = 4
#   Killworth baseline: μ_d ≈ 3.87,  σ_d ≈ 1.65
#   Hidden prevalences span ≈ 0.009% (IDU) to 0.4% (clients / sex workers)
#
# We parametrise prevalences in log₁₀ space for training because the
# Rwanda range spans two orders of magnitude; a Beta prior concentrates
# most of its mass in the wrong place. Training targets are
#   θ_log = [μ_d, σ_d, log₁₀(p_1), …, log₁₀(p_K_hidden)],
# and the simulator wrappers decode log₁₀ → raw p_k before delegating to
# the SBM / latent / recall simulators.

include(joinpath(@__DIR__, "nsum_functions.jl"))
include(joinpath(@__DIR__, "load_rwanda_data.jl"))
include(joinpath(@__DIR__, "sbm_nsum.jl"))
include(joinpath(@__DIR__, "latent_nsum.jl"))
include(joinpath(@__DIR__, "recall_nsum.jl"))

using Statistics, Distributions, Random

const RWANDA_TOTAL_POP = 10_000_000   # Rwanda population at survey time

"""
    rwanda_config()

Load the Rwanda survey, compute Killworth baselines, and return a NamedTuple
bundling everything downstream scripts need.
"""
function rwanda_config()
    survey, knownpop = load_rwanda_data()
    Y_known, Y_hidden, known_prev, known_names, hidden_names =
        extract_ard_matrices(survey, knownpop;
                             total_population = RWANDA_TOTAL_POP)

    degrees = estimate_degrees(Y_known, known_prev)
    μ_d_kw  = mean(log.(degrees))
    σ_d_kw  = std(log.(degrees))
    prev_kw = estimate_prevalences(Y_hidden, degrees)

    return (;
        n_respondents = size(Y_known, 1),
        K_known  = size(Y_known, 2),
        K_hidden = size(Y_hidden, 2),
        known_prevalences = Float32.(known_prev),
        known_names, hidden_names,
        Y_known, Y_hidden,
        μ_d_kw, σ_d_kw, prev_kw,
        total_population = RWANDA_TOTAL_POP,
    )
end

"""
    rwanda_sampler(K_hidden; μ_d_dist, σ_d_dist, log10p_dist)

Return a function `n_reps -> Float32 matrix (2 + K_hidden) × n_reps` with
rows [μ_d, σ_d, log₁₀(p_1), …, log₁₀(p_K)]. Defaults cover the Rwanda
regime (μ_d ≈ 3.9, σ_d ≈ 1.7, hidden prevalences 1e-5 to 3e-2).
"""
function rwanda_sampler(K_hidden::Int;
    μ_d_dist = Uniform(3.0, 5.0),
    σ_d_dist = Uniform(0.5, 2.5),
    log10p_dist = Uniform(-5.0, -1.5),
)
    return function(n_reps::Int)
        params = zeros(Float32, 2 + K_hidden, n_reps)
        for i in 1:n_reps
            params[1, i] = Float32(rand(μ_d_dist))
            params[2, i] = Float32(rand(σ_d_dist))
            for k in 1:K_hidden
                params[2 + k, i] = Float32(rand(log10p_dist))
            end
        end
        return params
    end
end

"""
    decode_log10_prevalences(θ)

Decode a θ vector/matrix with log₁₀ prevalences back to raw prevalences.
Works on either a length-(2+K) vector or a (2+K)×batch matrix.
"""
function decode_log10_prevalences(θ::AbstractVector)
    out = copy(θ)
    out[3:end] .= 10 .^ θ[3:end]
    return out
end
function decode_log10_prevalences(θ::AbstractMatrix)
    out = copy(θ)
    out[3:end, :] .= 10 .^ θ[3:end, :]
    return out
end

"""
    wrap_simulator_log10(base_simulator)

Wrap a base simulator function `(θ_batch, m) -> Y` so that it accepts
θ_batch rows [μ_d, σ_d, log₁₀(p_1), …], decoding prevalences before the
underlying simulator is invoked.
"""
function wrap_simulator_log10(base_simulator)
    return function(θ_batch::AbstractMatrix, m::Int)
        θ_raw = similar(θ_batch)
        θ_raw[1:2, :] .= θ_batch[1:2, :]
        θ_raw[3:end, :] .= 10 .^ θ_batch[3:end, :]
        return base_simulator(θ_raw, m)
    end
end

"""
    rwanda_simulator(model, cfg; kwargs...)

Build a Rwanda-sized simulator for a given data-generating model.

`model` is one of `:sbm`, `:latent`, `:recall`. Extra `kwargs` go to the
underlying model-specific factory (e.g. `τ_dist`, `B`, `m_q_dist`).
"""
function rwanda_simulator(model::Symbol, cfg; kwargs...)
    base = if model == :sbm
        nsum_simulator_sbm(cfg.n_respondents, cfg.known_prevalences; kwargs...)
    elseif model == :latent
        nsum_simulator_latent(cfg.n_respondents, cfg.known_prevalences; kwargs...)
    elseif model == :recall
        nsum_simulator_recall(cfg.n_respondents, cfg.known_prevalences; kwargs...)
    else
        error("Unknown model $model — expected :sbm, :latent, or :recall")
    end
    return wrap_simulator_log10(base)
end

"""
    prepare_rwanda_intnbe_input(cfg)

The interval-NBE expects a bare (n_features × n) Float32 matrix per dataset
(one element of the Vector{Matrix} format used by NeuralEstimators.jl's
DeepSet). Same log(count + 1) + known-prevalence-append encoding as the NPE
input, but no trailing batch dimension.
"""
function prepare_rwanda_intnbe_input(cfg)
    Y          = hcat(cfg.Y_known, cfg.Y_hidden)
    Y_log      = log.(Float32.(Y) .+ 1f0)
    Y_prepared = prepare_nsum_input(Y_log, cfg.known_prevalences)   # n × n_features
    return Float32.(Y_prepared')                                     # n_features × n
end

"""
    summarise_intnbe(quantiles_log10, cfg; model_name, probs)

Convert a `(2 + K_hidden) × T` matrix of NBE quantiles (log₁₀ prevalences in
rows 3:end) into a DataFrame of summaries on the natural scale. `T = length(probs)`
and we assume `probs` is sorted; the first / last entries become the lower / upper
bounds of the prediction interval, the middle entry is the median.
"""
function summarise_intnbe(quantiles_log10::AbstractMatrix, cfg;
                          model_name::String, probs::AbstractVector)
    T = size(quantiles_log10, 2)
    @assert T == length(probs) "T mismatch: got $T quantile cols vs $(length(probs)) probs"
    mid = (T + 1) ÷ 2

    Q = Float64.(quantiles_log10)
    Qnat = copy(Q)
    Qnat[3:end, :] .= 10 .^ Q[3:end, :]

    pnames = vcat(["mu_d", "sigma_d"], String.(cfg.hidden_names))
    rows = NamedTuple[]
    for i in 1:size(Q, 1)
        push!(rows, (
            model     = model_name,
            parameter = pnames[i],
            post_med  = Qnat[i, mid],
            ci_lo     = Qnat[i, 1],
            ci_hi     = Qnat[i, T],
        ))
    end

    # Implied hidden-population sizes (apply the bounds point-wise — exp /
    # multiplication by total_population is monotone, so this preserves the
    # 95 % level).
    for k in 1:cfg.K_hidden
        push!(rows, (
            model     = model_name,
            parameter = "N_" * cfg.hidden_names[k],
            post_med  = Qnat[2 + k, mid] * cfg.total_population,
            ci_lo     = Qnat[2 + k, 1]   * cfg.total_population,
            ci_hi     = Qnat[2 + k, T]   * cfg.total_population,
        ))
    end
    return rows
end
