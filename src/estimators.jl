# Neural estimators: a quantile NBE with a shared summary network, and an NPE.
#
# Construction of the quantile head
# ---------------------------------
# The non-crossing construction q_τ1 = v_1, q_τt = v_1 + Σ_{j≤t} softplus(v_j)
# is the one NeuralEstimators.jl uses in `QuantileEstimator(g = softplus)`. It
# is not a contribution of this project; cite the package. The package's
# QuantileEstimator deep-copies a whole DeepSet for each probability level.
# `SharedQuantileEstimator` has one summary network that emits all T × d
# outputs, then applies the same construction. Quantiles are learned on the
# unbounded scale u = T(θ) (see `BoundedTransform`) and mapped back, so every
# reported quantile lies inside the prior support.

const DEFAULT_PROBS = Float32[0.025, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975]

"""
    SharedQuantileEstimator(network, probs, d)

`network` maps data to a `(d·T) × m` matrix of raw outputs. The rows come in
blocks of d, one block per probability level. Calling the estimator returns
the monotone quantiles in the same layout, which is the layout that
`NeuralEstimators.quantileloss` expects.
"""
struct SharedQuantileEstimator{N}
    network::N
    probs::Vector{Float32}
    d::Int
end
Flux.@layer SharedQuantileEstimator trainable=(network,)

function (est::SharedQuantileEstimator)(Z)
    raw = est.network(Z)
    d, T = est.d, length(est.probs)
    blocks = [raw[((t - 1) * d + 1):(t * d), :] for t in 1:T]
    q = cumsum([blocks[1], [softplus.(b) for b in blocks[2:end]]...])
    reduce(vcat, q)
end

function _mlp(nin, width, depth, nout; final = identity)
    layers = Any[Dense(nin => width, relu)]
    for _ in 2:depth
        push!(layers, Dense(width => width, relu))
    end
    push!(layers, Dense(width => nout, final))
    Chain(layers...)
end

"""
    build_summary_network(design, nout; inner_width = 128, inner_depth = 2,
                          encoding_dim = 64, outer_width = 128, outer_depth = 2,
                          expert = true)

Returns a DeepSet ϕ([mean_i ψ(x_i); S(Z)]), where S is the vector of
[`ExpertSummaries`](@ref) (omitted when `expert = false`).
"""
function build_summary_network(design::ARDDesign, nout::Int; inner_width = 128, inner_depth = 2,
                               encoding_dim = 64, outer_width = 128, outer_depth = 2,
                               expert::Bool = true)
    Ktot = K_total(design)
    ψ = _mlp(Ktot, inner_width, inner_depth, encoding_dim; final = relu)
    if expert
        S = ExpertSummaries(design)
        ϕ = _mlp(encoding_dim + summary_dim(S, Ktot), outer_width, outer_depth, nout)
        return DeepSet(ψ, ϕ; S = S)
    else
        return DeepSet(ψ, _mlp(encoding_dim, outer_width, outer_depth, nout))
    end
end

"""
    build_quantile_estimator(design, prior; probs = DEFAULT_PROBS, kwargs...)

Builds a `SharedQuantileEstimator` for θ. `kwargs` go to `build_summary_network`.
"""
function build_quantile_estimator(design::ARDDesign, prior::NSUMPrior;
                                  probs = DEFAULT_PROBS, kwargs...)
    d = nparams(prior)
    issorted(probs) || error("probs must be sorted")
    net = build_summary_network(design, d * length(probs); kwargs...)
    SharedQuantileEstimator(net, Float32.(probs), d)
end

"""
    build_posterior_estimator(design, prior; dstar = 2d, num_coupling_layers = 6, kwargs...)

Builds an NPE: a `NeuralEstimators.PosteriorEstimator` whose normalising flow
sits on the same kind of summary network. Its draws are on the unbounded scale
and must be mapped back with `from_unbounded(BoundedTransform(prior), ·)`.
"""
function build_posterior_estimator(design::ARDDesign, prior::NSUMPrior;
                                   dstar::Int = 2 * nparams(prior),
                                   num_coupling_layers::Int = 6, kwargs...)
    net = build_summary_network(design, dstar; kwargs...)
    PosteriorEstimator(net, nparams(prior), dstar; num_coupling_layers)
end

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

"""
    make_sampler(prior; rng) -> K -> Float32 d×K matrix on the unbounded scale
"""
function make_sampler(prior::NSUMPrior; rng::AbstractRNG = Random.default_rng())
    T = BoundedTransform(prior)
    K -> Float32.(to_unbounded(T, Float64.(sample_thetas(prior, K, rng))))
end

"""
    make_simulator(model, design, prior; rng) -> U -> Vector{Matrix{Float32}}

Maps a d×K batch on the unbounded scale back to θ and simulates one data set
per column. Columns run in parallel threads, each with its own seed drawn
from `rng`, so results are reproducible for any thread count.
"""
function make_simulator(model::ARDModel, design::ARDDesign, prior::NSUMPrior;
                        rng::AbstractRNG = Random.default_rng())
    T = BoundedTransform(prior)
    function (U::AbstractMatrix)
        Θ = from_unbounded(T, Float64.(U))
        K = size(Θ, 2)
        seeds = rand(rng, UInt64, K)
        out = Vector{Matrix{Float32}}(undef, K)
        Threads.@threads for j in 1:K
            r = Xoshiro(seeds[j])
            out[j] = encode(simulate(model, Θ[:, j], design; rng = r))
        end
        out
    end
end

"""
    train_quantile_estimator(est, model, design, prior; seed = 1, K = 10_000,
                             epochs = 100, kwargs...)

Trains with simulation on the fly: the parameters and data are refreshed every
epoch by default. Any other keyword (`batchsize`, `stopping_epochs`, `use_gpu`,
`savepath`, `epochs_per_Z_refresh`, `simulate_just_in_time`, …) is passed to
`NeuralEstimators.train`.
"""
function train_quantile_estimator(est::SharedQuantileEstimator, model::ARDModel,
                                  design::ARDDesign, prior::NSUMPrior;
                                  seed::Integer = 1, K::Integer = 10_000,
                                  epochs::Integer = 100, kwargs...)
    rng = Xoshiro(seed)
    τ = est.probs
    loss = (q̂, θ) -> quantileloss(q̂, θ, τ)
    NeuralEstimators.train(est, make_sampler(prior; rng), make_simulator(model, design, prior; rng);
                           K, epochs, loss, kwargs...)
end

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

"""
    posterior_quantiles_batch(est, Zs, prior; chunk = 256) -> d × T × m array

Quantiles on the θ scale, for a vector of encoded data sets `Zs`.
"""
function posterior_quantiles_batch(est::SharedQuantileEstimator, Zs::AbstractVector,
                                   prior::NSUMPrior; chunk::Int = 256)
    T = BoundedTransform(prior)
    d, nT, m = est.d, length(est.probs), length(Zs)
    out = Array{Float64}(undef, d, nT, m)
    for r in Iterators.partition(1:m, chunk)
        raw = Float64.(est(Zs[r]))                 # (d·nT) × |r|
        for (jj, j) in enumerate(r)
            U = reshape(raw[:, jj], d, nT)
            out[:, :, j] .= from_unbounded(T, U)
        end
    end
    out
end

"""
    posterior_quantiles(est, data, prior) -> d × T matrix on the θ scale
"""
posterior_quantiles(est::SharedQuantileEstimator, data::ARDData, prior::NSUMPrior) =
    posterior_quantiles_batch(est, [encode(data)], prior)[:, :, 1]
