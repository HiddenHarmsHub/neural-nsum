# Neural estimators: a nested-DeepSet summary network shared by a bounded
# quantile NBE and an NPE (normalising flow).
#
# Summary network (`ARDSummaryNetwork`)
# --------------------------------------
#   h_i = ψ₁(x_i)                                   respondent encoder
#   g_c = ψ₂([Σ_{i∈c} a_ic h_i ; log m_c])          cluster encoder, a_ic = w_i / Σ_{j∈c} w_j
#   t   = Σ_c b_c g_c                               b_c = Σ_{i∈c} w_i / Σ_i w_i
#   out = ϕ([t ; standardised expert summaries])
# The pooling weights a and b are fixed by the design (clusters, and weights if
# `weighted = true`), so pooling is a batched matrix product against a fixed
# n × C matrix. That is fast on the GPU, and exact for any cluster sizes. With
# `nested = false` the whole sample is one cluster: a flat (Hájek-weighted)
# DeepSet. The estimators are therefore design-specific: amortised over θ and
# data for one survey design, not over designs.
#
# Weighted pooling: the simulators generate exchangeable respondents and
# ignore the design weights, so `weighted = true` only matters once a
# simulator has heterogeneity aligned with the weights (e.g. by region). It
# is off by default.
#
# NBE head (`SharedQuantileEstimator`): one MLP emits d × T outputs. The
# non-crossing construction q_τ1 = v_1, q_τt = q_τ(t−1) + softplus(v_t) is the
# one NeuralEstimators.jl uses in `QuantileEstimator(g = softplus)`. It is not
# a contribution of this project; cite the package. Quantiles are learned on
# the unbounded scale u = T(θ) and mapped back, so every reported quantile lies
# inside the prior support.
#
# NPE (`build_npe`): a NeuralEstimators `PosteriorEstimator` (normalising
# flow) conditioned on the trained NBE's summary network, which is **frozen**.
# The two estimators share one summary network, and the NBE stands whether or
# not the NPE passes G2.

const DEFAULT_PROBS = Float32[0.025, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975]

function _mlp(nin, width, depth, nout; final = identity)
    layers = Any[Dense(nin => width, gelu)]
    for _ in 2:depth
        push!(layers, Dense(width => width, gelu))
    end
    push!(layers, Dense(width => nout, final))
    Chain(layers...)
end

"""
    ARDSummaryNetwork

See the file header. Trainable: ψ₁, ψ₂ and ϕ. Fixed: the pooling matrices
and the expert-summary standardisation (μ, σ) from a pilot simulation.
"""
struct ARDSummaryNetwork{P1, P2, O, A, W, L, V}
    ψ1::P1
    ψ2::P2
    ϕ::O
    Pc::A       # n × C within-cluster pooling weights
    wc::W       # C × 1 across-cluster pooling weights
    logm::L     # 1 × C log cluster sizes
    Sμ::V
    Sσ::V
end
Flux.@layer ARDSummaryNetwork trainable=(ψ1, ψ2, ϕ)

function (net::ARDSummaryNetwork)(b::ARDBatch)
    F, n, B = size(b.X)
    C = size(net.Pc, 2)
    H = net.ψ1(reshape(b.X, F, n * B))                        # h1 × (n·B)
    h1 = size(H, 1)
    M = batched_mul(reshape(H, h1, n, B), net.Pc)              # h1 × C × B
    Lm = repeat(net.logm, 1, B)                                 # 1 × (C·B)
    G = net.ψ2(vcat(reshape(M, h1, C * B), Lm))                # h2 × (C·B)
    h2 = size(G, 1)
    T = reshape(batched_mul(reshape(G, h2, C, B), net.wc), h2, B)
    S = clamp.((b.S .- net.Sμ) ./ net.Sσ, -10.0f0, 10.0f0)
    net.ϕ(vcat(T, S))
end

"""
    pooling_matrices(design; nested = true, weighted = false) -> (Pc, wc, logm)
"""
function pooling_matrices(design::ARDDesign; nested::Bool = true, weighted::Bool = false)
    n = design.n
    w = weighted ? design.weights : ones(n)
    if nested
        cid, sizes = cluster_index(design)
        C = length(sizes)
        wsum = zeros(C)
        for i in 1:n
            wsum[cid[i]] += w[i]
        end
        Pc = zeros(Float32, n, C)
        for i in 1:n
            Pc[i, cid[i]] = w[i] / wsum[cid[i]]
        end
        wc = reshape(Float32.(wsum ./ sum(w)), C, 1)
        logm = reshape(Float32.(log.(sizes)), 1, C)
    else
        Pc = reshape(Float32.(w ./ sum(w)), n, 1)
        wc = ones(Float32, 1, 1)
        logm = fill(Float32(log(n)), 1, 1)
    end
    Pc, wc, logm
end

"""
    pilot_standardisation(model, design, prior; n = 512, seed = 1) -> (μ, σ)

Means and sds of the expert summaries over `n` prior-predictive data sets,
used to standardise the summaries inside the network.
"""
function pilot_standardisation(model::ARDModel, design::ARDDesign, prior::NSUMPrior;
                               n::Int = 512, seed::Integer = 1)
    rng = Xoshiro(seed)
    b = make_simulator(model, design, prior; rng)(make_sampler(prior; rng)(n))
    μ = vec(mean(b.S; dims = 2))
    σ = max.(vec(std(b.S; dims = 2)), 1.0f-3)
    Float32.(μ), Float32.(σ)
end

"""
    build_summary_network(design, nout, standardisation; nested = true, weighted = false,
                          width = 128, depth = 2, h1 = 64, h2 = 64)

`standardisation = (μ, σ)` from [`pilot_standardisation`](@ref).
"""
function build_summary_network(design::ARDDesign, nout::Int, standardisation;
                               nested::Bool = true, weighted::Bool = false,
                               width::Int = 128, depth::Int = 2, h1::Int = 64, h2::Int = 64)
    Pc, wc, logm = pooling_matrices(design; nested, weighted)
    μ, σ = standardisation
    ψ1 = _mlp(n_columns(design), width, depth, h1)
    ψ2 = _mlp(h1 + 1, width, depth, h2)
    ϕ = _mlp(h2 + length(μ), width, depth, nout)
    ARDSummaryNetwork(ψ1, ψ2, ϕ, Pc, wc, logm, μ, σ)
end

# ---------------------------------------------------------------------------
# NBE
# ---------------------------------------------------------------------------

"""
    SharedQuantileEstimator(network, probs, d)

`network` maps a batch to a `(d·T) × B` matrix of raw outputs, with rows in
blocks of d (one block per probability level). The estimator returns the
monotone quantiles on the unbounded scale, in the layout that
`NeuralEstimators.quantileloss` expects.
"""
struct SharedQuantileEstimator{N, P <: AbstractVector{Float32}}
    network::N
    probs::P        # a CuArray after gpu(est); quantileloss moves τ to the predictions' device anyway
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

"""
    build_quantile_estimator(design, prior, standardisation; probs = DEFAULT_PROBS,
                             summary_dim = 64, kwargs...)

The NBE: an `ARDSummaryNetwork` emitting `summary_dim` features, then a head
MLP emitting d × T raw quantiles. `kwargs` go to `build_summary_network`.
The head is `est.network[2]`, and the summary network is `est.network[1]`.
"""
function build_quantile_estimator(design::ARDDesign, prior::NSUMPrior, standardisation;
                                  probs = DEFAULT_PROBS, summary_dim::Int = 64,
                                  width::Int = 128, kwargs...)
    issorted(probs) || error("probs must be sorted")
    d = nparams(prior)
    summ = build_summary_network(design, summary_dim, standardisation; width, kwargs...)
    head = _mlp(summary_dim, width, 2, d * length(probs))
    SharedQuantileEstimator(Chain(summ, head), Float32.(probs), d)
end

# ---------------------------------------------------------------------------
# NPE on the frozen NBE summary network
# ---------------------------------------------------------------------------

"""A wrapper that stops a layer from being trained (and from being differentiated)."""
struct Frozen{M}
    m::M
end
Flux.@layer Frozen trainable=()
(f::Frozen)(x) = Flux.ChainRulesCore.ignore_derivatives(() -> f.m(x))

"""
    build_npe(nbe; dstar = 2d, num_coupling_layers = 6)

A `PosteriorEstimator` whose summary is the NBE's (frozen) summary network,
followed by a trainable adapter Dense layer and a normalising flow. Its draws
are on the unbounded scale; use [`posterior_draws`](@ref).
"""
function build_npe(nbe::SharedQuantileEstimator; dstar::Int = 2 * nbe.d, num_coupling_layers::Int = 6)
    summ = nbe.network[1]
    r = size(summ.ϕ[end].weight, 1)
    net = Chain(Frozen(summ), Dense(r => dstar))
    PosteriorEstimator(net, nbe.d, dstar; num_coupling_layers)
end

"""
    build_posterior_estimator(design, prior, standardisation; dstar = 2d, num_coupling_layers = 6, kwargs...)

A standalone NPE with its own trainable summary network (no sharing).
"""
function build_posterior_estimator(design::ARDDesign, prior::NSUMPrior, standardisation;
                                   dstar::Int = 2 * nparams(prior), num_coupling_layers::Int = 6, kwargs...)
    net = build_summary_network(design, dstar, standardisation; kwargs...)
    PosteriorEstimator(net, nparams(prior), dstar; num_coupling_layers)
end

# ---------------------------------------------------------------------------
# Simulation for training
# ---------------------------------------------------------------------------

"""
    make_sampler(prior; rng) -> K -> Float32 d×K matrix on the unbounded scale
"""
function make_sampler(prior::NSUMPrior; rng::AbstractRNG = Random.default_rng())
    T = BoundedTransform(prior)
    K -> Float32.(to_unbounded(T, Float64.(sample_thetas(prior, K, rng))))
end

"""
    make_simulator(model, design, prior; rng) -> U -> ARDBatch

Maps a d×K batch on the unbounded scale back to θ and simulates one data set
per column. Columns run in parallel threads, each with its own seed drawn
from `rng`, so results are reproducible for any thread count.
"""
function make_simulator(model::ARDModel, design::ARDDesign, prior::NSUMPrior;
                        rng::AbstractRNG = Random.default_rng())
    T = BoundedTransform(prior)
    ec = ExpertConfig(design)
    pool = ScratchPool(design.n, ec; counts = true)      # working arrays reused across calls
    function (U::AbstractMatrix)
        Θ = from_unbounded(T, Float64.(U))
        K = size(Θ, 2)
        seeds = rand(rng, UInt64, K)
        # simulate and featurise each data set on the same task, with a count buffer and summary
        # scratch from the pool (the counts are consumed before the next draw into the buffer)
        X = Array{Float32}(undef, n_columns(design), design.n, K)
        S = Matrix{Float32}(undef, summary_dim(ec), K)
        _foreach_chunk(K, pool) do j, scr, Ybuf
            _featurise!(X, S, j, simulate(model, Θ[:, j], design; rng = Xoshiro(seeds[j]), Y = Ybuf), ec, scr)
        end
        ARDBatch(X, S)
    end
end

"""
    simulate_test_set(model, design, prior; N, seed) -> (Θ::Matrix{Float64}, Ys::Vector{Matrix{Int}})

A fixed, reproducible test set: θ from the prior and one data set per θ. The
same `seed` gives the same data on any machine and thread count, so the
neural and HMC assessments use identical data sets.
"""
function simulate_test_set(model::ARDModel, design::ARDDesign, prior::NSUMPrior; N::Int, seed::Integer)
    rng = Xoshiro(seed)
    Θ = reduce(hcat, [sample_theta(prior, rng) for _ in 1:N])
    seeds = rand(rng, UInt64, N)
    Ys = Vector{Matrix{Int}}(undef, N)
    Threads.@threads for j in 1:N
        Ys[j] = simulate(model, Θ[:, j], design; rng = Xoshiro(seeds[j]))
    end
    Θ, Ys
end

# ---------------------------------------------------------------------------
# Prefetching: simulate the next batches while the network trains
# ---------------------------------------------------------------------------

# In a batch job stdout is a file, which Julia flushes only when its buffer fills or the process
# exits, so a SLURM log would show no training progress until the end. The training loop calls
# `pf.sampler` once per batch on the main task, so the flush lives there, at most once every
# NEURALNSUM_FLUSH_SECONDS (default 60). A separate flusher task does not work (checked): `sleep`
# needs the event loop, which does not run while the main thread trains, and a blocking sleep
# either stalls every GC (Libc.systemsleep) or, on an interactive thread, can occupy the main
# thread (Julia 1.12 puts it in the interactive pool) and deadlock training.
const _LAST_FLUSH = Ref(0.0)
function _flush_logs()
    t = time()
    every = parse(Float64, get(ENV, "NEURALNSUM_FLUSH_SECONDS", "60"))
    t - _LAST_FLUSH[] >= every || return nothing
    _LAST_FLUSH[] = t
    flush(stdout); flush(stderr)
    nothing
end

"""
    Prefetcher(model, design, prior; seed, batchsize, capacity = 4)

Overlaps simulation with training. A background task simulates training
batches of `batchsize` (θ on the unbounded scale, plus an `ARDBatch`) into a
bounded queue, so the CPU threads keep simulating while the network takes
its gradient steps (on the GPU, or on other CPU threads).

`pf.sampler` and `pf.simulator` plug into `NeuralEstimators.train` with
`simulate_just_in_time = true`. A call `sampler(batchsize)` pops the next
pre-simulated pair and returns its θ. The following `simulator(θ)` returns the
matching batch. Calls with any other size (the validation set) are simulated
directly from a separate random stream, so validation never draws from the
training queue. The single producer works through its stream in order, so a
run is reproducible for a given `seed`: the training batches are exactly those
of `make_sampler`/`make_simulator` with `Xoshiro(seed)`.

Call `stop!(pf)` when training ends; `train_*` do this for you. If the producer
fails, the error is re-raised in the training loop.
"""
mutable struct Prefetcher
    ch::Channel{Any}
    task::Task
    stash::Any
    batchsize::Int
    sampler::Function
    simulator::Function
end

function Prefetcher(model::ARDModel, design::ARDDesign, prior::NSUMPrior;
                    seed::Integer, batchsize::Integer, capacity::Integer = 4)
    rng_tr = Xoshiro(seed)
    s_tr = make_sampler(prior; rng = rng_tr)
    sim_tr = make_simulator(model, design, prior; rng = rng_tr)
    rng_va = Xoshiro(hash(seed, 0x76616c6964617465))        # separate validation stream
    s_va = make_sampler(prior; rng = rng_va)
    sim_va = make_simulator(model, design, prior; rng = rng_va)
    ch = Channel{Any}(capacity)
    task = Threads.@spawn begin
        try
            while true
                U = s_tr(batchsize)
                put!(ch, (U, sim_tr(U)))
            end
        catch e
            e isa InvalidStateException && return            # queue closed: training finished
            close(ch, e)                                      # surface the error to the consumer
        end
    end
    pf = Prefetcher(ch, task, nothing, Int(batchsize), identity, identity)
    pf.sampler = function (K)
        _flush_logs()
        K == pf.batchsize || return s_va(K)
        U, b = take!(pf.ch)
        pf.stash = (U, b)
        U
    end
    pf.simulator = function (U)
        st = pf.stash
        if st !== nothing && st[1] === U
            pf.stash = nothing
            return st[2]
        end
        sim_va(U)
    end
    pf
end

"""Stop the producer task of a [`Prefetcher`](@ref) and wait for it to finish."""
function stop!(pf::Prefetcher)
    isopen(pf.ch) && close(pf.ch)
    try
        wait(pf.task)
    catch
    end
    nothing
end

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

"""
    train_quantile_estimator(est, model, design, prior; seed = 1, K = 10_000, K_val = 2000,
                             epochs = 100, kwargs...)

Trains with simulation on the fly, just in time: each batch of θ and data is
freshly simulated, so the budget is K × (epochs run) data sets and memory
holds only a few batches plus the validation set. With `prefetch > 0` (the
default, 4), a [`Prefetcher`](@ref) simulates upcoming batches in the
background while the network trains; `prefetch = 0` simulates each batch in
turn. Other keywords (`stopping_epochs`, `use_gpu`, `savepath`, `optimiser`,
`verbose`) go to `NeuralEstimators.train`.
"""
function train_quantile_estimator(est::SharedQuantileEstimator, model::ARDModel,
                                  design::ARDDesign, prior::NSUMPrior;
                                  seed::Integer = 1, K::Integer = 10_000, K_val::Integer = 2000,
                                  epochs::Integer = 100, batchsize::Integer = 32, prefetch::Integer = 4,
                                  kwargs...)
    τ = est.probs
    loss = (q̂, θ) -> quantileloss(q̂, θ, τ)
    _train_jit(est, model, design, prior; seed, K, K_val, epochs, batchsize, prefetch, loss, kwargs...)
end

# Just-in-time training, with or without a Prefetcher (prefetch = queue capacity; 0 disables).
function _train_jit(est, model, design, prior; seed, K, K_val, epochs, batchsize, prefetch, kwargs...)
    if prefetch > 0
        pf = Prefetcher(model, design, prior; seed, batchsize, capacity = prefetch)
        try
            return NeuralEstimators.train(est, pf.sampler, pf.simulator;
                                          K, K_val, epochs, batchsize, simulate_just_in_time = true, kwargs...)
        finally
            stop!(pf)
        end
    else
        rng = Xoshiro(seed)
        s = make_sampler(prior; rng)
        return NeuralEstimators.train(est, K -> (_flush_logs(); s(K)), make_simulator(model, design, prior; rng);
                                      K, K_val, epochs, batchsize, simulate_just_in_time = true, kwargs...)
    end
end

"""
    train_npe(npe, model, design, prior; seed = 2, K = 10_000, K_val = 2000, epochs = 50, kwargs...)

As [`train_quantile_estimator`](@ref), for a `PosteriorEstimator` (the loss is
the negative log density, set by NeuralEstimators).
"""
function train_npe(npe::PosteriorEstimator, model::ARDModel, design::ARDDesign, prior::NSUMPrior;
                   seed::Integer = 2, K::Integer = 10_000, K_val::Integer = 2000,
                   epochs::Integer = 50, batchsize::Integer = 32, prefetch::Integer = 4, kwargs...)
    _train_jit(npe, model, design, prior; seed, K, K_val, epochs, batchsize, prefetch, kwargs...)
end

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

_apply(est, b::ARDBatch, use_gpu) = use_gpu ? cpu(gpu(est)(gpu(b))) : est(b)

"""
    use_cuda!()

Make `Flux.gpu` (and so NeuralEstimators' `use_gpu = true`) move data to CUDA. Call it
after `using CUDA`, when `CUDA.functional()`. Errors if `gpu` still returns CPU arrays.

Flux's `gpu` picks its device through MLDataDevices, which selects CUDA only if cuDNN.jl
is also loaded; without it `gpu(x)` silently returns `x`, and "GPU" training runs on the
CPU. cuDNN cannot be added to this Manifest without upgrading the pinned CUDA stack, and
none of these networks needs it (Dense layers and `batched_mul`, i.e. CUBLAS), so the
CUDA device is set directly, as the MLDataDevices documentation allows.
"""
function use_cuda!()
    MLD = Flux.MLDataDevices
    MLD.GPU_DEVICE[] = MLD.CUDADevice(nothing)
    MLD.get_device_type(gpu(zeros(Float32, 2))) <: MLD.CUDADevice ||
        error("Flux.gpu does not move arrays to CUDA: is CUDA.jl loaded and functional?")
    nothing
end

"""
    posterior_quantiles_batch(est, b::ARDBatch, prior; chunk = 128, use_gpu = false) -> d × T × m

Quantiles on the θ scale. `est` may be one estimator or a vector of ensemble
members; members are averaged on the unbounded scale (quantile averaging),
then mapped back.
"""
function posterior_quantiles_batch(est, b::ARDBatch, prior::NSUMPrior; chunk::Int = 128,
                                   use_gpu::Bool = false)
    members = est isa AbstractVector ? est : [est]
    T = BoundedTransform(prior)
    d, nT, m = members[1].d, length(members[1].probs), numobs(b)
    out = Array{Float64}(undef, d, nT, m)
    for r in Iterators.partition(1:m, chunk)
        bb = getobs(b, collect(r))
        raw = mean(Float64.(_apply(e, bb, use_gpu)) for e in members)
        for (jj, j) in enumerate(r)
            out[:, :, j] .= from_unbounded(T, reshape(raw[:, jj], d, nT))
        end
    end
    out
end

"""
    posterior_quantiles(est, data, prior) -> d × T matrix on the θ scale
"""
posterior_quantiles(est, data::ARDData, prior::NSUMPrior; kwargs...) =
    posterior_quantiles_batch(est, ard_batch(data), prior; kwargs...)[:, :, 1]

"""
    posterior_draws(npe, b::ARDBatch, prior, N; use_gpu = false) -> Vector of d × N matrices (θ scale)

`npe` may be one PosteriorEstimator or a vector of members; members
contribute equal numbers of draws (a mixture), to a total of N.
"""
function posterior_draws(npe, b::ARDBatch, prior::NSUMPrior, N::Int; use_gpu::Bool = false)
    members = npe isa AbstractVector ? npe : [npe]
    T = BoundedTransform(prior)
    Ns = [N ÷ length(members) + (j <= N % length(members)) for j in eachindex(members)]
    per = [begin
               dr = sampleposterior(e, b, Nj; use_gpu)
               dr isa AbstractMatrix ? [dr] : dr
           end for (e, Nj) in zip(members, Ns)]
    [from_unbounded(T, Float64.(reduce(hcat, (p[j] for p in per)))) for j in 1:numobs(b)]
end

"""
    summary_features(nbe, b::ARDBatch; chunk = 128, use_gpu = false) -> r × m

The learned summary statistics t(Z) of each data set: the output of the NBE's
summary network (`nbe.network[1]`). Used for out-of-distribution checks.
"""
function summary_features(est::SharedQuantileEstimator, b::ARDBatch; chunk::Int = 128, use_gpu::Bool = false)
    summ = est.network[1]
    reduce(hcat, [Float64.(_apply(summ, getobs(b, collect(r)), use_gpu)) for r in Iterators.partition(1:numobs(b), chunk)])
end
