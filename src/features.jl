# Network inputs: per-respondent features, set-level expert summaries, and the
# batch container that carries both.
#
# Each simulated data set has two parts:
#   X: log(1 + y_ik), with one column per respondent (K_total × n, plus any
#      auxiliary columns of the design), and
#   S: a vector of expert summaries, computed on the CPU at simulation time
#      (Killworth estimates, zero fractions, item means, heaping, concavity,
#      residual correlation structure and cluster ICCs).
# A batch of B data sets is an `ARDBatch` with X as a K_total × n × B array
# and S as an s × B matrix. The estimators are design-specific: n, the
# clusters and the weights are fixed, so every data set in a batch has the
# same shape.
#
# The legacy encoding appended the K′ known prevalences to every respondent's
# row. Those values are constant within a design, so they carried no
# information, and it had no set-level summaries.

"""
    encode(Y) -> Float32 matrix (K_total × n)

The per-respondent input: log(1 + y_ik), with one column per respondent.
"""
encode(Y::AbstractMatrix{<:Integer}) = permutedims(log1p.(Float32.(Y)))
encode(data::ARDData) = encode(data.Y)

# ---------------------------------------------------------------------------
# Expert summaries
# ---------------------------------------------------------------------------

"""
    ExpertConfig(design)

Everything the expert summaries need to know about a design: K′, K, the known
prevalences and the cluster structure.
"""
struct ExpertConfig
    Kk::Int
    Kh::Int
    p_known::Vector{Float64}
    cid::Vector{Int}
    sizes::Vector{Int}
    Ka::Int                       # auxiliary columns after the ARD items (0 for ARD-only designs)
end
ExpertConfig(Kk, Kh, p_known, cid, sizes) = ExpertConfig(Kk, Kh, p_known, cid, sizes, 0)
function ExpertConfig(design::ARDDesign)
    cid, sizes = cluster_index(design)
    ExpertConfig(K_known(design), K_hidden(design), design.p_known, cid, sizes, K_aux(design))
end

"""Names of the entries of [`expert_summaries`](@ref), in order."""
function expert_names(c::ExpertConfig)
    vcat(["mean_log1p_dhat", "sd_log1p_dhat"],
         ["killworth_logp_h$k" for k in 1:c.Kh], ["zero_frac_h$k" for k in 1:c.Kh],
         ["log_mean_item$k" for k in 1:(c.Kk + c.Kh)],
         ["heap5_ge5", "heap5_ge10", "concavity_slope",
          "resid_cor_mean", "resid_cor_sd", "resid_eig1", "resid_eig2", "resid_eig3",
          "icc_resid_pooled", "icc_log_degree", "zero_frac_known"],
         ["log_mean_aux$a" for a in 1:c.Ka])
end
summary_dim(c::ExpertConfig) = length(expert_names(c))

# Counts are small non-negative integers, so their logs come from tables (the
# simulation hot path at the ESPHS design). `_log1p_count` is bit-identical to
# log1p(Float32(y)); `_log_half(y)` is log(y + 0.5).
const _LOG_TABLE_N = 4096
const _LOG1P_F32 = Float32[log1p(Float32(y)) for y in 0:(_LOG_TABLE_N - 1)]
const _LOG_HALF = [log(y + 0.5) for y in 0:(_LOG_TABLE_N - 1)]
@inline _log1p_count(y::Integer) = 0 <= y < _LOG_TABLE_N ? @inbounds(_LOG1P_F32[y + 1]) : log1p(Float32(y))
@inline _log_half(y::Integer) = 0 <= y < _LOG_TABLE_N ? @inbounds(_LOG_HALF[y + 1]) : log(y + 0.5)

"""
    SummaryScratch(n, Kk)

Working arrays of [`expert_summaries`](@ref) for an n-respondent design with Kk known
populations, reused across data sets to cut allocation (and garbage collection, which
stops every thread) in the training simulator. Every entry used is overwritten per call.
"""
struct SummaryScratch
    R::Matrix{Float64}        # n × Kk leave-one-out residuals
    tot::Vector{Int}          # n known-population row totals
    d̂::Vector{Float64}        # n Killworth degrees
    ld::Vector{Float64}       # n log1p degrees
    cache::Vector{Float64}    # log-term cache, grown as needed
end
SummaryScratch(n::Int, Kk::Int) = SummaryScratch(Matrix{Float64}(undef, n, Kk), Vector{Int}(undef, n),
                                                 Vector{Float64}(undef, n), Vector{Float64}(undef, n), Float64[])

"""
    expert_summaries(c::ExpertConfig, Y; scratch) -> Vector{Float32}

Set-level summaries of one data set `Y` (n × (K′+K), or n × (K′+K+A) with auxiliary
columns), in the order of [`expert_names`](@ref). Ratios are smoothed, so every entry is
finite for any data set, including all-zero columns. The ARD summaries use only the K′+K
ARD columns; each auxiliary column adds its log mean.
"""
function expert_summaries(c::ExpertConfig, Yall::AbstractMatrix{<:Integer};
                          scratch::SummaryScratch = SummaryScratch(size(Yall, 1), c.Kk))
    n, Kall = size(Yall)
    size(scratch.R) == (n, c.Kk) || error("scratch is for $(size(scratch.R, 1)) × $(size(scratch.R, 2)); need $n × $(c.Kk)")
    K = c.Kk + c.Kh
    Kall == K + c.Ka || error("Y has $Kall columns; the design has $K ARD and $(c.Ka) auxiliary columns")
    Y = view(Yall, :, 1:K)            # the ARD items; the auxiliary columns are summarised at the end
    R, tot, d̂, ld = scratch.R, scratch.tot, scratch.d̂, scratch.ld
    Kk, Kh = c.Kk, c.Kh
    Yk = view(Y, :, 1:Kk)
    P = sum(c.p_known)
    fill!(tot, 0)
    @inbounds for k in 1:Kk, i in 1:n                  # integer sums: exact in any order
        tot[i] += Yk[i, k]
    end
    d̂ .= tot ./ P
    ld .= log1p.(d̂)
    Yh = view(Y, :, (Kk + 1):K)
    logp̂ = log.((vec(sum(Yh; dims = 1)) .+ 0.5) ./ (sum(d̂) + 1.0))
    zh = [count(iszero, view(Yh, :, k)) / n for k in 1:Kh]
    lmean = log.(vec(mean(Y; dims = 1)) .+ 0.01)
    # heaping: share of responses ≥ 5 (≥ 10) that are multiples of 5, smoothed
    ge5 = 0; m5 = 0; ge10 = 0; m10 = 0
    @inbounds for y in Y
        if y >= 5
            ge5 += 1; m5 += (y % 5 == 0)
            if y >= 10
                ge10 += 1; m10 += (y % 5 == 0)
            end
        end
    end
    h5 = (m5 + 0.5) / (ge5 + 1); h10 = (m10 + 0.5) / (ge10 + 1)
    # concavity slope: log mean report on log p over the known populations
    lp = log.(c.p_known)
    lm = lmean[1:Kk]
    slope = cov(lp, lm) / var(lp)
    # residuals against the leave-one-out Killworth degree
    # R (n × Kk, scratch: every entry is overwritten) holds them
    # The log term depends on (k, m = tot_i − y_ik) only, and m takes few distinct values, so
    # it is cached per k (NaN = not yet computed); same expression, so identical values.
    mmax = maximum(tot)
    usecache = mmax <= 1_000_000 && all(>=(0), Yk)
    cache = scratch.cache
    usecache && length(cache) < mmax + 1 && resize!(cache, mmax + 1)
    @inbounds for k in 1:Kk
        usecache && fill!(view(cache, 1:(mmax + 1)), NaN)
        for i in 1:n
            m = tot[i] - Yk[i, k]
            lt = usecache ? cache[m + 1] : NaN
            if isnan(lt)
                dloo = m / (P - c.p_known[k])
                lt = log(dloo * c.p_known[k] + 0.5)
                usecache && (cache[m + 1] = lt)
            end
            R[i, k] = _log_half(Yk[i, k]) - lt
        end
    end
    # correlation without copying R: standardise its columns in place (constant
    # columns become 0 and get unit self-correlation), then C = RᵀR/(n − 1).
    # The ICCs below are invariant to this per-column centring and scaling.
    for k in 1:Kk
        col = view(R, :, k)
        μk = mean(col); sk = std(col; mean = μk)
        if sk > 0 && isfinite(sk)
            col .= (col .- μk) ./ sk
        else
            col .= 0
        end
    end
    C = (R' * R) ./ (n - 1)
    for k in 1:Kk
        C[k, k] = 1.0
    end
    off = [C[i, j] for j in 1:Kk for i in 1:(j - 1)]
    ev = sort(eigvals(Symmetric(C)); rev = true) ./ Kk
    # cluster ICCs (0 for unclustered designs)
    G = length(c.sizes)
    if G > 1
        n0 = (n - sum(abs2, c.sizes) / n) / (G - 1)
        iccs = _icc_fast(R, c.cid, G, c.sizes, n0)
        fin = filter(isfinite, iccs)
        icc_r = isempty(fin) ? 0.0 : mean(fin)
        icd = _icc_fast(reshape(ld, n, 1), c.cid, G, c.sizes, n0)[1]
        icc_d = isfinite(icd) ? icd : 0.0
    else
        icc_r = 0.0; icc_d = 0.0
    end
    s = vcat(mean(ld), std(ld), logp̂, zh, lmean,
             h5, h10, slope, mean(off), std(off), ev[1], ev[2], ev[3],
             icc_r, icc_d, count(iszero, Yk) / length(Yk))
    if c.Ka > 0
        s = vcat(s, log.(vec(mean(view(Yall, :, (K + 1):Kall); dims = 1)) .+ 0.01))
    end
    Float32.(ifelse.(isfinite.(s), s, 0.0))
end

# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------

"""
    ARDBatch(X, S)

A batch of B data sets: `X` is K_total × n × B (log1p counts) and `S` is
s × B (expert summaries). It supports `numobs`/`getobs`, so NeuralEstimators
can batch it, and Flux's `gpu`/`cpu`/`f32` can move it.
"""
struct ARDBatch{A, M}
    X::A
    S::M
end
Flux.@layer ARDBatch
MLUtils.numobs(b::ARDBatch) = size(b.X, 3)
MLUtils.getobs(b::ARDBatch, i::Integer) = getobs(b, i:i)
MLUtils.getobs(b::ARDBatch, i) = ARDBatch(b.X[:, :, i], b.S[:, i])
Base.length(b::ARDBatch) = numobs(b)

"""
    ard_batch(Ys, c::ExpertConfig) -> ARDBatch

Build a batch from count matrices (each n × K_total). The expert summaries are
computed in parallel threads.
"""
function ard_batch(Ys::AbstractVector{<:AbstractMatrix{<:Integer}}, c::ExpertConfig)
    B = length(Ys)
    n, K = size(Ys[1])
    X = Array{Float32}(undef, K, n, B)
    S = Matrix{Float32}(undef, summary_dim(c), B)
    _foreach_chunk(B, ScratchPool(n, c)) do b, scr, _
        Y = Ys[b]
        size(Y) == (n, K) || error("all data sets in a batch must have the same design")
        _featurise!(X, S, b, Y, c, scr)
    end
    ARDBatch(X, S)
end

# Write data set `Y` into slot b of a batch: log1p counts into X[:, :, b], summaries into S[:, b].
function _featurise!(X::Array{Float32, 3}, S::Matrix{Float32}, b::Int, Y::AbstractMatrix{<:Integer},
                     c::ExpertConfig, scratch::SummaryScratch)
    n, K = size(Y)
    (K, n) == (size(X, 1), size(X, 2)) || error("data set is $n × $K; the batch expects $(size(X, 2)) × $(size(X, 1))")
    @inbounds for i in 1:n, k in 1:K
        X[k, i, b] = _log1p_count(Y[i, k])
    end
    S[:, b] .= expert_summaries(c, Y; scratch)
    nothing
end

# Working arrays for one task: the summaries' scratch, and (for the simulator) a count buffer.
const _TaskScratch = Tuple{SummaryScratch, Union{Nothing, Matrix{Int}}}

"""
    ScratchPool(n, c::ExpertConfig; counts = false)

Per-task working arrays, kept between calls. The training simulator is called once per batch
(64 data sets), so giving every task new arrays on each call would still allocate about 1 MB per
task per batch; a pool owned by the simulator reuses them for the whole run. With
`counts = true` each item also holds an n × K_total count buffer. Thread-safe.
"""
struct ScratchPool
    n::Int
    c::ExpertConfig
    counts::Bool
    items::Vector{_TaskScratch}
    lock::ReentrantLock
end
ScratchPool(n::Int, c::ExpertConfig; counts::Bool = false) =
    ScratchPool(n, c, counts, _TaskScratch[], ReentrantLock())

function _acquire(p::ScratchPool)::_TaskScratch
    lock(p.lock) do
        isempty(p.items) || return pop!(p.items)
        (SummaryScratch(p.n, p.c.Kk), p.counts ? Matrix{Int}(undef, p.n, p.c.Kk + p.c.Kh + p.c.Ka) : nothing)
    end
end
_release(p::ScratchPool, x::_TaskScratch) = (lock(() -> push!(p.items, x), p.lock); nothing)

# Run f(b, scratch, Y) for b in 1:B on parallel tasks, one per chunk of indices, each with
# working arrays from `pool` (Y is the count buffer, or nothing without `counts`). Results do
# not depend on the chunking or on which arrays a task gets.
function _foreach_chunk(f, B::Int, pool::ScratchPool)
    nchunks = min(B, Threads.nthreads())
    @sync for r in Iterators.partition(1:B, cld(B, nchunks))
        Threads.@spawn begin
            item = _acquire(pool)
            try
                scr, Y = item
                for b in r
                    f(b, scr, Y)
                end
            finally
                _release(pool, item)
            end
        end
    end
    nothing
end

ard_batch(datas::AbstractVector{<:ARDData}) = ard_batch([d.Y for d in datas], ExpertConfig(datas[1].design))
ard_batch(data::ARDData) = ard_batch([data])
