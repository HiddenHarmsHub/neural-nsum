# Network inputs: per-respondent features, set-level expert summaries, and the
# batch container that carries both.
#
# Each simulated data set has two parts:
#   X: log(1 + y_ik), with one column per respondent (K_total × n), and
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
end
function ExpertConfig(design::ARDDesign)
    cid, sizes = cluster_index(design)
    ExpertConfig(K_known(design), K_hidden(design), design.p_known, cid, sizes)
end

"""Names of the entries of [`expert_summaries`](@ref), in order."""
function expert_names(c::ExpertConfig)
    vcat(["mean_log1p_dhat", "sd_log1p_dhat"],
         ["killworth_logp_h$k" for k in 1:c.Kh], ["zero_frac_h$k" for k in 1:c.Kh],
         ["log_mean_item$k" for k in 1:(c.Kk + c.Kh)],
         ["heap5_ge5", "heap5_ge10", "concavity_slope",
          "resid_cor_mean", "resid_cor_sd", "resid_eig1", "resid_eig2", "resid_eig3",
          "icc_resid_pooled", "icc_log_degree", "zero_frac_known"])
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
    expert_summaries(c::ExpertConfig, Y) -> Vector{Float32}

Set-level summaries of one data set `Y` (n × (K′+K)), in the order of
[`expert_names`](@ref). Ratios are smoothed, so every entry is finite for any
data set, including all-zero columns.
"""
function expert_summaries(c::ExpertConfig, Y::AbstractMatrix{<:Integer};
                          R::Matrix{Float64} = Matrix{Float64}(undef, size(Y, 1), c.Kk))
    n, K = size(Y)
    size(R) == (n, c.Kk) || error("scratch R must be n × K_known")
    Kk, Kh = c.Kk, c.Kh
    Yk = view(Y, :, 1:Kk)
    P = sum(c.p_known)
    d̂ = vec(sum(Yk; dims = 2)) ./ P
    ld = log1p.(d̂)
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
    tot = vec(sum(Yk; dims = 2))
    # R (n × Kk, scratch: every entry is overwritten) holds them
    # The log term depends on (k, m = tot_i − y_ik) only, and m takes few distinct values, so
    # it is cached per k (NaN = not yet computed); same expression, so identical values.
    mmax = maximum(tot)
    cache = (mmax <= 1_000_000 && all(>=(0), Yk)) ? Vector{Float64}(undef, mmax + 1) : nothing
    @inbounds for k in 1:Kk
        isnothing(cache) || fill!(cache, NaN)
        for i in 1:n
            m = tot[i] - Yk[i, k]
            lt = isnothing(cache) ? NaN : cache[m + 1]
            if isnan(lt)
                dloo = m / (P - c.p_known[k])
                lt = log(dloo * c.p_known[k] + 0.5)
                isnothing(cache) || (cache[m + 1] = lt)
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
    _foreach_chunk(B, n, c) do b, R
        Y = Ys[b]
        size(Y) == (n, K) || error("all data sets in a batch must have the same design")
        _featurise!(X, S, b, Y, c, R)
    end
    ARDBatch(X, S)
end

# Write data set `Y` into slot b of a batch: log1p counts into X[:, :, b], summaries into S[:, b].
function _featurise!(X::Array{Float32, 3}, S::Matrix{Float32}, b::Int, Y::AbstractMatrix{<:Integer},
                     c::ExpertConfig, R::Matrix{Float64})
    n, K = size(Y)
    (K, n) == (size(X, 1), size(X, 2)) || error("data set is $n × $K; the batch expects $(size(X, 2)) × $(size(X, 1))")
    @inbounds for i in 1:n, k in 1:K
        X[k, i, b] = _log1p_count(Y[i, k])
    end
    S[:, b] .= expert_summaries(c, Y; R)
    nothing
end

# Run f(b, R) for b in 1:B on parallel tasks, one per chunk of indices, each with its own
# n × K_known scratch matrix R for the summaries (so a batch allocates it once per task, not
# once per data set). With `counts = true`, f(b, R, Y) also gets a per-task n × K_total
# count buffer for the simulator. Results do not depend on the chunking.
function _foreach_chunk(f, B::Int, n::Int, c::ExpertConfig; counts::Bool = false)
    nchunks = min(B, Threads.nthreads())
    @sync for r in Iterators.partition(1:B, cld(B, nchunks))
        Threads.@spawn begin
            R = Matrix{Float64}(undef, n, c.Kk)
            if counts
                Y = Matrix{Int}(undef, n, c.Kk + c.Kh)
                for b in r
                    f(b, R, Y)
                end
            else
                for b in r
                    f(b, R)
                end
            end
        end
    end
    nothing
end

ard_batch(datas::AbstractVector{<:ARDData}) = ard_batch([d.Y for d in datas], ExpertConfig(datas[1].design))
ard_batch(data::ARDData) = ard_batch([data])
