# Calibration diagnostics for quantile, interval and posterior-draw estimators.

"""
    central_levels(probs) -> Vector of (level, lo_index, hi_index)

The central-interval levels that the quantile grid `probs` supports. For
example, the default grid gives 50/80/90/95%.
"""
function central_levels(probs::AbstractVector)
    out = Tuple{Float64, Int, Int}[]
    for (i, p) in enumerate(probs)
        p < 0.5 || continue
        j = findfirst(q -> isapprox(q, 1 - p; atol = 1e-6), probs)
        isnothing(j) || push!(out, (round(1 - 2 * Float64(p); digits = 4), i, j))
    end
    sort(out; by = first)
end

"""
    interval_at(Q, probs, level) -> (lo, hi)

For quantile arrays `Q` of size d × T × m, returns d × m matrices of interval
endpoints at the given central level.
"""
function interval_at(Q::AbstractArray{<:Real, 3}, probs, level::Real)
    lv = central_levels(probs)
    k = findfirst(x -> isapprox(x[1], level; atol = 1e-6), lv)
    isnothing(k) && error("level $level not supported by probs $probs")
    _, i, j = lv[k]
    Q[:, i, :], Q[:, j, :]
end

"""
    coverage_summary(Θ, Q, probs; names, prior_q = nothing) -> DataFrame

`Θ` holds the true values (d × m) and `Q` the estimated quantiles (d × T × m).
For each parameter and each supported central level, returns:
- the empirical coverage
- its Monte Carlo standard error sqrt(c(1 − c)/m)
- the mean interval width
- the posterior contraction 1 − width/prior width, if `prior_q` (d × T prior
  quantiles on the same grid) is given

It also returns the point metrics of the median.
"""
function coverage_summary(Θ::AbstractMatrix, Q::AbstractArray{<:Real, 3}, probs;
                          names = ["θ$i" for i in 1:size(Θ, 1)], prior_q = nothing)
    m = size(Θ, 2)
    rows = NamedTuple[]
    imed = findfirst(p -> isapprox(p, 0.5; atol = 1e-6), probs)
    for (lvl, i, j) in central_levels(probs), r in axes(Θ, 1)
        lo, hi = Q[r, i, :], Q[r, j, :]
        c = mean(lo .<= Θ[r, :] .<= hi)
        w = mean(hi .- lo)
        pw = isnothing(prior_q) ? NaN : prior_q[r, j] - prior_q[r, i]
        med = isnothing(imed) ? fill(NaN, m) : Q[r, imed, :]
        pm = point_metrics(Θ[r, :], med)
        push!(rows, (parameter = names[r], level = lvl, coverage = c,
                     mc_se = sqrt(c * (1 - c) / m), mean_width = w,
                     contraction = isnan(pw) ? NaN : 1 - w / pw,
                     bias = pm.bias, mae = pm.mae, rmse = pm.rmse, cor = pm.cor, m = m))
    end
    DataFrame(rows)
end

"""Bias, MAE, RMSE and Pearson correlation of point estimates `θ̂` against the truth `θ`."""
function point_metrics(θ::AbstractVector, θ̂::AbstractVector)
    e = θ̂ .- θ
    (bias = mean(e), mae = mean(abs.(e)), rmse = sqrt(mean(e .^ 2)),
     cor = all(isfinite, θ̂) ? cor(θ, θ̂) : NaN)
end

"""
    binned_coverage(θ, lo, hi, x; nbins = 10) -> DataFrame

Coverage and mean width within quantile bins of a covariate `x`, such as the
true value or the expected total count λ_k = n E[d] p_k. Each bin also gets a
binomial Monte Carlo standard error.
"""
function binned_coverage(θ::AbstractVector, lo::AbstractVector, hi::AbstractVector,
                         x::AbstractVector; nbins::Int = 10)
    edges = quantile(x, range(0, 1; length = nbins + 1))
    rows = NamedTuple[]
    for b in 1:nbins
        idx = b == nbins ? (edges[b] .<= x .<= edges[b + 1]) : (edges[b] .<= x .< edges[b + 1])
        k = sum(idx)
        k == 0 && continue
        c = mean(lo[idx] .<= θ[idx] .<= hi[idx])
        push!(rows, (bin = b, x_mid = median(x[idx]), n = k, coverage = c,
                     mc_se = sqrt(c * (1 - c) / k), mean_width = mean(hi[idx] .- lo[idx])))
    end
    DataFrame(rows)
end

"""Posterior contraction 1 − width/prior_width."""
contraction(width, prior_width) = 1 .- width ./ prior_width

"""
    sbc_ranks(Θ, draws) -> d × m matrix of ranks

`draws[j]` is the d × N matrix of posterior draws for data set j. The
simulation-based calibration rank (Talts et al. 2018) counts the draws that
fall below the true value.
"""
function sbc_ranks(Θ::AbstractMatrix, draws::AbstractVector)
    [sum(draws[j][r, :] .< Θ[r, j]) for r in axes(Θ, 1), j in axes(Θ, 2)]
end

"""Convert a vector of d × N draw matrices into a d × T × m quantile array, for use with `coverage_summary`."""
function draws_to_quantiles(draws::AbstractVector, probs)
    d = size(draws[1], 1)
    Q = Array{Float64}(undef, d, length(probs), length(draws))
    for j in eachindex(draws), r in 1:d
        Q[r, :, j] .= quantile(Float64.(draws[j][r, :]), probs)
    end
    Q
end

"""
    sbc_uniformity(ranks, N; nbins = 20) -> DataFrame

A χ² test of uniformity for each parameter's SBC ranks (0…N, where N is the
number of draws per data set), using `nbins` equal-width bins. Reports the
statistic and p-value per parameter.
"""
function sbc_uniformity(ranks::AbstractMatrix, N::Integer; nbins::Int = 20)
    d, m = size(ranks)
    rows = NamedTuple[]
    for r in 1:d
        counts = zeros(Int, nbins)
        for j in 1:m
            b = min(nbins, 1 + floor(Int, ranks[r, j] / (N + 1) * nbins))
            counts[b] += 1
        end
        e = m / nbins
        χ2 = sum((counts .- e) .^ 2 ./ e)
        push!(rows, (param = r, chisq = χ2, df = nbins - 1, p = ccdf(Chisq(nbins - 1), χ2),
                     max_bin_dev = maximum(abs.(counts ./ e .- 1))))
    end
    DataFrame(rows)
end

"""
    tarp(Θ, draws; scale, rng, αs = 0:0.01:1) -> (αs, ecp, max_dev)

TARP coverage test (Lemos et al. 2023). For each test data set j, draw a
reference point θ_ref uniformly in the bounding box of the true parameters,
and compute f_j, the fraction of posterior draws closer to θ_ref than the true
θ_j. The expected coverage ECP(α) = mean_j 1{f_j < α} equals α for a
calibrated posterior. Distances are Euclidean after dividing each coordinate
by `scale` (default: the sd of the true parameters). Returns the ECP curve and
its maximum absolute deviation from the diagonal.
"""
function tarp(Θ::AbstractMatrix, draws::AbstractVector; scale = vec(std(Θ; dims = 2)),
              rng::AbstractRNG = Random.default_rng(), αs = 0:0.01:1)
    d, m = size(Θ)
    lo = vec(minimum(Θ; dims = 2)); hi = vec(maximum(Θ; dims = 2))
    f = Vector{Float64}(undef, m)
    for j in 1:m
        ref = lo .+ rand(rng, d) .* (hi .- lo)
        dt = sqrt(sum(abs2, (Θ[:, j] .- ref) ./ scale))
        D = draws[j]
        dd = [sqrt(sum(abs2, (D[:, s] .- ref) ./ scale)) for s in axes(D, 2)]
        f[j] = mean(dd .< dt)
    end
    ecp = [mean(f .< α) for α in αs]
    (αs = collect(αs), ecp, max_dev = maximum(abs.(ecp .- αs)))
end

# ---------------------------------------------------------------------------
# Out-of-distribution (OOD) checks in a summary space
# ---------------------------------------------------------------------------

"""
    OODReference

Mahalanobis reference for data sets in a summary space: centre μ and inverse
covariance W, fitted on one half of a reference sample (prior-predictive
summaries). Also the sorted squared distances of the other half, which
calibrate a percentile without in-sample optimism.
"""
struct OODReference
    μ::Vector{Float64}
    W::Matrix{Float64}
    ref::Vector{Float64}
end

"""
    ood_reference(T; shrink = 0.1) -> OODReference

`T` is r × m: one column of summaries per prior-predictive data set. The
covariance is shrunk towards its diagonal, (1 − shrink)·S + shrink·diag(S), so
it stays invertible when r is large relative to m.
"""
function ood_reference(T::AbstractMatrix; shrink::Real = 0.1)
    m = size(T, 2)
    m >= 20 || error("need at least 20 reference data sets")
    h = m ÷ 2
    F = Float64.(T[:, 1:h]); H = Float64.(T[:, (h + 1):end])
    μ = vec(mean(F; dims = 2))
    S = cov(F; dims = 2)
    D = Diagonal(diag(S))
    Ss = (1 - shrink) .* S .+ shrink .* D + 1e-8 * I
    W = inv(Symmetric(Matrix(Ss)))
    ref = sort([_mahal2(μ, W, c) for c in eachcol(H)])
    OODReference(μ, Matrix(W), ref)
end

_mahal2(μ, W, t) = (x = t .- μ; dot(x, W * x))

"""
    ood_percentile(ref, t) -> Float64

The fraction of held-out reference data sets that are closer to the centre
than `t` (one summary vector, or the columns of a matrix). Values near 1 mean
`t` is unlike the training distribution. 0.99 is the flag threshold used in
the scripts.
"""
ood_percentile(r::OODReference, t::AbstractVector) =
    searchsortedfirst(r.ref, _mahal2(r.μ, r.W, Float64.(t))) / (length(r.ref) + 1)
ood_percentile(r::OODReference, T::AbstractMatrix) = [ood_percentile(r, c) for c in eachcol(T)]
