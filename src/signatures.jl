# Empirical signatures of each mechanism, computed on the known-population block
# (gate G1 of the revision plan).
#
# Only the K′ known-population columns are used, because their sizes are known.
# The hidden-population responses therefore stay untouched for the later
# estimation, and the data are not used twice. All statistics are unweighted:
# they check the response process, not population totals.
#
# Mechanism → signature → statistic
#   shared local networks (clustered)    → within-cluster correlation of degree-adjusted residuals → ICC
#   block / latent homophily (SBM)       → correlated residuals across known populations            → eigen-structure
#   size-dependent reporting (enumerate/estimate) → reports rise less than proportionally with p_k  → concavity slope < 1
#   estimation regime                    → excess mass at multiples of 5 and 10                     → heaping
#   fatigue                              → reporting changes with questionnaire position            → position slopes
#   overdispersion / barrier effects     → Var > mean given degree                                   → ω_k

# ---------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------

"""
    known_residuals(data) -> n × K′ matrix

r_ik = log((y_ik + ½) / (d̂_{i,−k} p_k + ½)). The degree d̂_{i,−k} is the
leave-one-population-out Killworth degree. Any respondent-level multiplicative
factor (true degree, or a recall fraction common to all items) cancels in
r_ik. What remains is dependence beyond a scalar degree.
"""
function known_residuals(data::ARDData)
    Yk = known_block(data)
    p = data.design.p_known
    D = killworth_degrees_loo(Yk, p)
    log.((Yk .+ 0.5) ./ (D .* p' .+ 0.5))
end

"""Expected count μ_ik = d̂_{i,−k} p_k used for the zero and dispersion checks."""
_loo_means(data::ARDData) = killworth_degrees_loo(known_block(data), data.design.p_known) .* data.design.p_known'

# ---------------------------------------------------------------------------
# Intra-cluster correlation
# ---------------------------------------------------------------------------

"""
    oneway_icc(x, g)

One-way ANOVA estimator of the intra-class correlation of `x` within the groups
`g`, allowing unequal group sizes: (MSB − MSW)/(MSB + (n₀ − 1)MSW).
"""
function oneway_icc(x::AbstractVector, g::AbstractVector)
    groups = unique(g)
    G, N = length(groups), length(x)
    x̄ = mean(x)
    idx = Dict(gr => findall(==(gr), g) for gr in groups)
    ssb = sum(length(idx[gr]) * (mean(x[idx[gr]]) - x̄)^2 for gr in groups)
    ssw = sum(sum((x[idx[gr]] .- mean(x[idx[gr]])) .^ 2) for gr in groups)
    msb, msw = ssb / (G - 1), ssw / (N - G)
    n0 = (N - sum(length(idx[gr])^2 for gr in groups) / N) / (G - 1)
    (msb - msw) / (msb + (n0 - 1) * msw)
end

# Fast version for repeated permutations: precomputed group index vector 1..G.
function _icc_fast(X::AbstractMatrix, gid::Vector{Int}, G::Int, sizes::Vector{Int}, n0::Float64)
    N, K = size(X)
    out = Vector{Float64}(undef, K)
    sums = zeros(G)
    for k in 1:K
        fill!(sums, 0.0)
        @inbounds for i in 1:N
            sums[gid[i]] += X[i, k]
        end
        x̄ = sum(sums) / N
        ssb = 0.0
        @inbounds for gg in 1:G
            ssb += sizes[gg] * (sums[gg] / sizes[gg] - x̄)^2
        end
        sst = sum(x -> abs2(x - x̄), view(X, :, k))     # same summation order, no temporary
        msb, msw = ssb / (G - 1), (sst - ssb) / (N - G)
        out[k] = (msb - msw) / (msb + (n0 - 1) * msw)
    end
    out
end

function _permute_within(rng, labels::Vector{Int}, strata::Vector{Int})
    out = copy(labels)
    for s in unique(strata)
        idx = findall(==(s), strata)
        out[idx] = labels[idx[randperm(rng, length(idx))]]
    end
    out
end

"""
    cluster_icc(data; nperm = 999, rng) -> DataFrame

ICC of the degree-adjusted residuals within survey clusters, one row per known
population. Extra rows give the pooled mean over populations
(`"pooled_mean"`) and log(1 + d̂) (`"log_degree"`). There are two permutation
nulls, each with p-values:
- `p_global`: cluster labels permuted across all respondents.
- `p_within_region`: labels permuted within region, which tests clustering
  beyond regional differences.

Cluster sizes and region composition are preserved. The same permutation is
applied to every column, so the pooled statistic has a valid null.
"""
function cluster_icc(data::ARDData; nperm::Int = 999, rng::AbstractRNG = Random.default_rng())
    d = data.design
    R = known_residuals(data)
    ld = log1p.(killworth_degrees(data))
    X = hcat(R, ld)
    labels = d.cluster
    uniq = unique(labels)
    G = length(uniq)
    tomap = Dict(c => i for (i, c) in enumerate(uniq))
    gid = [tomap[c] for c in labels]
    sizes = [count(==(g), gid) for g in 1:G]
    N = length(gid)
    n0 = (N - sum(abs2, sizes) / N) / (G - 1)
    stat(g) = (v = _icc_fast(X, g, G, sizes, n0); vcat(v[1:end-1], mean(v[1:end-1]), v[end]))
    obs = stat(gid)
    nulls = Dict(:global => zeros(nperm, length(obs)), :region => zeros(nperm, length(obs)))
    ones_strata = ones(Int, N)
    for b in 1:nperm
        nulls[:global][b, :] .= stat(_permute_within(rng, gid, ones_strata))
        nulls[:region][b, :] .= stat(_permute_within(rng, gid, d.region))
    end
    pv(o, col) = (1 + sum(col .>= o)) / (nperm + 1)
    names = vcat(d.known_names, "pooled_mean", "log_degree")
    DataFrame(
        item = names,
        icc = obs,
        null_mean_global = vec(mean(nulls[:global]; dims = 1)),
        null_q95_global = [quantile(nulls[:global][:, j], 0.95) for j in eachindex(obs)],
        p_global = [pv(obs[j], nulls[:global][:, j]) for j in eachindex(obs)],
        null_mean_region = vec(mean(nulls[:region]; dims = 1)),
        null_q95_region = [quantile(nulls[:region][:, j], 0.95) for j in eachindex(obs)],
        p_within_region = [pv(obs[j], nulls[:region][:, j]) for j in eachindex(obs)],
    )
end

# ---------------------------------------------------------------------------
# Cluster vs interviewer decomposition (needs crossed interviewer ids)
# ---------------------------------------------------------------------------

# Σ_{i<j, g_i = g_j} z_i z_j and the number of such pairs, for one grouping
function _within_pair_sums(Z::AbstractMatrix, g::AbstractVector)
    groups = Dict{Any, Vector{Int}}()
    for (i, x) in enumerate(g)
        push!(get!(groups, x, Int[]), i)
    end
    S = zeros(size(Z, 2)); N = 0
    for idx in values(groups)
        m = length(idx)
        m < 2 && continue
        tot = vec(sum(view(Z, idx, :); dims = 1))
        sq = vec(sum(abs2, view(Z, idx, :); dims = 1))
        S .+= (tot .^ 2 .- sq) ./ 2
        N += m * (m - 1) ÷ 2
    end
    S, N
end

function _pair_correlations(Z, cluster, interviewer, match)
    cells = collect(zip(cluster, interviewer))
    Sc, Nc = _within_pair_sums(Z, collect(zip(cluster, match)))   # same cluster and match group
    Sa, Na = _within_pair_sums(Z, cluster)                         # same cluster, any match group
    Si, Ni = _within_pair_sums(Z, interviewer)
    Sb, Nb = _within_pair_sums(Z, cells)
    (cluster_only = (Sc .- Sb) ./ (Nc - Nb),        # same cluster, different interviewer
     interviewer_only = (Si .- Sb) ./ (Ni - Nb),    # different cluster, same interviewer
     both = Sb ./ Nb,                               # same cluster, same interviewer
     cross_match = Na == Nc ? fill(NaN, length(Sa)) : (Sa .- Sc) ./ (Na - Nc),  # same cluster, different match group
     npairs = (cluster_only = Nc - Nb, interviewer_only = Ni - Nb, both = Nb, cross_match = Na - Nc))
end

"""
    interviewer_decomposition(data, interviewer; match = nothing) -> DataFrame

Splits the within-cluster residual correlation into a cluster (shared-network)
part and an interviewer part. This uses the fact that interviewers are crossed
with clusters (in ESPHS, about 4 interviewers per cluster and 16 clusters per
interviewer). For each known population (plus the pooled mean and log Killworth
degree), the standardised residuals give the mean pairwise correlation among:
- `cluster_only`: same cluster, different interviewer. Estimates the cluster
  variance share (shared alters, local composition).
- `interviewer_only`: different cluster, same interviewer. Estimates the
  interviewer variance share.
- `both`: same cluster and interviewer. Estimates their sum plus any
  interaction.
- `cross_match` (only with `match`): same cluster, different match group.
  When interviewers are matched on that attribute, these pairs never share an
  interviewer, so this is a cluster effect free of interviewer effects. In
  ESPHS these are the opposite-sex pairs, and there are many of them.
Standard errors are delete-one-cluster jackknife SEs (`*_se`).

`match`, if given (for ESPHS: respondent sex), restricts every pair type to
pairs in the same `match` group and centres the residuals within each group
first. Use it when interviewers were assigned by a respondent attribute. ESPHS
interviewers are sex-matched (each interviewer saw only men or only women), so
without `match = sex` the interviewer comparison picks up the sex difference.
"""
function interviewer_decomposition(data::ARDData, interviewer::AbstractVector; match = nothing)
    d = data.design
    length(interviewer) == d.n || error("interviewer must have length n")
    mg = isnothing(match) ? ones(Int, d.n) : collect(match)
    X = hcat(known_residuals(data), log1p.(killworth_degrees(data)))
    for g in unique(mg)
        idx = mg .== g
        X[idx, :] .-= mean(X[idx, :]; dims = 1)
    end
    Z = X ./ std(X; dims = 1)
    if !isnothing(match)
        # ESPHS has a handful of exceptions (1–3 respondents of the other sex for a few interviewers)
        majority = sum(maximum(count(==(g), mg[interviewer .== i]) for g in unique(mg)) for i in unique(interviewer))
        mismatch = 1 - majority / d.n
        mismatch <= 0.02 ||
            @warn "$(round(100mismatch; digits = 1))% of respondents are not in their interviewer's majority `match` group"
    end
    pooled(v) = vcat(v[1:end-1], mean(v[1:end-1]), v[end])
    full = _pair_correlations(Z, d.cluster, interviewer, mg)
    est = Dict(k => pooled(getfield(full, k)) for k in (:cluster_only, :interviewer_only, :both, :cross_match))
    labels = unique(d.cluster)
    G = length(labels)
    jk = Dict(k => zeros(G, length(est[k])) for k in keys(est))
    for (g, c) in enumerate(labels)
        keep = d.cluster .!= c
        Zg = Z[keep, :]
        pc = _pair_correlations(Zg, d.cluster[keep], interviewer[keep], mg[keep])
        for k in keys(est)
            jk[k][g, :] .= pooled(getfield(pc, k))
        end
    end
    se(k) = [sqrt((G - 1) / G * sum(abs2, jk[k][:, j] .- mean(jk[k][:, j]))) for j in 1:length(est[k])]
    DataFrame(item = vcat(d.known_names, "pooled_mean", "log_degree"),
              cluster_only = est[:cluster_only], cluster_only_se = se(:cluster_only),
              interviewer_only = est[:interviewer_only], interviewer_only_se = se(:interviewer_only),
              both = est[:both], both_se = se(:both),
              cross_match = est[:cross_match], cross_match_se = se(:cross_match),
              npairs_cluster_only = full.npairs.cluster_only,
              npairs_interviewer_only = full.npairs.interviewer_only,
              npairs_both = full.npairs.both,
              npairs_cross_match = full.npairs.cross_match)
end

# ---------------------------------------------------------------------------
# Cross-population residual structure
# ---------------------------------------------------------------------------

"""Pearson correlation matrix (K′ × K′) of the known-population residuals."""
residual_correlation(data::ARDData) = cor(known_residuals(data))

"""Eigenvalues of a correlation matrix in decreasing order, as fractions of the trace."""
residual_eigen(C::AbstractMatrix) = sort(eigvals(Symmetric(C)); rev = true) ./ size(C, 1)

# ---------------------------------------------------------------------------
# Concavity (Killworth et al. 2003)
# ---------------------------------------------------------------------------

function _concavity_fit(Yk::AbstractMatrix, p::AbstractVector)
    x = log.(p)
    y = log.(vec(mean(Yk; dims = 1)))
    X = hcat(ones(length(x)), x)
    β = X \ y
    (intercept = β[1], slope = β[2], resid = y .- X * β)
end

"""
    concavity(data; nboot = 999, rng) -> NamedTuple

Fits an OLS slope of log(mean report) on log p_k across the K′ known
populations. Standard NSUM implies a slope of 1. A slope below 1 means that
reports rise less than proportionally with population size, which is the
Killworth et al. (2003) pattern and the signature of size-dependent reporting
(κ in the sequential model). The confidence interval comes from a cluster
bootstrap: whole clusters are resampled.
"""
function concavity(data::ARDData; nboot::Int = 999, rng::AbstractRNG = Random.default_rng())
    Yk = known_block(data)
    p = data.design.p_known
    fit = _concavity_fit(Yk, p)
    cl = data.design.cluster
    uc = unique(cl)
    members = Dict(c => findall(==(c), cl) for c in uc)
    boots = map(1:nboot) do _
        idx = reduce(vcat, [members[c] for c in rand(rng, uc, length(uc))])
        _concavity_fit(Yk[idx, :], p).slope
    end
    (slope = fit.slope, intercept = fit.intercept, ci_lo = quantile(boots, 0.025),
     ci_hi = quantile(boots, 0.975), resid = fit.resid)
end

# ---------------------------------------------------------------------------
# Heaping
# ---------------------------------------------------------------------------

"""
    heaping_profile(Y; vmax = 60) -> NamedTuple

Computes, over all entries of `Y`:
- `share5_10plus`: the share of responses ≥ 10 that are multiples of 5
- `share10_20plus`: the share of responses ≥ 20 that are multiples of 10
- `heap_index`: Σ_{v ∈ 5ℕ, v ≥ 10} N(v) / Σ ½(N(v−1) + N(v+1)), which is about 1
  for a smooth pmf
- `hist`: counts of the values 0..vmax
"""
function heaping_profile(Y::AbstractArray{<:Integer}; vmax::Int = 60)
    v = vec(Y)
    h = [count(==(x), v) for x in 0:(vmax + 1)]
    N(x) = h[x + 1]
    ge10 = v[v .>= 10]; ge20 = v[v .>= 20]
    num = sum(N(x) for x in 10:5:vmax; init = 0)
    den = sum(0.5 * (N(x - 1) + N(x + 1)) for x in 10:5:vmax; init = 0.0)
    (share5_10plus = isempty(ge10) ? NaN : mean(ge10 .% 5 .== 0),
     share10_20plus = isempty(ge20) ? NaN : mean(ge20 .% 10 .== 0),
     heap_index = den > 0 ? num / den : NaN,
     n_ge10 = length(ge10), hist = h[1:(vmax + 1)])
end
heaping_profile(data::ARDData; kw...) = heaping_profile(known_block(data); kw...)

# ---------------------------------------------------------------------------
# Questionnaire-position effects
# ---------------------------------------------------------------------------

"""
    position_effects(data; is_name = nothing) -> (items::DataFrame, fits::NamedTuple)

Per-item statistics for the known populations, against their questionnaire
position:
- the mean residual
- the excess-zero rate: the observed zero rate minus the zero rate expected
  under Poisson(d̂_{i,−k} p_k)
- the heaping share
- the dispersion

`fits` gives OLS slopes on position, with an indicator for item type
(`is_name`). In ESPHS every item from q214 onwards is a first name, so
position and item type are confounded. The slope is identified only within
each type, so treat it as weak evidence.
"""
function position_effects(data::ARDData; is_name = nothing)
    d = data.design
    Yk = known_block(data)
    pos = Float64.(d.position[known_block(d)])
    pos .-= minimum(pos) - 1
    isn = isnothing(is_name) ? zeros(Bool, K_known(d)) : is_name
    R = known_residuals(data)
    M = _loo_means(data)
    exp0 = vec(mean(exp.(-M); dims = 1))
    obs0 = vec(mean(Yk .== 0; dims = 1))
    heap = [let v = Yk[:, k]; w = v[v .>= 5]; isempty(w) ? NaN : mean(w .% 5 .== 0) end
            for k in axes(Yk, 2)]
    items = DataFrame(item = d.known_names, position = pos, is_name = isn,
                      mean_resid = vec(mean(R; dims = 1)), zero_obs = obs0, zero_exp = exp0,
                      excess_zero = obs0 .- exp0, heap5_share = heap,
                      dispersion = overdispersion(data))
    X = any(isn) && !all(isn) ? hcat(ones(length(pos)), pos, Float64.(isn)) : hcat(ones(length(pos)), pos)
    function slope_se(y)
        β = X \ y
        r = y .- X * β
        σ² = sum(abs2, r) / (length(y) - size(X, 2))
        β[2], sqrt(σ² * inv(X' * X)[2, 2])
    end
    b1, s1 = slope_se(items.mean_resid)
    b2, s2 = slope_se(items.excess_zero)
    # The *_se values are item-level OLS standard errors (df = K′ − p). Use them to
    # judge fatigue: the parametric nulls have no item heterogeneity, so a comparison
    # with them is anti-conservative for these slopes.
    fits = (slope_mean_resid = b1, slope_mean_resid_se = s1,
            slope_excess_zero = b2, slope_excess_zero_se = s2, df = length(pos) - size(X, 2))
    items, fits
end

# ---------------------------------------------------------------------------
# Overdispersion
# ---------------------------------------------------------------------------

"""
    overdispersion(data) -> Vector (length K′)

ω_k = mean_i (y_ik − μ_ik)² / μ_ik over respondents with μ_ik > 0, where
μ_ik = d̂_{i,−k} p_k. A Poisson model gives about 1, plus a small inflation
from the noise in d̂. That inflation is calibrated by the parametric null.
"""
function overdispersion(data::ARDData)
    Yk = known_block(data)
    M = _loo_means(data)
    [let m = M[:, k]; ok = m .> 0; mean((Yk[ok, k] .- m[ok]) .^ 2 ./ m[ok]) end for k in axes(Yk, 2)]
end

# ---------------------------------------------------------------------------
# Scalar summary + parametric nulls
# ---------------------------------------------------------------------------

"""
    signature_statistics(data; is_name) -> NamedTuple of scalars

Summary statistics to compare with simulated data. The cluster-ICC
statistics have their own permutation test in [`cluster_icc`](@ref).
"""
function signature_statistics(data::ARDData; is_name = nothing)
    R = known_residuals(data)
    C = cor(R)
    K = size(C, 1)
    off = [C[i, j] for i in 1:K for j in 1:K if i < j]
    ev = residual_eigen(C)
    hp = heaping_profile(data)
    _, fits = position_effects(data; is_name)
    cl = data.design.cluster
    icc = length(unique(cl)) > 1 ? mean(oneway_icc(R[:, k], cl) for k in 1:K) : NaN
    (icc_pooled = icc,
     mean_offdiag_cor = mean(off),
     sd_offdiag_cor = std(off),
     eig1_share = ev[1], eig2_share = ev[2], eig3_share = ev[3],
     concavity_slope = _concavity_fit(known_block(data), data.design.p_known).slope,
     heap_share5_10plus = hp.share5_10plus,
     heap_share10_20plus = hp.share10_20plus,
     heap_index = hp.heap_index,
     mean_dispersion = mean(overdispersion(data)),
     pos_slope_mean_resid = fits.slope_mean_resid,
     pos_slope_excess_zero = fits.slope_excess_zero)
end

"""
    fit_null_model(data; kind = :poisson) -> NamedTuple

Fits the plug-in conditionally independent model that serves as the null:
y_ik ~ Poisson(d̂_i p_k), or, with `kind = :negbin`, a negative binomial with
the same mean and the per-population dispersion ω_k estimated from the data
(Zheng et al. 2006). The degree d̂_i is the full Killworth degree. Neither
null has any dependence across populations or clusters, any heaping, or any
position effect beyond the respondent's degree.
"""
function fit_null_model(data::ARDData; kind::Symbol = :poisson)
    d̂ = killworth_degrees(data)
    ω = kind === :negbin ? max.(overdispersion(data), 1.05) : ones(K_known(data.design))
    (kind, d̂, ω, p = data.design.p_known)
end

function _simulate_null(rng, fit, design::ARDDesign)
    n, Kk = design.n, K_known(design)
    Y = zeros(Int, n, K_total(design))       # hidden columns left at 0 (unused)
    for k in 1:Kk, i in 1:n
        μ = fit.d̂[i] * fit.p[k]
        μ <= 0 && continue
        if fit.kind === :negbin
            ω = fit.ω[k]
            Y[i, k] = rand(rng, NegativeBinomial(μ / (ω - 1), 1 / ω))
        else
            Y[i, k] = rand(rng, Poisson(μ))
        end
    end
    Y
end

"""
    null_signatures(data, fit; nsim = 200, rng, is_name) -> DataFrame

Draws `nsim` replicate data sets from a fitted null model (see
[`fit_null_model`](@ref)) and returns [`signature_statistics`](@ref) for each
one. The replicates keep the observed design, including its clusters.
"""
function null_signatures(data::ARDData, fit; nsim::Int = 200,
                         rng::AbstractRNG = Random.default_rng(), is_name = nothing)
    rows = map(1:nsim) do _
        signature_statistics(ARDData(_simulate_null(rng, fit, data.design), data.design); is_name)
    end
    DataFrame(rows)
end
