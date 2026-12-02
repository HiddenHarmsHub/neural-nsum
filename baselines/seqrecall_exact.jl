# Exact likelihood pieces for SeqRecallNSUM (the response-ladder gold standard).
#
# Conditional on one respondent's static latents (degree d_i, recall logit q_i, enumeration
# propensity α_i, estimation bias β_i) and the global parameters, the only thing linking the
# items is the fatigue state F. It moves deterministically: +y after an enumerated answer,
# +c₀ after an estimated one or an unmodelled item. So before modelled item j,
#     F = c₀ (m + G_j) + s,
# where m is the number of earlier modelled items answered by estimation, s is the sum of the
# enumerated answers so far, and G_j is the number of unmodelled items asked before item j.
# (m, s) takes at most (j + 1)(Σ_{l<j} y_l + 1) values, so the sum over the 2^K regime paths
# is an exact forward recursion. Within each cell the true count x is summed out (Poisson,
# truncated far in the tail), and heaping has a closed form, because the pre-heaping estimate
# z = x^ζ exp(β_i + s_I v_ck + s_ε ε) is lognormal.
#
# Cell parameters (one respondent, one item, in answer order):
#   λ    = d_i p_k τ_k                     Poisson mean of the true count x
#   lqk  = logit q_i + s_I v_ck            enumeration recall (Binomial thinning) on the logit scale
#   bk   = β_i + s_I v_ck                  estimation bias on the log scale
# Respondent / global: α_i, κ, γ, c₀, ζ, s_ε, h₅, h₁₀, t₅, t₁₀.

# ---- heaping: P(H(z) = y | x) for the estimation branch ------------------------------------

_Φ(x) = 0.5 * SpecialFunctions.erfc(-x / sqrt(2.0))
_Φc(x) = 0.5 * SpecialFunctions.erfc(x / sqrt(2.0))
# P(a ≤ Z < b) for Z ~ N(0,1), accurate in both tails
_Φdiff(a, b) = a > 0 ? _Φc(a) - _Φc(b) : _Φ(b) - _Φ(a)

# P(lo ≤ z < hi) for log z ~ N(m, s), with lo, hi ≥ 0 (hi may be Inf)
function _lnprob(lo, hi, m, s)
    hi <= lo && return zero(m)
    a = lo <= 0 ? -Inf : (log(lo) - m) / s
    b = isinf(hi) ? Inf : (log(hi) - m) / s
    _Φdiff(a, b)
end
_lnprob_cap(lo, hi, cl, ch, m, s) = _lnprob(max(lo, cl), min(hi, ch), m, s)

"""
    heap_prob(y, m, s; h5, h10, t5, t10) -> P(H(z) = y)

For log z ~ N(m, s) and the heaping operator `heap` in src/simulators/seqrecall.jl:
z ≥ t₁₀ goes to the nearest multiple of 10 w.p. h₁₀; otherwise z ≥ t₅ goes to the nearest
multiple of 5 w.p. h₅; otherwise z is rounded.
"""
function heap_prob(y::Integer, m, s; h5, h10, t5, t10)
    r1 = (y - 0.5, y + 0.5)                     # round(z) = y   (y = 0: z < 0.5)
    lo1 = max(r1[1], 0.0)
    P = _lnprob_cap(lo1, r1[2], 0.0, t5, m, s) +                              # z < t5: rounded
        (1 - h5) * _lnprob_cap(lo1, r1[2], t5, t10, m, s) +                    # t5 ≤ z < t10, not heaped
        (1 - h10) * (1 - h5) * _lnprob_cap(lo1, r1[2], t10, Inf, m, s)         # z ≥ t10, not heaped
    if y % 5 == 0
        P += h5 * _lnprob_cap(y - 2.5, y + 2.5, t5, t10, m, s) +
             (1 - h10) * h5 * _lnprob_cap(y - 2.5, y + 2.5, t10, Inf, m, s)
    end
    if y % 10 == 0
        P += h10 * _lnprob_cap(y - 5.0, y + 5.0, t10, Inf, m, s)
    end
    P
end

# value and derivatives (∂/∂m, ∂/∂s) of P(lo ≤ z < hi), log z ~ N(m, s)
_φ(x) = isinf(x) ? 0.0 : exp(-x^2 / 2) / sqrt(2π)
_xφ(x) = isinf(x) ? 0.0 : x * exp(-x^2 / 2) / sqrt(2π)
function _lnprob_d(lo, hi, m, s)
    hi <= lo && return (0.0, 0.0, 0.0)
    a = lo <= 0 ? -Inf : (log(lo) - m) / s
    b = isinf(hi) ? Inf : (log(hi) - m) / s
    (_Φdiff(a, b), (_φ(a) - _φ(b)) / s, (_xφ(a) - _xφ(b)) / s)
end
_lnprob_cap_d(lo, hi, cl, ch, m, s) = _lnprob_d(max(lo, cl), min(hi, ch), m, s)

"""
    heap_prob_grad(y, m, s; h5, h10, t5, t10) -> (P, ∂P/∂m, ∂P/∂s, ∂P/∂h5, ∂P/∂h10)
"""
function heap_prob_grad(y::Integer, m, s; h5, h10, t5, t10)
    lo1 = max(y - 0.5, 0.0); hi1 = y + 0.5
    A = _lnprob_cap_d(lo1, hi1, 0.0, t5, m, s)        # coefficient 1
    B = _lnprob_cap_d(lo1, hi1, t5, t10, m, s)        # (1 − h5)
    Cc = _lnprob_cap_d(lo1, hi1, t10, Inf, m, s)      # (1 − h10)(1 − h5)
    D = y % 5 == 0 ? _lnprob_cap_d(y - 2.5, y + 2.5, t5, t10, m, s) : (0.0, 0.0, 0.0)    # h5
    E = y % 5 == 0 ? _lnprob_cap_d(y - 2.5, y + 2.5, t10, Inf, m, s) : (0.0, 0.0, 0.0)   # (1 − h10) h5
    H = y % 10 == 0 ? _lnprob_cap_d(y - 5.0, y + 5.0, t10, Inf, m, s) : (0.0, 0.0, 0.0) # h10
    w = (1.0, 1 - h5, (1 - h10) * (1 - h5), h5, (1 - h10) * h5, h10)
    T = (A, B, Cc, D, E, H)
    P = sum(w[j] * T[j][1] for j in 1:6)
    dm = sum(w[j] * T[j][2] for j in 1:6)
    ds = sum(w[j] * T[j][3] for j in 1:6)
    dh5 = -B[1] - (1 - h10) * Cc[1] + D[1] + (1 - h10) * E[1]
    dh10 = -(1 - h5) * Cc[1] - h5 * E[1] + H[1]
    (P, dm, ds, dh5, dh10)
end

# ---- one cell: log P(y, regime | F) with x summed out ---------------------------------------

_logpois(x, λ) = x * log(λ) - λ - loggamma(x + 1.0)
# log P(Binomial(x, q) = y), lq = logit q. At q = 0 or 1 (lq = ∓Inf) the limits are taken
# explicitly: the generic form would give 0 · Inf = NaN.
function _logbinom(y, x, lq)
    isinf(lq) && return (lq > 0 ? (y == x ? 0.0 : -Inf) : (y == 0 ? 0.0 : -Inf))
    loggamma(x + 1.0) - loggamma(y + 1.0) - loggamma(x - y + 1.0) -
        x * log1p(exp(-abs(lq))) - (lq < 0 ? y * (-lq) : (x - y) * lq)
end
_loglogistic(t) = -log1p(exp(-t))                 # log σ(t)
_loglogistic_neg(t) = -log1p(exp(t))              # log(1 − σ(t))

"""
    x_range(λ, y) -> UnitRange

The x values summed over: the Poisson bulk λ ± (12√λ + 20), extended to cover x = y (the
enumeration branch needs x ≥ y). Truncated Poisson mass < 1e-15.
"""
function x_range(λ, y)
    w = 12 * sqrt(λ) + 20
    lo = max(0, floor(Int, λ - w)); hi = ceil(Int, λ + w)
    lo = min(lo, y); hi = max(hi, y + 20)
    lo:hi
end

_lse(a, b) = a == -Inf ? b : b == -Inf ? a : max(a, b) + log1p(exp(-abs(a - b)))

"""
    log_cell(y, F, enum::Bool, cp, rp) -> log P(y, regime | F)

`cp = (λ, lqk, bk)` (cell), `rp = (α, κ, γ, ζ, sε, h5, h10, t5, t10)` (respondent/global).
"""
function log_cell(y::Integer, F, enum::Bool, cp, rp)
    λ, lqk, bk = cp
    α, κ, γ, ζ, sε, h5, h10, t5, t10 = rp
    base = α - γ * log1p(F)
    acc = -Inf
    for x in x_range(λ, y)
        t = base - κ * log1p(x)
        if enum
            x < y && continue
            acc = _lse(acc, _logpois(x, λ) + _loglogistic(t) + _logbinom(y, x, lqk))
        else
            if x == 0
                y == 0 && (acc = _lse(acc, _logpois(0, λ) + _loglogistic_neg(t)))
            else
                ph = heap_prob(y, ζ * log(x) + bk, sε; h5, h10, t5, t10)
                ph > 0 && (acc = _lse(acc, _logpois(x, λ) + _loglogistic_neg(t) + log(ph)))
            end
        end
    end
    acc
end

# ---- per-cell tables: everything that does not depend on F, computed once ------------------

"""
    CellTable

For one cell (y fixed), the x values that matter and their log Poisson × observation
probabilities, separately for the two regimes. Only the regime probability depends on F:
    log P(y, regime | F) = logsumexp_x [lp_x + log σ(±(α − γ log(1 + F) − κ log(1 + x)))].
Terms more than `PRUNE` nats below the largest are dropped. That is safe: across the x
range the regime factor changes the ratio between two terms by at most κ log(1 + x_max)
(≈ 17 nats for κ ≤ 2.5, x ≤ 1000), so the dropped mass is below e^(−40) of the total.
"""
struct CellTable
    xe::Vector{Float64}; le::Vector{Float64}     # enumeration: log(1 + x), lp_x
    xs::Vector{Float64}; ls::Vector{Float64}     # estimation
    ie::Vector{Int}; is::Vector{Int}             # the x values themselves
end
const PRUNE = 60.0

function _prune(lx, lp, ix)
    isempty(lp) && return lx, lp, ix
    mx = maximum(lp)
    keep = lp .> mx - PRUNE
    lx[keep], lp[keep], ix[keep]
end

const CELL_EXTENDED = Threads.Atomic{Int}(0)      # how often a table had to grow beyond x_range
# Absolute ceiling on the x range. Without it, a y far above the Poisson bulk (a large heaped
# estimate with small ζ or s_ε, reachable from the prior tails in the Geweke test) made the
# range double until memory ran out. A table stopped at the ceiling is counted, and the gap
# (edge term − largest term, in nats) is kept: a gap ≤ −PRUNE means nothing was lost.
const CELL_XMAX = 1_000_000
const CELL_CAPPED = Threads.Atomic{Int}(0)
const CELL_CAP_GAP = Threads.Atomic{Float64}(-Inf) # worst (largest) gap among capped tables

# log Poisson × observation probability of x, for each regime (−Inf where impossible)
function _cell_terms(x, y, λ, lqk, bk, ζ, sε, h5, h10, t5, t10)
    lpx = _logpois(x, λ)
    le = x >= y ? lpx + _logbinom(y, x, lqk) : -Inf
    ls = if x == 0
        y == 0 ? lpx : -Inf
    else
        ph = heap_prob(y, ζ * log(x) + bk, sε; h5, h10, t5, t10)
        ph > 0 ? lpx + log(ph) : -Inf
    end
    le, ls
end

"""
    cell_table(y, cp, rp) -> CellTable

The x terms start from `x_range(λ, y)` and the range is then grown (doubling) on either side
until the terms at both edges are more than `PRUNE` nats below the largest term. When the
answer is far from what the Poisson bulk predicts (a large heaped estimate with small s_ε, or
an enumeration with low recall), the posterior for x lies outside the bulk, and a fixed range
would drop the dominant terms.
"""
function cell_table(y::Integer, cp, rp)
    λ, lqk, bk = cp
    α, κ, γ, ζ, sε, h5, h10, t5, t10 = rp
    r = x_range(λ, y)
    lo, hi = first(r), last(r)
    xmax = max(CELL_XMAX, hi)                        # the initial range is never cut
    terms(x) = _cell_terms(x, y, λ, lqk, bk, ζ, sε, h5, h10, t5, t10)
    # terms for x = lo:hi, stored contiguously (A: enumeration, B: estimation)
    A = Float64[]; B = Float64[]; best = -Inf
    for x in lo:hi
        a, b = terms(x); push!(A, a); push!(B, b); best = max(best, a, b)
    end
    edge(i) = max(A[i], B[i])
    extended = false; capped = false
    for _ in 1:60                                    # grow upwards, up to xmax
        edge(length(A)) >= best - PRUNE || break        # also stops on NaN
        if hi >= xmax
            capped = true; break
        end
        w = min(max(hi - lo, 20), xmax - hi)
        for x in (hi + 1):(hi + w)
            a, b = terms(x); push!(A, a); push!(B, b); best = max(best, a, b)
        end
        hi += w; extended = true
    end
    for _ in 1:60                                    # grow downwards (x ≥ 0)
        (lo == 0 || !(edge(1) >= best - PRUNE)) && break
        w = min(max(hi - lo, 20), lo)
        nA = Vector{Float64}(undef, w); nB = Vector{Float64}(undef, w)
        for (i, x) in enumerate((lo - w):(lo - 1))
            nA[i], nB[i] = terms(x); best = max(best, nA[i], nB[i])
        end
        prepend!(A, nA); prepend!(B, nB)
        lo -= w; extended = true
    end
    extended && Threads.atomic_add!(CELL_EXTENDED, 1)
    if capped
        gap = edge(length(A)) - best
        Threads.atomic_add!(CELL_CAPPED, 1)
        Threads.atomic_max!(CELL_CAP_GAP, gap)
        @warn "cell_table: x range capped at $xmax" y λ ζ sε bk gap maxlog = 10
    end
    xe = Float64[]; le = Float64[]; xs = Float64[]; ls = Float64[]; ie = Int[]; is = Int[]
    for (i, x) in enumerate(lo:hi)
        a, b = A[i], B[i]
        a > -Inf && (push!(xe, log1p(x)); push!(le, a); push!(ie, x))
        b > -Inf && (push!(xs, log1p(x)); push!(ls, b); push!(is, x))
    end
    xe, le, ie = _prune(xe, le, ie); xs, ls, is = _prune(xs, ls, is)
    CellTable(xe, le, xs, ls, ie, is)
end

"log P(y, enumerate | F) and log P(y, estimate | F) from a CellTable; base = α − γ log(1 + F)."
function log_cell_pair(tab::CellTable, base, κ)
    e = -Inf; s = -Inf
    @inbounds for j in eachindex(tab.le)
        e = _lse(e, tab.le[j] + _loglogistic(base - κ * tab.xe[j]))
    end
    @inbounds for j in eachindex(tab.ls)
        s = _lse(s, tab.ls[j] + _loglogistic_neg(base - κ * tab.xs[j]))
    end
    e, s
end

# ---- one respondent: the exact forward recursion over (m, s) ----------------------------------

"""
    respondent_loglik(y, G, c0, cells, rp) -> log p(y_1:K | statics, globals)

`y` the modelled answers in answer order, `G[j]` the cumulative number of unmodelled items
asked before modelled item j, `cells[j] = (λ, lqk, bk)`.
"""
function respondent_loglik(y::AbstractVector{<:Integer}, G, c0, cells, rp)
    K = length(y); S = sum(y)
    α, κ, γ = rp[1], rp[2], rp[3]
    tabs = [cell_table(y[j], cells[j], rp) for j in 1:K]
    W = zeros(K + 1, S + 1); W[1, 1] = 1.0
    logscale = 0.0; Sj = 0
    for j in 1:K
        Wn = zeros(K + 1, S + 1)
        for m in 0:(j - 1), s in 0:Sj
            w = W[m + 1, s + 1]
            w == 0 && continue
            F = c0 * (m + G[j]) + s
            le, ls = log_cell_pair(tabs[j], α - γ * log1p(F), κ)
            Wn[m + 1, s + y[j] + 1] += w * exp(le)
            Wn[m + 2, s + 1] += w * exp(ls)
        end
        Sj += y[j]
        mx = maximum(Wn)
        mx == 0 && return -Inf
        W = Wn ./ mx; logscale += log(mx)
    end
    logscale + log(sum(W))
end

"""
    respondent_loglik_brute(y, G, c0, cells, rp)

The same likelihood by summing over all 2^K regime paths (tests only).
"""
function respondent_loglik_brute(y, G, c0, cells, rp)
    K = length(y); acc = -Inf
    for path in 0:(2^K - 1)
        F = 0.0; m = 0; s = 0; lp = 0.0
        for j in 1:K
            enum = (path >> (j - 1)) & 1 == 1
            F = c0 * (m + G[j]) + s
            lp += log_cell(y[j], F, enum, cells[j], rp)
            enum ? (s += y[j]) : (m += 1)
        end
        acc = _lse(acc, lp)
    end
    acc
end

# ---- forward filtering, backward sampling of one respondent's regimes and true counts --------

"""
    ffbs!(rng, Rrow, Xrow, Mrow, Srow, y, G, c0, cells, rp) -> log p(y | statics)

An exact joint draw of the regimes r_j (true = enumerated) and true counts x_j of one
respondent, given its statics and the globals, from p(r, x | y, ·). Fills the row vectors
(in answer order): `Rrow`, `Xrow`, and the fatigue state before each item, `Mrow` (number of
earlier modelled estimates) and `Srow` (sum of earlier enumerated answers). Returns the
marginal log-likelihood (the same number as `respondent_loglik`).
"""
function ffbs!(rng::AbstractRNG, Rrow, Xrow, Mrow, Srow, y::AbstractVector{<:Integer}, G, c0, cells, rp)
    K = length(y); S = sum(y)
    α, κ, γ = rp[1], rp[2], rp[3]
    tabs = [cell_table(y[j], cells[j], rp) for j in 1:K]
    Ws = Vector{Matrix{Float64}}(undef, K + 1)
    W = zeros(K + 1, S + 1); W[1, 1] = 1.0; Ws[1] = W
    logscale = 0.0; Sj = 0
    for j in 1:K
        Wn = zeros(K + 1, S + 1)
        for m in 0:(j - 1), s in 0:Sj
            w = W[m + 1, s + 1]
            w == 0 && continue
            le, ls = log_cell_pair(tabs[j], α - γ * log1p(c0 * (m + G[j]) + s), κ)
            Wn[m + 1, s + y[j] + 1] += w * exp(le)
            Wn[m + 2, s + 1] += w * exp(ls)
        end
        Sj += y[j]
        mx = maximum(Wn)
        mx == 0 && error("ffbs!: zero likelihood for item $j (y = $(y[j]))")
        W = Wn ./ mx; logscale += log(mx); Ws[j + 1] = W
    end
    ll = logscale + log(sum(W))
    # backward: sample the final state, then predecessors
    idx = _sample_index(rng, vec(W))
    m = (idx - 1) % (K + 1); s = (idx - 1) ÷ (K + 1)
    for j in K:-1:1
        Wp = Ws[j]
        we = -Inf; ws = -Inf
        if s >= y[j] && Wp[m + 1, s - y[j] + 1] > 0
            F = c0 * (m + G[j]) + (s - y[j])
            we = log(Wp[m + 1, s - y[j] + 1]) + log_cell_pair(tabs[j], α - γ * log1p(F), κ)[1]
        end
        if m >= 1 && Wp[m, s + 1] > 0
            F = c0 * (m - 1 + G[j]) + s
            ws = log(Wp[m, s + 1]) + log_cell_pair(tabs[j], α - γ * log1p(F), κ)[2]
        end
        enum = rand(rng) < exp(we - _lse(we, ws))
        if enum
            s -= y[j]
        else
            m -= 1
        end
        F = c0 * (m + G[j]) + s
        base = α - γ * log1p(F)
        tab = tabs[j]
        lw = enum ? tab.le .+ _loglogistic.(base .- κ .* tab.xe) : tab.ls .+ _loglogistic_neg.(base .- κ .* tab.xs)
        Xrow[j] = (enum ? tab.ie : tab.is)[_sample_index(rng, exp.(lw .- maximum(lw)))]
        Rrow[j] = enum; Mrow[j] = m; Srow[j] = s
    end
    ll
end

function _sample_index(rng, w)
    u = rand(rng) * sum(w); c = 0.0
    @inbounds for i in eachindex(w)
        c += w[i]
        c >= u && w[i] > 0 && return i
    end
    findlast(>(0), w)
end

