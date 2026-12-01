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

# ---- one cell: log P(y, regime | F) with x summed out ---------------------------------------

_logpois(x, λ) = x * log(λ) - λ - loggamma(x + 1.0)
_logbinom(y, x, lq) = loggamma(x + 1.0) - loggamma(y + 1.0) - loggamma(x - y + 1.0) -
                      x * log1p(exp(-abs(lq))) - (lq < 0 ? y * (-lq) : (x - y) * lq)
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
end
const PRUNE = 60.0

function _prune(lx, lp)
    isempty(lp) && return lx, lp
    mx = maximum(lp)
    keep = lp .> mx - PRUNE
    lx[keep], lp[keep]
end

function cell_table(y::Integer, cp, rp)
    λ, lqk, bk = cp
    α, κ, γ, ζ, sε, h5, h10, t5, t10 = rp
    xe = Float64[]; le = Float64[]; xs = Float64[]; ls = Float64[]
    for x in x_range(λ, y)
        lpx = _logpois(x, λ)
        if x >= y
            push!(xe, log1p(x)); push!(le, lpx + _logbinom(y, x, lqk))
        end
        if x == 0
            y == 0 && (push!(xs, 0.0); push!(ls, lpx))
        else
            ph = heap_prob(y, ζ * log(x) + bk, sε; h5, h10, t5, t10)
            ph > 0 && (push!(xs, log1p(x)); push!(ls, lpx + log(ph)))
        end
    end
    xe, le = _prune(xe, le); xs, ls = _prune(xs, ls)
    CellTable(xe, le, xs, ls)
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
