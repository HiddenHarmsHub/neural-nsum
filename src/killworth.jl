# Basic (Killworth) scale-up estimators.

"""
    killworth_degrees(Yk, p_known; floor = 0.0)

d̂_i = Σ_k y_ik / Σ_k p_k, computed over the known-population block `Yk` (n × K′).
"""
function killworth_degrees(Yk::AbstractMatrix, p_known::AbstractVector; floor::Real = 0.0)
    max.(vec(sum(Yk; dims = 2)) ./ sum(p_known), floor)
end
killworth_degrees(data::ARDData; kw...) = killworth_degrees(known_block(data), data.design.p_known; kw...)

"""
    killworth_degrees_loo(Yk, p_known) -> n × K′ matrix

Leave-one-population-out degree estimates. Entry (i, k) leaves column k out:
d̂_{i,−k} = Σ_{j≠k} y_ij / Σ_{j≠k} p_j. The signature residuals for population
k use this estimate, so that y_ik does not enter its own scale-up degree.
"""
function killworth_degrees_loo(Yk::AbstractMatrix, p_known::AbstractVector)
    tot = vec(sum(Yk; dims = 2))
    P = sum(p_known)
    D = similar(Yk, Float64)
    for k in axes(Yk, 2)
        D[:, k] .= (tot .- Yk[:, k]) ./ (P - p_known[k])
    end
    D
end

"""
    killworth_prevalence(Yh, d; weights = nothing)

Ratio estimator p̂_k = Σ_i w_i y_ik / Σ_i w_i d̂_i (weights default to 1).
"""
function killworth_prevalence(Yh::AbstractMatrix, d::AbstractVector; weights = nothing)
    w = isnothing(weights) ? ones(length(d)) : weights
    vec(sum(w .* Yh; dims = 1)) ./ sum(w .* d)
end
