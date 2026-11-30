# Survey design and data containers.

"""
    ARDDesign

Everything about an ARD survey design that a simulator or estimator needs,
other than the responses themselves.

Fields
- `n`                 number of respondents
- `p_known`           known-population prevalences (length K′)
- `known_names`, `hidden_names`
- `cluster`           cluster / enumeration-area id per respondent (length n).
                      Unclustered designs have every respondent in cluster 1.
- `region`            stratum id per respondent (length n; all 1 if none)
- `weights`           design weights per respondent (length n; all 1 if none)
- `position`          questionnaire position of each of the K′+K columns, in
                      column order (known first). Use the instrument's own
                      numbering if it has one (for ESPHS: q-numbers).
- `total_population`  N, used only to convert prevalences to sizes
"""
struct ARDDesign
    n::Int
    p_known::Vector{Float64}
    known_names::Vector{String}
    hidden_names::Vector{String}
    cluster::Vector{Int}
    region::Vector{Int}
    weights::Vector{Float64}
    position::Vector{Int}
    total_population::Float64
    function ARDDesign(n, p_known, known_names, hidden_names, cluster, region,
                       weights, position, total_population)
        Kk, Kh = length(p_known), length(hidden_names)
        length(known_names) == Kk || error("known_names length ≠ length(p_known)")
        length(cluster) == n || error("cluster must have length n")
        length(region) == n || error("region must have length n")
        length(weights) == n || error("weights must have length n")
        length(position) == Kk + Kh || error("position must have length K′+K")
        all(0 .< p_known .< 1) || error("known prevalences must lie in (0, 1)")
        new(n, Float64.(p_known), String.(known_names), String.(hidden_names),
            Int.(cluster), Int.(region), Float64.(weights), Int.(position),
            Float64(total_population))
    end
end

K_known(d::ARDDesign)  = length(d.p_known)
K_hidden(d::ARDDesign) = length(d.hidden_names)
K_total(d::ARDDesign)  = K_known(d) + K_hidden(d)
nclusters(d::ARDDesign) = length(unique(d.cluster))
known_block(d::ARDDesign)  = 1:K_known(d)
hidden_block(d::ARDDesign) = (K_known(d) + 1):K_total(d)

"""
    toy_design(; n = 500, p_known = [0.02, 0.015, 0.01], K_hidden = 3,
               cluster_size = nothing, total_population = 1e7)

A small design for simulation studies. If `cluster_size` is given,
respondents are put in consecutive clusters of that size. Otherwise the
design is unclustered.
"""
function toy_design(; n::Int = 500, p_known = [0.02, 0.015, 0.01], K_hidden::Int = 3,
                    cluster_size = nothing, total_population = 1e7)
    Kk = length(p_known)
    cluster = isnothing(cluster_size) ? ones(Int, n) : [(i - 1) ÷ cluster_size + 1 for i in 1:n]
    ARDDesign(n, p_known, ["known$k" for k in 1:Kk], ["hidden$k" for k in 1:K_hidden],
              cluster, ones(Int, n), ones(n), collect(1:(Kk + K_hidden)), total_population)
end

"""
    ARDData(Y, design)

Observed or simulated ARD: `Y` is `n × (K′ + K)` with the known-population
columns first.
"""
struct ARDData
    Y::Matrix{Int}
    design::ARDDesign
    function ARDData(Y::AbstractMatrix{<:Integer}, design::ARDDesign)
        size(Y) == (design.n, K_total(design)) ||
            error("Y is $(size(Y)); design expects $((design.n, K_total(design)))")
        new(Matrix{Int}(Y), design)
    end
end

Base.size(data::ARDData) = size(data.Y)
known_block(data::ARDData)  = view(data.Y, :, known_block(data.design))
hidden_block(data::ARDData) = view(data.Y, :, hidden_block(data.design))

"""Return a copy of `design` with the given fields replaced."""
function with_design(d::ARDDesign; kwargs...)
    f = (; (k => getfield(d, k) for k in fieldnames(ARDDesign))...)
    f = merge(f, (; kwargs...))
    ARDDesign((f[k] for k in fieldnames(ARDDesign))...)
end

"""Restrict a design (or data set) to respondents `idx`."""
function subset_respondents(d::ARDDesign, idx)
    with_design(d; n = length(idx), cluster = d.cluster[idx], region = d.region[idx],
                weights = d.weights[idx])
end
subset_respondents(data::ARDData, idx) =
    ARDData(data.Y[idx, :], subset_respondents(data.design, idx))
