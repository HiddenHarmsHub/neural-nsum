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
- `instrument`        every count item the respondent answers, in the order
                      asked, as position codes. Must contain `position`.
                      Items in `instrument` but not in `position` are asked
                      but not modelled (for ESPHS: q207, q211, q213, q226 and
                      the 28 summation items q302–q329). Sequential response
                      models use them as fatigue burden. Defaults to
                      `sort(position)`.
- `aux_names`         names of auxiliary per-respondent count columns that follow
                      the K′+K ARD columns in `Y` (default none). The joint model
                      of `SeqRecallNSUM(probe = true)` uses them for the answers
                      of the ESPHS named-acquaintance module (`PROBE_AUX_NAMES`).
                      They are not ARD items: `K_total` excludes them, and the
                      Killworth, signature and fatigue code never sees them.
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
    instrument::Vector{Int}
    aux_names::Vector{String}
    function ARDDesign(n, p_known, known_names, hidden_names, cluster, region,
                       weights, position, total_population, instrument = sort(position),
                       aux_names = String[])
        Kk, Kh = length(p_known), length(hidden_names)
        length(known_names) == Kk || error("known_names length ≠ length(p_known)")
        length(cluster) == n || error("cluster must have length n")
        length(region) == n || error("region must have length n")
        length(weights) == n || error("weights must have length n")
        length(position) == Kk + Kh || error("position must have length K′+K")
        all(0 .< p_known .< 1) || error("known prevalences must lie in (0, 1)")
        allunique(position) || error("position codes must be unique")
        issubset(position, instrument) || error("every position must appear in instrument")
        allunique(instrument) || error("instrument codes must be unique")
        allunique(aux_names) || error("aux_names must be unique")
        new(n, Float64.(p_known), String.(known_names), String.(hidden_names),
            Int.(cluster), Int.(region), Float64.(weights), Int.(position),
            Float64(total_population), Int.(instrument), String.(aux_names))
    end
end

K_known(d::ARDDesign)  = length(d.p_known)
K_hidden(d::ARDDesign) = length(d.hidden_names)
K_total(d::ARDDesign)  = K_known(d) + K_hidden(d)
K_aux(d::ARDDesign)    = length(d.aux_names)
"""Number of columns of `Y`: the K′+K ARD items, then the auxiliary columns."""
n_columns(d::ARDDesign) = K_total(d) + K_aux(d)
nclusters(d::ARDDesign) = length(unique(d.cluster))

"""
    answer_order(design) -> (order, gaps)

`order` lists the column indices in the order the questions were asked.
`gaps[j]` is the number of unmodelled instrument items asked before the
`j`-th modelled item and after the previous one.
"""
function answer_order(d::ARDDesign)
    order = sortperm(d.position; by = q -> findfirst(==(q), d.instrument))
    slots = [findfirst(==(d.position[k]), d.instrument) for k in order]
    gaps = diff(vcat(0, slots)) .- 1
    order, gaps
end

"""
    cluster_index(design) -> (cid, sizes)

Map cluster labels to 1:C (in order of first appearance) and return the
cluster sizes m_c.
"""
function cluster_index(d::ARDDesign)
    labels = unique(d.cluster)
    lookup = Dict(l => j for (j, l) in enumerate(labels))
    cid = [lookup[c] for c in d.cluster]
    sizes = zeros(Int, length(labels))
    for c in cid
        sizes[c] += 1
    end
    cid, sizes
end

# Design constants the simulators need for every data set, computed once per design and
# shared by all threads: the cluster index and sizes, the respondents of each cluster (in
# order), and the answer order. Read-only: callers must not mutate the returned arrays, and
# a design must not be mutated after its first simulation. Keyed by the design object (`===`).
struct DesignConsts
    cid::Vector{Int}
    sizes::Vector{Int}
    byc::Vector{Vector{Int}}
    order::Vector{Int}
    gaps::Vector{Int}
end
const _DESIGN_CONSTS = IdDict{ARDDesign, DesignConsts}()
const _DESIGN_CONSTS_LOCK = ReentrantLock()

function _design_consts(d::ARDDesign)::DesignConsts
    lock(_DESIGN_CONSTS_LOCK) do
        get!(_DESIGN_CONSTS, d) do
            cid, sizes = cluster_index(d)
            byc = [Int[] for _ in eachindex(sizes)]
            for i in eachindex(cid)
                push!(byc[cid[i]], i)
            end
            order, gaps = answer_order(d)
            DesignConsts(cid, sizes, byc, collect(Int, order), collect(Int, gaps))
        end
    end
end
known_block(d::ARDDesign)  = 1:K_known(d)
hidden_block(d::ARDDesign) = (K_known(d) + 1):K_total(d)
aux_block(d::ARDDesign)    = (K_total(d) + 1):n_columns(d)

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
columns first, followed by the design's auxiliary columns if it has any
(`n × (K′ + K + A)`).
"""
struct ARDData
    Y::Matrix{Int}
    design::ARDDesign
    function ARDData(Y::AbstractMatrix{<:Integer}, design::ARDDesign)
        size(Y) == (design.n, n_columns(design)) ||
            error("Y is $(size(Y)); design expects $((design.n, n_columns(design)))")
        new(Matrix{Int}(Y), design)
    end
end

Base.size(data::ARDData) = size(data.Y)
known_block(data::ARDData)  = view(data.Y, :, known_block(data.design))
hidden_block(data::ARDData) = view(data.Y, :, hidden_block(data.design))
aux_block(data::ARDData)    = view(data.Y, :, aux_block(data.design))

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
