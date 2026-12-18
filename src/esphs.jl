# Rwanda ESPHS 2011 loader (public-use file from the `networkreporting` R package).
#
# The questionnaire numbering (docs/rwanda_report.pdf, the World Bank microdata
# catalog 2883 data dictionary) is:
#   q201–q225  the ARD known-population items, in this order
#   q226       number of people who died (not a known population)
#   q302–q329  summation-method relationship-type items (not in the public file)
#   q402–q405  hidden populations: FSW, MSM, drug users, clients
# So the hidden items come **last**, after about 50 other count questions.
#
# The instrument was fielded in two versions, with two different definitions
# of "knowing" someone (variable qqtype; each version went to half the
# households). The public file (n = 2,406) appears to contain one version only.

const ESPHS_QNUM = Dict(
    "widower" => 201, "nurse.or.doctor" => 202, "male.community.health" => 203,
    "teacher" => 204, "woman.smoke" => 205, "priest" => 206, "civil.servant" => 207,
    "woman.gave.birth" => 208, "muslim" => 209, "incarcerated" => 210, "judge" => 211,
    "man.divorced" => 212, "treatedfortb" => 213, "nsengimana" => 214,
    "murekatete" => 215, "twahirwa" => 216, "mukandekezi" => 217, "nsabimana" => 218,
    "mukamana" => 219, "ndayambaje" => 220, "nyiraneza" => 221, "bizimana" => 222,
    "nyirahabimana" => 223, "ndagijimana" => 224, "mukandayisenga" => 225,
    "died" => 226,
    "sex.workers" => 402, "msm" => 403, "idu" => 404, "clients" => 405,
)
const ESPHS_HIDDEN = ["sex.workers", "msm", "idu", "clients"]

"""
Every count item in the ESPHS instrument, in the order asked: the ARD block
q201–q226, the summation-method block q302–q329, then the hidden block
q402–q405 (docs/rwanda_report.pdf). Used as `ARDDesign.instrument`.
"""
const ESPHS_INSTRUMENT = vcat(201:226, 302:329, 402:405)

"""ARD items asked in the survey that are not known populations (sizes unknown)."""
const ESPHS_OTHER_ITEMS = ["civil.servant", "judge", "treatedfortb", "died"]

_datadir() = normpath(joinpath(@__DIR__, "..", "data"))

"""
    load_esphs(; missing = :drop, topcode = nothing, total_population = 10e6,
               datadir) -> (data::ARDData, survey::DataFrame)

Load the ESPHS public-use file into an `ARDData`. The 22 known-population
columns (in `networkreporting_knownpop.csv` order) come first, then the 4
hidden columns. The design carries the cluster ids (130 clusters), the region
strata, the individual weights (`indweight`) and the questionnaire q-numbers.

- `missing = :drop` removes respondents with a missing value in any column
  used. Only one does: a `muslim` NA. The legacy loader silently set NAs to 0;
  `missing = :zero` reproduces that.
- `topcode = c` caps every count at c. The networkreporting vignette, and the
  legacy R baseline, top-code the known populations at 30. The Julia pipeline
  did not. Pass the same value everywhere.
- `total_population` is 10 million, the figure the networkreporting vignette
  uses.

`survey` is the raw file, with the same respondent filter applied.
"""
function load_esphs(; missing::Symbol = :drop, topcode = nothing,
                    total_population::Real = 10e6, datadir::AbstractString = _datadir())
    survey = CSV.read(joinpath(datadir, "networkreporting_survey.csv"), DataFrame;
                      missingstring = ["NA", ""])
    kp = CSV.read(joinpath(datadir, "networkreporting_knownpop.csv"), DataFrame)
    known_names = String.(kp[!, "known.popn"])
    cols = vcat(known_names, ESPHS_HIDDEN)

    if missing === :drop
        keep = [all(!ismissing(survey[i, c]) for c in cols) for i in 1:nrow(survey)]
        survey = survey[keep, :]
    elseif missing !== :zero
        error("missing must be :drop or :zero")
    end

    Y = Matrix{Int}(undef, nrow(survey), length(cols))
    for (k, c) in enumerate(cols)
        Y[:, k] .= coalesce.(survey[!, c], 0)
    end
    isnothing(topcode) || (Y .= min.(Y, topcode))

    regions = sort(unique(String.(survey.region)))
    region_id = [findfirst(==(r), regions) for r in String.(survey.region)]
    design = ARDDesign(nrow(survey), kp.size ./ total_population, known_names, ESPHS_HIDDEN,
                       Int.(survey.cluster), region_id, Float64.(survey.indweight),
                       [ESPHS_QNUM[c] for c in cols], total_population, ESPHS_INSTRUMENT)
    ARDData(Y, design), survey
end

"""
    esphs_design(; kwargs...) -> ARDDesign

The ESPHS design (n, known prevalences, clusters, regions, weights,
questionnaire order) without the responses. This is the default
simulation-study design. Keyword arguments go to [`load_esphs`](@ref).
"""
esphs_design(; kwargs...) = first(load_esphs(; kwargs...)).design

"""
    esphs_holdout(x, name) -> ARDDesign or ARDData

The ESPHS design (or data) with the known population `name` moved to the
first hidden column, so that an estimator trained on it estimates that
population's prevalence as if it were hidden: the leave-one-out back estimate.
The item keeps its questionnaire position, and `p_known` loses its entry; the
true size is `x.p_known[j] * total_population` of the original design.
"""
function esphs_holdout(d::ARDDesign, name::AbstractString)
    j = findfirst(==(name), d.known_names)
    isnothing(j) && error("$name is not a known population of this design")
    keep = setdiff(1:K_known(d), j)
    hid = (K_known(d) + 1):K_total(d)
    ARDDesign(d.n, d.p_known[keep], d.known_names[keep], vcat(name, d.hidden_names),
              d.cluster, d.region, d.weights, d.position[vcat(keep, j, hid)],
              d.total_population, d.instrument, d.aux_names)
end
function esphs_holdout(x::ARDData, name::AbstractString)
    d = x.design
    j = findfirst(==(name), d.known_names)
    isnothing(j) && error("$name is not a known population of this design")
    cols = vcat(setdiff(1:K_known(d), j), j, (K_known(d) + 1):n_columns(d))
    ARDData(x.Y[:, cols], esphs_holdout(d, name))
end

"""
    esphs_subdesign(n_target; rng) -> ARDDesign

A smaller design for gold-standard comparisons: whole ESPHS clusters,
sampled without replacement until at least `n_target` respondents are
included. Cluster sizes and the questionnaire order stay realistic.
"""
function esphs_subdesign(n_target::Int; rng::AbstractRNG = Random.default_rng(),
                         design::ARDDesign = esphs_design())
    labels = shuffle(rng, unique(design.cluster))
    idx = Int[]
    for c in labels
        append!(idx, findall(==(c), design.cluster))
        length(idx) >= n_target && break
    end
    subset_respondents(design, sort(idx))
end
