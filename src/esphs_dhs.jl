# ESPHS 2011 raw microdata (DHS distribution, World Bank catalog 2883), from
# data/DHS/RWIQ6AFL (individual questionnaire, fixed-width with a Stata dictionary).
#
# Do not commit data/DHS/: DHS terms of use forbid redistribution. It is gitignored.
#
# Facts checked on 2026-11-30:
# - 4,669 completed interviews: 2,273 with qqtype = 1 ("Standard", the
#   acquaintance definition of knowing) and 2,396 with qqtype = 2 ("Meal").
#   130 clusters and 40 interviewers. Interviewers are crossed with clusters:
#   most clusters had 4 interviewers, and each interviewer worked about 16
#   clusters.
# - The public networkreporting file (n = 2,406) is the **Meal** version. Its
#   hidden-population means match qqtype = 2 exactly.
# - Count items are top-coded at 95 ("95 or more"). 99 is the DHS "Missing" code
#   (for example the public file's one `muslim` NA). The loader sets codes
#   96–99 on every count item (q201–q226, q302–q329, q402–q405) to `missing`.
# - Extra items not in the public file: the summation-method items q302–q329,
#   the section 5 alter-attribute game (q502–q515, "s" suffix = Standard
#   version), stigma ratings q601–q615, interviewer ids (qintnum), and the
#   sampling stratum (qhstrata).

const DHS_INDIVIDUAL = "RWIQ6AFL"

"""
    read_dhs_fixed(dct, dat) -> DataFrame

Read a DHS fixed-width file using its Stata infix dictionary (`.DCT`).
Integer columns are parsed as `Union{Missing, Int}`, and the few non-integer
fields as Float64. Blank fields become `missing`.
"""
function read_dhs_fixed(dct::AbstractString, dat::AbstractString)
    spec = Tuple{String, Int, Int}[]
    for l in eachline(dct)
        m = match(r"^\s*\w+\s+(\w+)\s+1:\s*(\d+)-\s*(\d+)", l)
        m === nothing || push!(spec, (m[1], parse(Int, m[2]), parse(Int, m[3])))
    end
    lines = readlines(dat)
    cols = map(spec) do (name, a, b)
        v = Vector{Any}(undef, length(lines))
        for (i, l) in enumerate(lines)
            s = strip(SubString(l, min(a, lastindex(l) + 1), min(b, lastindex(l))))
            v[i] = isempty(s) ? missing : something(tryparse(Int, s), parse(Float64, s))
        end
        name => identity.(v)
    end
    DataFrame(cols)
end

"""
    load_esphs_dhs(; version = :meal, missing = :drop, topcode = nothing,
                   total_population = 10e6, datadir) -> (data::ARDData, survey::DataFrame)

Load the ESPHS microdata into the same layout as [`load_esphs`](@ref): 22 known
populations (networkreporting names and sizes), then the 4 hidden populations.
The design carries the clusters, regions, weights (`qweight / 1e6`) and q-numbers.

- `version`: `:meal` (qqtype 2, the same definition as the public file),
  `:standard` (qqtype 1), or `:both`. The two definitions give counts that
  differ by a factor of about 2, so do not pool them for estimation.
- Codes 96–99 (DHS missing) on count items become `missing`. `missing = :drop`
  then drops those respondents: 1 in Meal, 3 in Standard.
- `survey` has the ARD columns renamed to the networkreporting names (`widower`,
  …, `sex.workers`, `died`, `civil.servant`, …), as in `load_esphs`. It also
  keeps every raw column, including `qintnum` (interviewer), `qqtype`,
  `qhstrata` and `q302`–`q329`.
- `probe = true` appends the answers of the named-acquaintance module (section 5) as the
  auxiliary columns `PROBE_AUX_NAMES`, for the joint model `SeqRecallNSUM(probe = true)`
  (see [`probe_aux_columns`](@ref)). Needs `version = :meal` or `:standard`.
"""
function load_esphs_dhs(; version::Symbol = :meal, missing::Symbol = :drop, topcode = nothing,
                        total_population::Real = 10e6, probe::Bool = false,
                        datadir::AbstractString = joinpath(_datadir(), "DHS"))
    dir = joinpath(datadir, DHS_INDIVIDUAL)
    isdir(dir) || error("DHS microdata not found at $dir (they are not in git; see CLAUDE.md)")
    raw = read_dhs_fixed(joinpath(dir, DHS_INDIVIDUAL * ".DCT"), joinpath(dir, DHS_INDIVIDUAL * ".DAT"))
    raw = raw[coalesce.(raw.qresult, 0) .== 1, :]
    if version === :meal
        raw = raw[raw.qqtype .== 2, :]
    elseif version === :standard
        raw = raw[raw.qqtype .== 1, :]
    elseif version !== :both
        error("version must be :meal, :standard or :both")
    end

    for q in ESPHS_INSTRUMENT                         # DHS missing codes on count items
        c = "q$q"
        raw[!, c] = [ismissing(x) || x <= 95 ? x : Base.missing for x in raw[!, c]]   # `missing` is shadowed by the kwarg
    end

    kp = CSV.read(joinpath(_datadir(), "networkreporting_knownpop.csv"), DataFrame)
    known_names = String.(kp[!, "known.popn"])
    cols = vcat(known_names, ESPHS_HIDDEN)
    for (name, q) in ESPHS_QNUM                       # add networkreporting-named copies
        raw[!, name] = raw[!, "q$q"]
    end

    if missing === :drop
        keep = [all(!ismissing(raw[i, c]) for c in cols) for i in 1:nrow(raw)]
        raw = raw[keep, :]
    elseif missing !== :zero
        error("missing must be :drop or :zero")
    end

    Y = Matrix{Int}(undef, nrow(raw), length(cols))
    for (k, c) in enumerate(cols)
        Y[:, k] .= coalesce.(raw[!, c], 0)
    end
    isnothing(topcode) || (Y .= min.(Y, topcode))

    aux = probe ? probe_aux_columns(raw; version) : zeros(Int, nrow(raw), 0)
    design = ARDDesign(nrow(raw), kp.size ./ total_population, known_names, ESPHS_HIDDEN,
                       Int.(raw.qcluster), Int.(raw.qhregion), Float64.(raw.qweight) ./ 1e6,
                       [ESPHS_QNUM[c] for c in cols], total_population, ESPHS_INSTRUMENT,
                       probe ? PROBE_AUX_NAMES : String[])
    ARDData(hcat(Y, aux), design), raw
end

# ---------------------------------------------------------------------------
# Section 5: probe alters ("name cards")
# ---------------------------------------------------------------------------
# Respondents are shown cards with names. For each sex, they say whether they
# know anyone with those names (q502 / q509) and whether it is one person or
# more (q502a / q509a). If one, they describe that person. If more, they
# describe the best-known and the second-best-known. Each description covers
# four neutral attributes (yes/no: under 25, lives in Kigali, married, smokes)
# and the hidden-population behaviours (yes/no/don't know, "ever", then "past
# 12 months" if ever = yes). Codes: 1 yes, 2 no, 8 don't know, 9 missing.
#
# Variable layout. Meal version (no suffix): men block q502–q508, women block
# q509–q515. Standard version ("s" suffix): women block q502s–q508s, men block
# q509s–q515s. Within a block, the first two questions are know/how many,
# then (neutral, hidden) pairs for the only, best-known and second-best-known
# alter.

const _PROBE_NEUTRAL = (young = 'a', kigali = 'b', married = 'c', smoker = 'd')
const _PROBE_HIDDEN = Dict(
    :male   => (msm = ('a', 'b'), buy = ('c', 'd'), sell = ('e', 'f'), inject = ('g', 'h')),
    :female => (buy = ('a', 'b'), sell = ('c', 'd'), inject = ('e', 'f')))

# yes/no/don't know/missing coding for one ever/12-month pair
function _probe_status(ever, past12)
    (ismissing(ever) || ever == 9) && return (ever = :missing, past12 = :missing)
    ever == 8 && return (ever = :dk, past12 = :dk)
    ever == 2 && return (ever = :no, past12 = :no)
    ever == 1 || return (ever = :missing, past12 = :missing)
    p = (ismissing(past12) || past12 == 9) ? :missing : past12 == 1 ? :yes : past12 == 2 ? :no :
        past12 == 8 ? :dk : :missing
    (ever = :yes, past12 = p)
end

"""
    probe_alters(survey; version) -> DataFrame

One row per described probe alter in the DHS section 5 name-card game. `survey`
is the second return value of `load_esphs_dhs(version = …)`, and `version` must
match it (`:meal` or `:standard`).

Columns:
- `row`: the respondent's row in `survey`
- `cluster`, `weight`, `interviewer`, `resp_sex`
- `alter_sex`: `:male` or `:female`
- `rank`: `:only`, `:best` or `:second`
- the neutral attributes (`young`, `kigali`, `married`, `smoker`) as
  `Union{Missing, Bool}`
- the hidden behaviours, as `<behaviour>_ever` and `<behaviour>_12m` with
  values `:yes`, `:no`, `:dk` or `:missing`. The behaviours are `msm` (men
  only), `buy`, `sell` and `inject`.
"""
function probe_alters(survey::DataFrame; version::Symbol)
    version in (:meal, :standard) || error("version must be :meal or :standard")
    sfx = version === :meal ? "" : "s"
    blocks = version === :meal ? ((:male, 502), (:female, 509)) : ((:female, 502), (:male, 509))
    col(q, l = "") = survey[!, "q$(q)$(l)$(sfx)"]
    rows = NamedTuple[]
    for (asex, q0) in blocks
        know, howmany = col(q0), col(q0, "a")
        # (rank, neutral q, hidden q)
        slots = ((:only, q0 + 1, q0 + 2), (:best, q0 + 3, q0 + 4), (:second, q0 + 5, q0 + 6))
        hid = _PROBE_HIDDEN[asex]
        for i in 1:nrow(survey)
            coalesce(know[i], 0) == 1 || continue
            hm = coalesce(howmany[i], 0)
            hm in (1, 2) || continue
            for (rank, qn, qh) in slots
                (hm == 1) == (rank === :only) || continue
                yn(x) = (ismissing(x) || x ∉ (1, 2)) ? missing : x == 1
                neutral = (; (k => yn(col(qn, string(l))[i]) for (k, l) in pairs(_PROBE_NEUTRAL))...)
                hidden = Dict{Symbol, Symbol}()
                for b in (:msm, :buy, :sell, :inject)
                    if haskey(hid, b)
                        le, l12 = hid[b]
                        st = _probe_status(col(qh, string(le))[i], col(qh, string(l12))[i])
                        hidden[Symbol(b, "_ever")] = st.ever
                        hidden[Symbol(b, "_12m")] = st.past12
                    else
                        hidden[Symbol(b, "_ever")] = :missing
                        hidden[Symbol(b, "_12m")] = :missing
                    end
                end
                push!(rows, merge((row = i, cluster = survey.qcluster[i], weight = survey.qweight[i] / 1e6,
                                   interviewer = survey.qintnum[i], resp_sex = survey.qsex[i],
                                   alter_sex = asex, rank = rank), neutral,
                                  (; (k => hidden[k] for k in sort(collect(keys(hidden))))...)))
            end
        end
    end
    DataFrame(rows)
end

"""
    probe_aux_columns(survey; version) -> Matrix{Int} (n × 11)

The answers of the named-acquaintance module summarised per respondent, in the order of
`PROBE_AUX_NAMES`: the numbers of named women and men described (0–2 each), the named
women reported as smokers, and for each behaviour of `PROBE_TARGETS` the "yes" and the
"don't know" counts among the described people of the relevant sex. Missing answers count
as "don't know"; a smoking answer that is missing or "don't know" counts as not a smoker.
Rows follow `survey` (the second return value of `load_esphs_dhs`).
"""
function probe_aux_columns(survey::DataFrame; version::Symbol)
    version in (:meal, :standard) || error("the named-acquaintance module needs version = :meal or :standard")
    pa = probe_alters(survey; version)
    A = zeros(Int, nrow(survey), length(PROBE_AUX_NAMES))
    for r in eachrow(pa)
        i = r.row
        fem = r.alter_sex === :female
        A[i, fem ? 1 : 2] += 1
        fem && coalesce(r.smoker, false) && (A[i, 3] += 1)
        for (t, (_, col, sex)) in enumerate(PROBE_TARGETS)
            (sex === :both || (sex === :female) == fem) || continue
            st = r[col]
            st === :yes && (A[i, 2 + 2t] += 1)
            st in (:dk, :missing) && (A[i, 3 + 2t] += 1)
        end
    end
    A
end
