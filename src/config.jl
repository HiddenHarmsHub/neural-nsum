# Experiment configurations: one TOML file per experiment (config/experiments/),
# giving the model, design, prior, network, training budget and assessment
# settings. Every training, assessment and HMC script takes a config name, so
# a run is defined by a file in git plus a seed.

const CONFIG_DIR = normpath(joinpath(@__DIR__, "..", "config", "experiments"))

"""
    load_experiment(name_or_path) -> NamedTuple (name, cfg, model, design, prior)

Reads `config/experiments/<name>.toml` (or a path) and builds the model,
design and prior it describes.

A name `<base>__loo_<population>` with no file of its own is the leave-one-out
experiment of config `<base>`: the same settings, with the known population
`<population>` held out (`[design] holdout`, see [`esphs_holdout`](@ref)). Its
members are saved under that full name.
"""
function load_experiment(x::AbstractString)
    path = isfile(x) ? x : joinpath(CONFIG_DIR, x * ".toml")
    holdout = nothing
    if !isfile(path) && occursin("__loo_", x)
        base, holdout = split(x, "__loo_"; limit = 2)
        path = joinpath(CONFIG_DIR, base * ".toml")
    end
    isfile(path) || error("no experiment config at $path")
    cfg = TOML.parsefile(path)
    name = get(cfg, "name", splitext(basename(path))[1])
    if !isnothing(holdout)
        cfg["design"]["holdout"] = String(holdout)
        name = x
        cfg["name"] = x
    end
    design = design_from_config(cfg["design"])
    prior = prior_from_config(cfg["prior"], design)
    model = model_from_config(cfg["model"], design)
    (; name, cfg, model, design, prior, path)
end

"""
    design_from_config(d::Dict) -> ARDDesign

`type` is one of:
- `"esphs"`: the public file's design; optional `holdout` (a known population moved
  to the hidden block, for a leave-one-out back estimate)
- `"esphs_dhs"`: the DHS microdata; needs `version`; `probe = true` adds the
  named-acquaintance columns of the joint model
- `"esphs_subdesign"`: whole ESPHS clusters; needs `n` and `seed`
- `"toy"`: needs `n`; optional `cluster_size`
"""
function design_from_config(d::Dict)
    t = d["type"]
    t == "esphs" && haskey(d, "holdout") && return esphs_holdout(esphs_design(), d["holdout"])
    t == "esphs" && return esphs_design()
    t == "esphs_dhs" && return first(load_esphs_dhs(version = Symbol(d["version"]), probe = get(d, "probe", false))).design
    t == "esphs_subdesign" && return esphs_subdesign(d["n"]; rng = Xoshiro(d["seed"]))
    t == "toy" && return toy_design(n = d["n"], cluster_size = get(d, "cluster_size", nothing))
    error("unknown design type $t")
end

"""
    prior_from_config(d::Dict, design) -> NSUMPrior

`type` is `"esphs_sim_prior"` (optional `log10p = [lo, hi]` and `sigma_d = [lo, hi]`)
or `"default_sim_prior"`.
"""
function prior_from_config(d::Dict, design::ARDDesign)
    t = d["type"]
    if t == "esphs_sim_prior"
        lp = get(d, "log10p", [-4.5, -1.5])
        sd = get(d, "sigma_d", [0.2, 1.2])
        return esphs_sim_prior(K_hidden(design); log10p = (lp[1], lp[2]), sigma_d = (sd[1], sd[2]))
    end
    t == "default_sim_prior" && return default_sim_prior(K_hidden(design))
    error("unknown prior type $t")
end

const _SYMBOL_FIELDS = ("count", "community", "block_by")

"""
    model_from_config(d::Dict) -> ARDModel

`type` names a simulator (`StandardNSUM`, `SBMNSUM`, `LatentSpaceNSUM`,
`RecallSubsetNSUM`, `ClusteredNSUM`, `SeqRecallNSUM`). The other keys are
keyword arguments of its constructor that are plain values (`count`,
`community`, `block_by`, `known_structure`, `B`, `t5`, `t10`, ...).
Distribution-valued priors keep their defaults, with these special keys:
- `hidden_shift` = `"none"` | `"visibility_prior"` | `"visibility_prior_x2"` |
  `"visibility_prior_pooled"` (the pooled prior for MSM and drug users) |
  `"visibility_prior_cross_arm"` (the prior built from the Standard arm only,
  `results/visibility/h_prior_cross_arm.csv`, for fits to the Meal arm) |
  `"uniform"` (h_k ~ U(`h_bounds`), independently per hidden population; default
  bounds [-6, 2]; for the joint model), for `SeqRecallNSUM`. With a `design`, the prior follows its hidden populations, and a
  held-out known population gets no shift (see [`visibility_prior`](@ref)).
- `stau_max` (a number) sets the visibility scatter prior `sτ_dist = Uniform(0, stau_max)`
  (default 1).
- `[model.fix]`, a table of parameter = value, fixes nuisance parameters at a value
  (a `Dirac` prior): the nested values of the decomposition configs. Keys are the
  constructor's `*_dist` field names without `_dist`, or the ASCII aliases in
  `_FIX_ALIASES` (`a`, `rho_d`, `psi`, `stau`, `mq`, `kappa_q`, `alpha0`, ...). TOML
  writes infinity as `inf`.
"""
function model_from_config(d::Dict, design::Union{Nothing, ARDDesign} = nothing)
    ctor = Dict("StandardNSUM" => StandardNSUM, "SBMNSUM" => SBMNSUM,
                "LatentSpaceNSUM" => LatentSpaceNSUM, "RecallSubsetNSUM" => RecallSubsetNSUM,
                "ClusteredNSUM" => ClusteredNSUM, "SeqRecallNSUM" => SeqRecallNSUM)[d["type"]]
    kw = Dict{Symbol, Any}()
    for (k, v) in d
        k in ("type", "hidden_shift", "stau_max", "fix", "h_bounds") && continue
        kw[Symbol(k)] = k in _SYMBOL_FIELDS ? Symbol(v) : v
    end
    hs = get(d, "hidden_shift", "none")
    pops = isnothing(design) ? ESPHS_HIDDEN : design.hidden_names
    vp(; kw2...) = visibility_prior(; populations = pops, heldout_zero = true, kw2...)
    if hs == "visibility_prior"
        kw[:hidden_shift_dist] = vp()
    elseif hs == "visibility_prior_x2"
        kw[:hidden_shift_dist] = vp(; scale = 2.0)
    elseif hs == "visibility_prior_pooled"
        kw[:hidden_shift_dist] = vp(; pooled = ["msm", "idu"])
    elseif hs == "visibility_prior_cross_arm"
        kw[:hidden_shift_dist] = visibility_prior(joinpath(@__DIR__, "..", "results", "visibility", "h_prior_cross_arm.csv");
                                                  populations = pops, heldout_zero = true)
    elseif hs == "uniform"
        lo, hi = Float64.(get(d, "h_bounds", [-6.0, 2.0]))
        kw[:hidden_shift_dist] = [Uniform(lo, hi) for _ in pops]
    elseif hs != "none"
        error("unknown hidden_shift $hs")
    end
    haskey(d, "stau_max") && (kw[:sτ_dist] = Uniform(0.0, Float64(d["stau_max"])))
    for (k, v) in get(d, "fix", Dict())
        f = get(_FIX_ALIASES, k, Symbol(k * "_dist"))
        hasfield(ctor, f) || error("$(d["type"]) has no prior $f to fix (key $k)")
        kw[f] = Dirac(Float64(v))
    end
    ctor(; kw...)
end

const _FIX_ALIASES = Dict("a" => :a_dist, "rho_d" => :ρd_dist, "psi" => :ψ_dist, "stau" => :sτ_dist,
                          "mq" => :mq_dist, "kappa_q" => :κq_dist, "alpha0" => :α0_dist,
                          "s_alpha" => :sα_dist, "kappa" => :κ_dist, "gamma" => :γ_dist,
                          "beta0" => :β0_dist, "s_beta" => :sβ_dist, "zeta" => :ζ_dist,
                          "s_eps" => :sε_dist, "ell" => :ℓ_dist, "sigma_w" => :σμ_dist)

"""
    experiment_data(ex) -> ARDData

The ESPHS responses that match an experiment's design: the public file (with the
held-out known population moved to the hidden block, if the design has one), or
the DHS microdata of the design's version for `type = "esphs_dhs"`.
"""
function experiment_data(ex)
    d = ex.cfg["design"]
    t = d["type"]
    if t == "esphs"
        data = first(load_esphs())
        return haskey(d, "holdout") ? esphs_holdout(data, d["holdout"]) : data
    elseif t == "esphs_dhs"
        return first(load_esphs_dhs(version = Symbol(d["version"]), probe = get(d, "probe", false)))
    end
    error("no ESPHS data for design type $t")
end

# ---- saving and loading trained members -------------------------------------

"""Directory for the trained members of an experiment (under output/, which is gitignored)."""
model_dir(name::AbstractString) = normpath(joinpath(@__DIR__, "..", "output", "models", name))

"""
    build_nbe_from_config(exp, standardisation) -> SharedQuantileEstimator
"""
function build_nbe_from_config(exp, standardisation)
    n = exp.cfg["network"]
    build_quantile_estimator(exp.design, exp.prior, standardisation;
                             nested = n["nested"], weighted = get(n, "weighted", false),
                             width = n["width"], depth = n["depth"], h1 = n["h1"], h2 = n["h2"],
                             summary_dim = n["summary_dim"])
end

"""
    build_npe_from_config(exp, nbe) -> PosteriorEstimator
"""
build_npe_from_config(exp, nbe) =
    build_npe(nbe; dstar = exp.cfg["npe"]["dstar"], num_coupling_layers = exp.cfg["npe"]["num_coupling_layers"])

"""
    save_member(dir, nbe, npe, standardisation)

Saves the CPU model states (BSON) and the standardisation constants.
"""
function save_member(dir::AbstractString, nbe, npe, standardisation)
    mkpath(dir)
    BSON.bson(joinpath(dir, "nbe.bson"), Dict(:state => Flux.state(cpu(nbe))))
    isnothing(npe) || BSON.bson(joinpath(dir, "npe.bson"), Dict(:state => Flux.state(cpu(npe))))
    BSON.bson(joinpath(dir, "standardisation.bson"),
              Dict(:μ => standardisation[1], :σ => standardisation[2]))
end

"""
    load_member(exp, dir) -> (nbe, npe_or_nothing)
"""
function load_member(exp, dir::AbstractString)
    s = BSON.load(joinpath(dir, "standardisation.bson"))
    st = (s[:μ], s[:σ])
    nbe = build_nbe_from_config(exp, st)
    Flux.loadmodel!(nbe, BSON.load(joinpath(dir, "nbe.bson"))[:state])
    npath = joinpath(dir, "npe.bson")
    npe = nothing
    if isfile(npath)
        npe = build_npe_from_config(exp, nbe)
        Flux.loadmodel!(npe, BSON.load(npath)[:state])
    end
    nbe, npe
end

"""
    load_members(exp) -> (nbes, npes)

All trained members of an experiment (the `member_*` directories that contain
an `nbe.bson`), in member order. `npes` holds only the members with an NPE.
"""
function load_members(exp)
    root = model_dir(exp.name)
    isdir(root) || error("no trained members in $root")
    dirs = sort(filter(d -> startswith(d, "member_") && isfile(joinpath(root, d, "nbe.bson")), readdir(root));
                by = d -> parse(Int, split(d, "_")[2]))
    isempty(dirs) && error("no trained members in $root")
    loaded = [load_member(exp, joinpath(root, d)) for d in dirs]
    first.(loaded), filter(!isnothing, last.(loaded))
end
