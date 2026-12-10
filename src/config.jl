# Experiment configurations: one TOML file per experiment (config/experiments/),
# giving the model, design, prior, network, training budget and assessment
# settings. Every training, assessment and HMC script takes a config name, so
# a run is defined by a file in git plus a seed.

const CONFIG_DIR = normpath(joinpath(@__DIR__, "..", "config", "experiments"))

"""
    load_experiment(name_or_path) -> NamedTuple (name, cfg, model, design, prior)

Reads `config/experiments/<name>.toml` (or a path) and builds the model,
design and prior it describes.
"""
function load_experiment(x::AbstractString)
    path = isfile(x) ? x : joinpath(CONFIG_DIR, x * ".toml")
    isfile(path) || error("no experiment config at $path")
    cfg = TOML.parsefile(path)
    name = get(cfg, "name", splitext(basename(path))[1])
    design = design_from_config(cfg["design"])
    prior = prior_from_config(cfg["prior"], design)
    model = model_from_config(cfg["model"])
    (; name, cfg, model, design, prior, path)
end

"""
    design_from_config(d::Dict) -> ARDDesign

`type` is one of:
- `"esphs"`: the public file's design
- `"esphs_dhs"`: the DHS microdata; needs `version`
- `"esphs_subdesign"`: whole ESPHS clusters; needs `n` and `seed`
- `"toy"`: needs `n`; optional `cluster_size`
"""
function design_from_config(d::Dict)
    t = d["type"]
    t == "esphs" && return esphs_design()
    t == "esphs_dhs" && return first(load_esphs_dhs(version = Symbol(d["version"]))).design
    t == "esphs_subdesign" && return esphs_subdesign(d["n"]; rng = Xoshiro(d["seed"]))
    t == "toy" && return toy_design(n = d["n"], cluster_size = get(d, "cluster_size", nothing))
    error("unknown design type $t")
end

"""
    prior_from_config(d::Dict, design) -> NSUMPrior

`type` is `"esphs_sim_prior"` (optional `log10p = [lo, hi]`) or `"default_sim_prior"`.
"""
function prior_from_config(d::Dict, design::ARDDesign)
    t = d["type"]
    if t == "esphs_sim_prior"
        lp = get(d, "log10p", [-4.5, -1.5])
        return esphs_sim_prior(K_hidden(design); log10p = (lp[1], lp[2]))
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
Distribution-valued priors keep their defaults, with one special key:
`hidden_shift` = `"none"` | `"visibility_prior"` | `"visibility_prior_x2"`,
for `SeqRecallNSUM`, and `stau_max` (a number), which sets its visibility scatter prior
`sτ_dist = Uniform(0, stau_max)` (default 1).
"""
function model_from_config(d::Dict)
    ctor = Dict("StandardNSUM" => StandardNSUM, "SBMNSUM" => SBMNSUM,
                "LatentSpaceNSUM" => LatentSpaceNSUM, "RecallSubsetNSUM" => RecallSubsetNSUM,
                "ClusteredNSUM" => ClusteredNSUM, "SeqRecallNSUM" => SeqRecallNSUM)[d["type"]]
    kw = Dict{Symbol, Any}()
    for (k, v) in d
        k in ("type", "hidden_shift", "stau_max") && continue
        kw[Symbol(k)] = k in _SYMBOL_FIELDS ? Symbol(v) : v
    end
    hs = get(d, "hidden_shift", "none")
    if hs == "visibility_prior"
        kw[:hidden_shift_dist] = visibility_prior()
    elseif hs == "visibility_prior_x2"
        kw[:hidden_shift_dist] = visibility_prior(; scale = 2.0)
    elseif hs != "none"
        error("unknown hidden_shift $hs")
    end
    haskey(d, "stau_max") && (kw[:sτ_dist] = Uniform(0.0, Float64(d["stau_max"])))
    ctor(; kw...)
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
