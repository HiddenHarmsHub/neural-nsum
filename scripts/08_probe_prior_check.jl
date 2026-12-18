# Prior predictive check of the joint model: the combined model plus the named-acquaintance
# module (SeqRecallNSUM(community = :latent, probe = true)), at the DHS Meal design, with the
# priors of config/experiments/seqrecall_latent_probe_esphs_meal_sd25.toml. Records where the
# ESPHS Meal arm falls in the prior predictive distribution of the ARD statistics of
# scripts/02_prior_predictive.jl and of the module's statistics (the mean of each auxiliary
# column, and the correlation between the number of named people described and the log of the
# respondent's total known-population report).
#
#   julia --project=. -t 8 scripts/08_probe_prior_check.jl [config]
#   NSIM=200 julia ...        (quicker; default 1000)
#
# Needs the DHS microdata (data/DHS). Output: results/prior_predictive/probe_check.csv.

using NeuralNSUM, Random, Statistics, DataFrames, Printf

const SEED = 20261219
const NSIM = parse(Int, get(ENV, "NSIM", "1000"))
cfg = isempty(ARGS) ? "seqrecall_latent_probe_esphs_meal_sd25" : ARGS[1]
ex = load_experiment(cfg)
data = experiment_data(ex)
design = data.design
K_aux(design) > 0 || error("$cfg has no auxiliary columns")
name_items = ["nsengimana", "murekatete", "twahirwa", "mukandekezi", "nsabimana", "mukamana",
              "ndayambaje", "nyiraneza", "bizimana", "nyirahabimana", "ndagijimana", "mukandayisenga"]
is_name = [n in name_items for n in design.known_names]
function stats(d::ARDData)
    s = signature_statistics(d; is_name); Yk = known_block(d); A = aux_block(d)
    aux = (; (Symbol("mean_", n) => mean(view(A, :, j)) for (j, n) in enumerate(d.design.aux_names))...)
    described = vec(A[:, 1] .+ A[:, 2]); ltot = log1p.(vec(sum(Yk; dims = 2)))
    merge(s, (known_zero_rate = mean(Yk .== 0), mean_log1p_total = mean(ltot)), aux,
          (cor_described_total = std(described) > 0 ? cor(described, ltot) : 0.0,))
end
obs = stats(data)
res = Vector{Any}(undef, NSIM)
t = @elapsed Threads.@threads for j in 1:NSIM
    rng = Xoshiro(SEED + j)
    res[j] = stats(ARDData(simulate(ex.model, sample_theta(ex.prior, rng), design; rng), design))
end
@printf "%s: %d prior predictive surveys in %.1f s\n" cfg NSIM t
rows = NamedTuple[]
for nm in keys(obs)
    v = [Float64(getfield(r, nm)) for r in res]; v = v[isfinite.(v)]; o = Float64(getfield(obs, nm))
    lo, hi = quantile(v, 0.025), quantile(v, 0.975)
    push!(rows, (config = cfg, statistic = String(nm), observed = o, q025 = lo, q975 = hi,
                 percentile = mean(v .< o), covered_95 = lo <= o <= hi))
    @printf "  %-28s ESPHS %9.4f   95%% [%9.4f, %9.4f]   pct %.3f %s\n" nm o lo hi mean(v .< o) (lo <= o <= hi ? "" : "  <-- outside")
end
write_results(joinpath(@__DIR__, "..", "results", "prior_predictive", "probe_check.csv"), DataFrame(rows))
