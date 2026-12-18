# Prior predictive check of the visibility-spread prior of the combined model: s_τ ~ U(0, 1), the
# response model's default, against U(0, 1.5), the prior of the combined configs. Both with the
# informative visibility prior h_k and the other priors of scripts/02_prior_predictive.jl, whose
# statistics this uses. Records where ESPHS falls in each prior predictive distribution
# (paper Section 6.1).
#
#   julia --project=. -t 8 scripts/05_stau_prior_check.jl
#   NSIM=200 julia ...        (quicker; default 1000)
#
# Output: results/prior_predictive/stau_check.csv (prior × statistic: ESPHS value, 2.5% and 97.5%
# prior predictive quantiles, ESPHS percentile, covered by the 95% interval).

using NeuralNSUM, Random, Statistics, DataFrames, Printf, Distributions

const SEED = 20261218
const NSIM = parse(Int, get(ENV, "NSIM", "1000"))
data, _ = load_esphs(); design = data.design
prior = esphs_sim_prior(K_hidden(design))
name_items = ["nsengimana", "murekatete", "twahirwa", "mukandekezi", "nsabimana", "mukamana",
              "ndayambaje", "nyiraneza", "bizimana", "nyirahabimana", "ndagijimana", "mukandayisenga"]
is_name = [n in name_items for n in design.known_names]
function stats(d::ARDData)
    s = signature_statistics(d; is_name); Yk = known_block(d)
    merge(s, (known_zero_rate = mean(Yk .== 0), mean_log1p_total = mean(log1p.(vec(sum(Yk; dims = 2))))))
end
obs = stats(data)
rows = NamedTuple[]
for smax in (1.0, 1.5)
    m = SeqRecallNSUM(community = :latent, sτ_dist = Uniform(0.0, smax), hidden_shift_dist = visibility_prior())
    res = Vector{Any}(undef, NSIM)
    t = @elapsed Threads.@threads for j in 1:NSIM
        rng = Xoshiro(SEED + j)        # the same seeds for both priors
        res[j] = stats(simulate_data(m, sample_theta(prior, rng), design; rng))
    end
    @printf "s_tau ~ U(0, %.1f): %d draws in %.1f s\n" smax NSIM t
    for nm in keys(obs)
        v = [Float64(getfield(r, nm)) for r in res]; v = v[isfinite.(v)]; o = Float64(getfield(obs, nm))
        lo, hi = quantile(v, 0.025), quantile(v, 0.975)
        push!(rows, (stau_max = smax, statistic = String(nm), observed = o, q025 = lo, q975 = hi,
                     percentile = mean(v .< o), covered_95 = lo <= o <= hi))
    end
end
df = DataFrame(rows)
write_results(joinpath(@__DIR__, "..", "results", "prior_predictive", "stau_check.csv"), df)
show(unstack(df, :statistic, :stau_max, :percentile; renamecols = x -> "pct_U(0,$x)"), allrows = true)
println()
