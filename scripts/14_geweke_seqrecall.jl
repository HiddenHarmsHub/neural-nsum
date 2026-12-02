# Geweke (2004) joint-distribution test of the exact SeqRecall sampler
# (baselines/seqrecall_gibbs.jl) against the simulator itself.
#
#   julia --project=. -t 4 scripts/14_geweke_seqrecall.jl [n_respondents = 20] [iterations = 4000] [seed]
#
# Each test chain alternates
#   (a) one sampler iteration (FFBS + NUTS, kernel fixed after adaptation) given the data;
#   (b) fresh respondent latents (d_i, q_i, α_i, β_i) and data Y from `simulate_full` given the
#       current globals, cluster × item effects v and visibility scatter e.
# If the likelihood and the sampler are both right, the chain's stationary distribution is the
# joint prior, so every global's marginal must be its prior. We test the prior CDF values
# u = F(g), which must be Uniform(0, 1): mean 1/2 and mean of u² 1/3, with MC SEs from the
# effective sample size over the pooled chains. Any |z| > 4 is a failure; the max |z| over all tests is reported.
#
# Output: results/validation/geweke_seqrecall.csv

using NeuralNSUM, Random, Statistics, Distributions, DataFrames, Printf, MCMCChains
include(joinpath(@__DIR__, "..", "baselines", "baselines.jl"))

const NRESP = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 20
const ITERS = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4000
const BURN = 300
const SEED = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 20261205

prior = esphs_sim_prior()
model = SeqRecallNSUM()
design = esphs_subdesign(NRESP; rng = Xoshiro(20261204))
sp = SRSpec(design, prior, model)
ng = length(sp.gnames)

"(θ, η) for the simulator, from the sampler's unconstrained state."
function theta_eta(sp, u)
    gv = sr_params(sp, u)[9]
    θ = vcat(gv[1], gv[2], _logp(gv[3:(2 + sp.Kh)], sp.pscales))
    o = 2 + sp.Kh
    nt = NamedTuple{SR_NUISANCE}(Tuple(gv[(o + 1):(o + 16)]))
    h = sp.hmode === :fixed ? fill(sp.hfixed, sp.Kh) : sp.hmode === :shared ? fill(gv[o + 17], sp.Kh) : gv[(o + 17):end]
    ev = sp.hmode === :vector ? vcat(u[sp.off.ev], zeros(sp.Kh)) : u[sp.off.ev]
    θ, merge(nt, (; v = reshape(u[sp.off.v], sp.C, sp.K), h, e = ev))
end

"Draw (latents, Y) | globals from the simulator and write the latents into u."
function refresh!(rng, sp, u, model, design)
    θ, η = theta_eta(sp, u)
    Y, lat = simulate_full(model, θ, η, design, rng)
    u[sp.off.ld] .= log.(lat.d)
    # a Beta draw can be exactly 0 or 1 in Float64 (small κq); clamp logit q to ±36 (q within
    # 1e-16 of the bound), which leaves Y's distribution unchanged to working precision
    u[sp.off.lq] .= clamp.(log.(lat.q ./ (1 .- lat.q)), -36.0, 36.0)
    u[sp.off.e] .= (lat.α .- η.α0) ./ η.sα
    u[sp.off.f] .= (lat.β .- η.β0) ./ η.sβ
    Y
end

function geweke_chain(seed)
    rng = Xoshiro(seed)
    # start from an exact joint-prior draw
    u = zeros(sr_dim(sp))
    for j in 1:ng
        u[j] = _untr(sp.gdists[j], rand(rng, sp.gdists[j]))
    end
    u[sp.off.v] .= randn(rng, length(sp.off.v)); u[sp.off.ev] .= randn(rng, length(sp.off.ev))
    Y = refresh!(rng, sp, u, model, design)
    S = SRSampler(rng, sp, Y, u)
    G = zeros(ITERS, ng)
    smax = 0
    for it in 1:(BURN + ITERS)
        u, _ = sr_step!(rng, S, u; it, n_adapts = BURN)       # adaptation only during burn-in
        Y = refresh!(rng, sp, u, model, design)
        sr_set_data!(S, Y)
        it > BURN && (G[it - BURN, :] .= sr_params(sp, u)[9])
        # progress trace: a new record answer sum, or every 250 iterations
        s = maximum(sum(Y; dims = 2))
        if s > smax || it % 250 == 0
            smax = max(smax, s)
            g = sr_params(sp, u)[9]
            println(@sprintf("[chain %d it %5d] max Σy %6d (record %6d)  live %.2f GB  ", seed - SEED, it, s, smax,
                             Base.gc_live_bytes() / 1e9),
                    join((@sprintf("%s=%.3g", sp.gnames[j], g[j]) for j in 1:ng), " "))
            flush(stdout)
        end
    end
    G
end

t = @elapsed Gs = fetch.([Threads.@spawn geweke_chain(SEED + c) for c in 1:4])
println(@sprintf("n = %d, %d chains × %d iterations in %.1f min; x ranges grown beyond the Poisson bulk %d times",
                 design.n, 4, ITERS, t / 60, CELL_EXTENDED[]))
println(@sprintf("x ranges capped at %d: %d times (worst edge gap %.1f nats; ≤ −%.0f means no mass lost)",
                 CELL_XMAX, CELL_CAPPED[], CELL_CAP_GAP[], PRUNE))

function batch_mean_se(xs::Vector{Vector{Float64}}; nb = 40)
    ms = Float64[]
    for x in xs
        L = length(x) ÷ nb
        append!(ms, [mean(x[(1 + (b - 1) * L):(b * L)]) for b in 1:nb])
    end
    mean(ms), std(ms) / sqrt(length(ms))
end

# MC SE from the effective sample size (MCMCChains, pooled over chains): robust to the slow
# mixing of weakly identified parameters, for which batch means of 100 iterations are too short.
function ess_mean_se(xs::Vector{Vector{Float64}})
    A = reshape(reduce(hcat, xs), length(xs[1]), 1, length(xs))
    e = MCMCChains.ess(MCMCChains.Chains(A, [:u]))[:u, :ess]
    x = reduce(vcat, xs)
    mean(x), std(x) / sqrt(e), e
end

rows = NamedTuple[]
for j in 1:ng
    d = sp.gdists[j]
    U = [cdf.(d, G[:, j]) for G in Gs]
    m1, s1, ess1 = ess_mean_se(U)
    m2, s2, _ = ess_mean_se([u .^ 2 for u in U])
    push!(rows, (parameter = sp.gnames[j], prior = string(d), mean_u = m1, z_mean = (m1 - 0.5) / s1,
                 mean_u2 = m2, z_u2 = (m2 - 1 / 3) / s2, ess = ess1))
    @printf "%-6s E[u] %.3f (z %+5.2f)   E[u²] %.3f (z %+5.2f)   ESS %6.0f\n" sp.gnames[j] m1 (m1 - 0.5) / s1 m2 (m2 - 1 / 3) / s2 ess1
end
df = DataFrame(rows)
zmax = maximum(abs, vcat(df.z_mean, df.z_u2))
println(@sprintf("max |z| over %d tests: %.2f  →  %s", 2ng, zmax, zmax > 4 ? "FAIL" : "pass"))
mkpath(joinpath(@__DIR__, "..", "results", "validation"))
write_results(joinpath(@__DIR__, "..", "results", "validation", "geweke_seqrecall.csv"), df; seed = SEED,
              config = Dict(:n => design.n, :iterations => ITERS, :burn => BURN, :chains => 4, :zmax => zmax))
