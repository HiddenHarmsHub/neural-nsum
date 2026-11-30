# Network inputs: per-respondent features and set-level expert summaries.
#
# Legacy encoding: log(y + 1), with the K′ known prevalences appended to every
# respondent's row. Those appended values are constant within a design, so they
# carried no information. The design is now fixed per estimator. Instead,
# set-level expert summaries are concatenated after pooling. Among them is
# log n, which lets the posterior width adapt to the sample size. The legacy
# mean-pooled DeepSet had no input that varied with n.

"""
    encode(Y) -> Float32 matrix (K_total × n)

The per-respondent input to the DeepSet: log(1 + y_ik), with one column per
respondent.
"""
encode(Y::AbstractMatrix{<:Integer}) = permutedims(log1p.(Float32.(Y)))
encode(data::ARDData) = encode(data.Y)

"""Encode a vector of `ARDData`/count matrices as the `Vector{Matrix}` a DeepSet takes."""
encode_batch(datas::AbstractVector) = [encode(x) for x in datas]

"""
    ExpertSummaries(p_known)

A callable that maps an encoded data set Z (K_total × n, on the log1p scale)
to the vector
    [log n, mean log(1+d̂), sd log(1+d̂), log p̂_k (Killworth, k hidden), zero-fraction_k (k hidden)]
where d̂ is the Killworth degree. Its length is 3 + 2K.
"""
struct ExpertSummaries
    p_known::Vector{Float32}
end
ExpertSummaries(design::ARDDesign) = ExpertSummaries(Float32.(design.p_known))
Flux.@layer ExpertSummaries trainable=()

summary_dim(S::ExpertSummaries, Ktot::Int) = 3 + 2 * (Ktot - length(S.p_known))

function (S::ExpertSummaries)(Z::AbstractMatrix)
    Kk = length(S.p_known)
    Y = expm1.(Z)                                  # back to counts (Float32)
    n = size(Y, 2)
    d̂ = vec(sum(Y[1:Kk, :]; dims = 1)) ./ sum(S.p_known)
    ld = log1p.(d̂)
    Yh = Y[(Kk + 1):end, :]
    logp̂ = log.((vec(sum(Yh; dims = 2)) .+ 0.5f0) ./ (sum(d̂) + 1f0))
    zf = vec(mean(Yh .< 0.5f0; dims = 2))
    Float32.(vcat(log(Float32(n)), mean(ld), std(ld), logp̂, zf))
end
