# Provenance for results files.

"""The current git commit (short hash), with a "-dirty" suffix if the tree has uncommitted changes."""
function git_commit(dir::AbstractString = pkgdir(@__MODULE__))
    try
        h = readchomp(`git -C $dir rev-parse --short HEAD`)
        dirty = !isempty(readchomp(`git -C $dir status --porcelain --untracked-files=no`))
        dirty ? h * "-dirty" : h
    catch
        "unknown"
    end
end

"""A Dict recording the commit, the Julia version, the thread count and the time."""
provenance(; extra...) = Dict{String, Any}(
    "commit" => git_commit(), "julia" => string(VERSION),
    "threads" => Threads.nthreads(), "time" => string(now()),
    (string(k) => v for (k, v) in extra)...)

"""
    write_results(path, df; seed, config = Dict())

Writes `df` as CSV to `path`, with a `path * ".meta.toml"` sidecar that holds
the provenance, the seed and the config.
"""
function write_results(path::AbstractString, df; seed = nothing, config = Dict())
    mkpath(dirname(path))
    CSV.write(path, df)
    meta = provenance(; seed = isnothing(seed) ? "none" : seed)
    meta["config"] = Dict(string(k) => (v isa Number || v isa AbstractString || v isa Bool ? v : string(v))
                          for (k, v) in config)
    open(path * ".meta.toml", "w") do io
        TOML.print(io, meta)
    end
    path
end
