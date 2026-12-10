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
    write_results(path, df)

Writes `df` as CSV to `path`, creating the directory if needed.
"""
function write_results(path::AbstractString, df)
    mkpath(dirname(path))
    CSV.write(path, df)
    path
end
