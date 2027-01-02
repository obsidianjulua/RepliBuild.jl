#!/usr/bin/env julia
# test/tools/shard_seconds.jl — the rows of SHARD_SECONDS (test/shards.jl) from
# the log of a finished CI run. Hand-run; needs nothing but Julia:
#
#     gh run view <run id> --log > ci.log      # a run of "Tier 2 (Linux)" on main
#     julia test/tools/shard_seconds.jl ci.log
#
# The runner prints one line per job, `ran <job> <time>`; a run on main has one
# per job and cell. Prints the mean of each job that takes LONG seconds or
# more, and on stderr the mean of the others (SHARD_DEFAULT_SECONDS).

const LONG = 40

function main(paths)
    isempty(paths) && error("shard_seconds.jl: name one or more log files (see the header)")
    times = Dict{String,Vector{Float64}}()
    for path in paths, line in eachline(path)
        m = match(r"\bran +((?:fixture:|test_|[a-z_]+/test_)\S+) +(?:(\d+)m)?([\d.]+)s\s*$", line)
        m === nothing && continue
        seconds = 60 * parse(Int, something(m[2], "0")) + parse(Float64, m[3])
        push!(get!(() -> Float64[], times, m[1]), seconds)
    end
    isempty(times) && error("shard_seconds.jl: no `ran <job> <time>` line in " * join(paths, ", "))
    mean(v) = sum(v) / length(v)
    means = sort!([(id, mean(v)) for (id, v) in times]; by = x -> (-x[2], x[1]))
    for (id, s) in means
        s >= LONG && println("    ", repr(id), " => ", 10 * round(Int, s / 10), ",")
    end
    short = [s for (_, s) in means if s < LONG]
    isempty(short) || println(stderr, "$(length(short)) shorter jobs, $(round(mean(short); digits = 1)) s on average")
end

main(ARGS)
