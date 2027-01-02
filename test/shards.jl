# test/shards.jl — cut a selection of jobs into n parts (`run.jl --shard=k/n`),
# so that CI runs the dev suite as several shorter jobs.
#
# What a part is made of. A job and the jobs it runs `after` (test/suites.jl)
# stay together, so a fixture is built once, in the part that reads it, and no
# part needs a job of another. Everything else is cut by two rules:
#
#   - The long jobs, those `SHARD_SECONDS` lists, are dealt longest first, each
#     to the part with the least so far. They are most of the suite's time.
#   - Every other job goes where a hash of its name puts it. So a new test file
#     moves no other file, and needs no entry here.
#
# The result depends on the names alone: not on the order of the list, the
# machine or the Julia release (`Base.hash` differs between releases).
#
# SHARD_SECONDS is a list of the long jobs and not of the suite: about how long
# each takes in CI, the mean over the cells of one run on main, to ten seconds.
# It only balances the parts. A wrong or missing number makes one part longer
# and never leaves a test out. When the parts of a cell drift apart, write it
# again from a finished run on main:
#
#     gh run view <run id> --log > ci.log
#     julia test/tools/shard_seconds.jl ci.log

const SHARD_SECONDS = Dict{String,Int}(
    "test_graph_mode_live.jl" => 390,
    "test_rebuild_keeps_live.jl" => 360,
    "test_single_load_live.jl" => 310,
    "test_hub_sweep_live.jl" => 310,
    "test_value_elements_live.jl" => 260,
    "test_rust_wrap_live.jl" => 220,
    "test_byvalue_class_live.jl" => 190,
    "test_unemitted_copy_live.jl" => 180,
    "fixture:c_test" => 180,
    "fixture:stress_test" => 130,
    "test_bundled_linker_live.jl" => 120,
    "test_defining_headers_live.jl" => 90,
    "test_graph_run_tree_live.jl" => 90,
    "test_build_markers_live.jl" => 90,
    "test_containers_live.jl" => 90,
    "test_cross_library_types_live.jl" => 80,
    "test_blocking_live.jl" => 80,
    "test_rust_build_live.jl" => 60,
    "test_text_positions_live.jl" => 50,
    "test_uncopyable_live.jl" => 50,
    "test_variant_value_live.jl" => 50,
    "test_graph_types_live.jl" => 50,
    "test_stdarray_live.jl" => 50,
    "test_members_live.jl" => 50,
    "test_exception_objects_live.jl" => 40,
    "test_pointed_containers_live.jl" => 40,
    "test_aot_thunks.jl" => 40,
    "test_graph_units_live.jl" => 40,
)

# A job with no entry, where it is in one group with a job that has one.
const SHARD_DEFAULT_SECONDS = 10

"FNV-1a over the bytes of `s`, its upper half: one number on every host and Julia."
function name_hash(s::AbstractString)
    h = 0xcbf29ce484222325
    for b in codeunits(String(s))
        h = (h ⊻ UInt64(b)) * 0x00000100000001b3
    end
    return h >> 32
end

"The ids of `jobs` in groups that must share a part: a job and what it runs `after`."
function job_groups(jobs)
    leader = Dict{String,String}(j.id => j.id for j in jobs)
    function find(id)
        while leader[id] != id
            id = leader[id]
        end
        return id
    end
    # A job named in `after` and not selected (`--no-deps`) binds nothing.
    for j in jobs, d in j.after
        haskey(leader, d) || continue
        a, b = minmax(find(j.id), find(d))
        leader[b] = a
    end
    groups = Dict{String,Vector{String}}()
    for id in keys(leader)
        push!(get!(() -> String[], groups, find(id)), id)
    end
    return sort!([sort!(g) for g in values(groups)]; by = first)
end

"""
    shard_of(jobs, n) -> Dict(id => part in 1:n)

Which of `n` parts each job is in (the rules are at the top of this file).
"""
function shard_of(jobs, n::Int)
    part = Dict{String,Int}()
    long = Tuple{Int,Vector{String}}[]
    for g in job_groups(jobs)
        if any(id -> haskey(SHARD_SECONDS, id), g)
            push!(long, (sum(id -> get(SHARD_SECONDS, id, SHARD_DEFAULT_SECONDS), g), g))
        else
            foreach(id -> part[id] = Int(name_hash(first(g)) % n) + 1, g)
        end
    end
    load = zeros(Int, n)
    for (seconds, g) in sort!(long; by = x -> (-x[1], first(x[2])))
        k = argmin(load)                  # the first of equals
        load[k] += seconds
        foreach(id -> part[id] = k, g)
    end
    return part
end

"The jobs of part `k` of `n`, in the order they were given."
function shard_jobs(jobs, k::Int, n::Int)
    part = shard_of(jobs, n)
    return [j for j in jobs if part[j.id] == k]
end
