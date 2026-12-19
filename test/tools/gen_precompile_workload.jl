# gen_precompile_workload.jl — vendor a built fixture's metadata as the
# precompile workload's input (src/precompile/<set>.metadata.json and
# <set>.manifest.json; src/PrecompileWorkload.jl reads them).
#
#   julia --project=. test/tools/gen_precompile_workload.jl [fixture] [set]
#
# Defaults: fixture `stress_test` (classes, virtual methods, records by value,
# ownership), set `stress`. The fixture must be built and wrapped first
# (`julia --project=. test/support/fixture.jl stress_test`). Hand-run: re-run
# it when the metadata's format moves and test_precompile_workload.jl says the
# vendored set no longer generates.
#
# The files are written with sorted keys, so they do not follow a Julia
# release's Dict order, and with the fixture's absolute path replaced: no
# machine path travels into src/. A set with no functions, no thunks, or a
# path under a home directory left in it is refused, never written.

using JSON

const ROOT = dirname(dirname(@__DIR__))
fixture = get(ARGS, 1, "stress_test")
set = get(ARGS, 2, "stress")
built = joinpath(ROOT, "test", fixture, "julia")
out = joinpath(ROOT, "src", "precompile")

canonical(io::IO, x::AbstractDict) = begin
    print(io, '{')
    for (i, k) in enumerate(sort!(collect(keys(x)); by = string))
        i > 1 && print(io, ',')
        print(io, JSON.json(string(k)), ':')
        canonical(io, x[k])
    end
    print(io, '}')
end
canonical(io::IO, x::AbstractVector) = begin
    print(io, '[')
    for (i, v) in enumerate(x)
        i > 1 && print(io, ',')
        canonical(io, v)
    end
    print(io, ']')
end
canonical(io::IO, x) = print(io, JSON.json(x))

function vendored(name::AbstractString)
    path = joinpath(built, name)
    isfile(path) || error("$(path) is missing: build and wrap the fixture first " *
                          "(julia --project=. test/support/fixture.jl $(fixture))")
    text = replace(read(path, String), joinpath(ROOT, "test", fixture) => "/workload")
    occursin(r"/(home|Users)/", text) &&
        error("$(name) of $(fixture) still names a path under a home directory after scrubbing")
    return JSON.parse(text; dicttype = Dict{String, Any})
end

metadata = vendored("compilation_metadata.json")
manifest = vendored("thunk_manifest.json")
isempty(get(metadata, "functions", [])) && error("$(fixture)'s metadata has no functions: nothing to vendor")
isempty(get(manifest, "function_thunks", [])) && error("$(fixture)'s manifest lists no thunks: nothing to vendor")

mkpath(out)
for (kind, data) in (("metadata", metadata), ("manifest", manifest))
    path = joinpath(out, "$(set).$(kind).json")
    open(path, "w") do io
        canonical(io, data)
        println(io)
    end
    println("wrote ", relpath(path, ROOT), " (", round(filesize(path) / 1024; digits = 1), " KB)")
end
println(length(metadata["functions"]), " functions, ", length(manifest["function_thunks"]), " thunks; ",
        "list the set in `_WORKLOAD_SETS` of src/PrecompileWorkload.jl if it is new")
