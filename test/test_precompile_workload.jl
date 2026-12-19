# test_precompile_workload.jl — the precompile workload still does its work.
#
# src/PrecompileWorkload.jl runs the Julia half of a wrapper's load on
# vendored metadata while the package precompiles, so that a process loading a
# C++ wrapper does not compile that half again (about 9 s on Julia 1.13 and 3 s
# on 1.14 before it, 2026-12-19). The workload swallows its own errors, because
# it must never fail a precompile. So nothing at precompile time says when the
# vendored metadata has fallen behind the generator and the workload has
# stopped generating anything: this file does.
#
# No toolchain: the workload needs none, which is the point of it.

using Test
using RepliBuild

@testset "the wrapper-load workload generates thunks from its vendored metadata" begin
    dir = RepliBuild._WORKLOAD_DIR
    sets = RepliBuild._WORKLOAD_SETS
    @test !isempty(sets)

    for set in sets
        metadata_path = joinpath(dir, set * ".metadata.json")
        manifest_path = joinpath(dir, set * ".manifest.json")
        @test isfile(metadata_path) && isfile(manifest_path)
        (isfile(metadata_path) && isfile(manifest_path)) || continue
        # Vendored from a fixture's build: no machine path travels with it.
        for path in (metadata_path, manifest_path)
            @test (basename(path), occursin(r"/(home|Users)/", read(path, String))) == (basename(path), false)
        end
        metadata = RepliBuild._read_json(metadata_path)
        manifest = RepliBuild._read_json(manifest_path)
        @test !isempty(get(metadata, "functions", []))
        @test !isempty(get(manifest, "function_thunks", []))
    end

    # It runs to the end (an error here is what precompilation would swallow)
    # and writes a thunk module, not a header.
    written = RepliBuild._wrapper_load_workload()
    @test written > 10_000

    # The control: the same code on a set with nothing to generate writes next
    # to nothing, so the number above measures thunks.
    mktempdir() do empty
        for set in sets
            write(joinpath(empty, set * ".metadata.json"), "{\"functions\":[]}\n")
            write(joinpath(empty, set * ".manifest.json"), "{\"function_thunks\":[]}\n")
        end
        @test RepliBuild._wrapper_load_workload(empty) < written ÷ 10
    end
end
