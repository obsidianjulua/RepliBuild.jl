# test_load_order.jl — RepliBuild loads whatever was loaded before it.
#
# On Julia 1.13, `Base.BinaryPlatforms.detect_libstdcxx_version` answers
# `nothing` once the module CompilerSupportLibraries_jll is loaded
# (JuliaLang/julia#63967), so the host platform a package sees then has no
# `libstdcxx_version` tag. Binutils_jll 2.47.1 compares the host platform it was
# precompiled with against the live one when it loads, and stops the load on
# that difference. RepliBuild imports Binutils_jll, so `using SparseArrays`
# (which loads that module) before `using RepliBuild` ended in an `InitError`
# on a fresh install. `Project.toml` keeps Binutils_jll at 2.47.0 or older
# until Julia is fixed; this file is what says when a dependency brings the
# failure back, on whichever Julia runs it.
#
# A child process, since the order of loading is the whole question. No
# toolchain.

using Test

@testset "RepliBuild loads after CompilerSupportLibraries_jll" begin
    code = """
        push!(LOAD_PATH, "@stdlib")
        using CompilerSupportLibraries_jll
        using RepliBuild
        print("LOADED")
        """
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || @info "the child's error output" text = String(take!(err))
    @test ok
    @test String(take!(out)) == "LOADED"
end
