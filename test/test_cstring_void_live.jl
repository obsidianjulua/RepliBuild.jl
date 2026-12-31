#!/usr/bin/env julia
# test/test_cstring_void_live.jl — what a `<name>_ptr` function returns (a
# `Cstring`), given to a `void*` parameter, in a C and in a C++ wrapper, built,
# wrapped and called (2026-12-31).
#
# `leveldb_free(leveldb_get_ptr(…))`, the C API's own way to free what it
# returned, was `MethodError: unsafe_convert(Ptr{Nothing}, ::Cstring)`.
#
# Negative check: `JITManager.void_pointer_arg(x::Cstring) = x` fails the first two
# cases of the C wrapper, and of the C++ one with the C testset taken out. Unit half: test_cstring_params.jl, test_tier2_pointer_args.jl.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CVL_DIR = joinpath(@__DIR__, "cstring_void_test")

function _cvl_run(language, source)
    # (A project of its own per language: both would write the same folders.)
    dir = mktempdir()
    cp(joinpath(CVL_DIR, "src"), joinpath(dir, "src"))
    toml_path = joinpath(dir, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "cv_$language"
    root = "$(escape_string(dir))"

    [compile]
    flags = ["-fPIC", "-I$(escape_string(joinpath(dir, "src")))"]
    source_files = ["$(escape_string(joinpath(dir, "src", source)))"]

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "$language"

    [wrap.varargs]
    cv_sum = [["Cint"]]

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    r = run_isolated(`$(joinpath(CVL_DIR, "probe_cstring_void.jl")) $wrapper`; timeout = 900)
    v = probe_verdicts(r.output)
    (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
    cases = ["given_back_as_in_c", "read_at_every_position", "what_passed_before"]
    for c in cases
        @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
    end
    @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    return read(wrapper, String)
end

if requires("a returned char* at a void*, live, C", :clang)
@testset "a returned char* at a void*, live, C" begin
    _cvl_run("c", "cv.c")
end
end # requires

if requires("a returned char* at a void*, live, C++", :libJLCS, :clangxx)
@testset "a returned char* at a void*, live, C++" begin
    code = _cvl_run("cpp", "cvpp.cpp")
    @test occursin("RepliBuild.JITManager.pointer_arg(Ptr{Cvoid}, p)", code)     # the thunk is there
end
end # requires
