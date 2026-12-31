# =============================================================================
# `setproperties` on every record of a C wrapper, live (2026-12-31; the Hub's
# capstone, where it was a MethodError for 84 of 129 records)
#
# Builds test/record_setters_test as C and as C++ in a temporary copy, wraps it,
# and in a child changes a record of each kind and has C read it. The
# library-free half is test_record_setters.jl.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const RECORD_SETTERS_DIR = joinpath(@__DIR__, "record_setters_test")

function record_setters_check(lang)
    root = mktempdir()
    for f in ("lib.h", "lib.c", "lib.cpp")
        cp(joinpath(RECORD_SETTERS_DIR, f), joinpath(root, f))
    end
    toml = joinpath(root, "replibuild.toml")
    write(toml, """
    [project]
    name = "setters$lang"
    root = "$(escape_string(root))"

    [compile]
    flags = ["-fPIC", "-O2"]
    source_files = ["$(escape_string(joinpath(root, lang == "c" ? "lib.c" : "lib.cpp")))"]
    include_dirs = ["$(escape_string(root))"]

    [link]
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "$lang"

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml)
        RepliBuild.wrap(toml)
    end
    wrapper = joinpath(root, "julia", lang == "c" ? "Settersc.jl" : "Setterscpp.jl")
    @test isfile(wrapper)
    r = run_isolated(`$(joinpath(RECORD_SETTERS_DIR, "probe.jl")) $wrapper $lang`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    cases = ["a_struct_by_value", "converted_and_both_names", "the_records_that_had_one", "both_names_are_listed"]
    lang == "c" && push!(cases, "as_with_does")
    for n in cases
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
end

# One top-level testset, so a red C half does not hide the C++ half.
@testset "setproperties on every record, live" begin
    @testset "C" begin
        record_setters_check("c")
    end
    if requires("setproperties on every record, live: C++", :clangxx)
        @testset "C++" begin
            record_setters_check("cpp")
        end
    end
end
