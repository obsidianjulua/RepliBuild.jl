#!/usr/bin/env julia
# test/test_view_overloads_live.jl — overloads that take a view of characters
# at one position, built, wrapped and called (2026-12-31).
#
# `toml::parse(std::string_view, std::string_view)` beside `toml::parse(
# std::string_view, std::string&&)` took no Julia string for the document:
# each view gave way to the other, and `parse("a = 1", "x.toml")` was a
# `MethodError`. The rule, and Julia's dispatch before and after it, are
# test_view_overloads.jl; here each call is checked against the function C++
# calls for a `std::string` the caller holds, or, where a `const char*`
# overload took the string already, against that one.
#
# Negative check: make `Wrapper._views_taking_strings` return an empty Set:
# the first three probes and "a_member_beside_a_static" fail (`MethodError`).

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const VOL_DIR = joinpath(@__DIR__, "view_overloads_test")

if requires("overloads taking a view of characters, live", :libJLCS, :clangxx)
@testset "overloads taking a view of characters, live" begin
    toml_path = joinpath(VOL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "vo"
    root = "$(escape_string(VOL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    include_dirs = ["$(escape_string(joinpath(VOL_DIR, "src")))"]
    source_files = ["$(escape_string(joinpath(VOL_DIR, "src", "vo.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "1"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    r = run_isolated(`$(joinpath(VOL_DIR, "probe_views.jl")) $wrapper`; timeout = 900)
    v = probe_verdicts(r.output)
    (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
    cases = ["two_views_told_apart_by_the_second_argument", "a_view_beside_two_numbers", "other_text_no_call_can_reach_too",
             "a_c_string_that_took_the_string_keeps_it", "a_member_beside_a_static"]
    for c in cases
        @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
    end
    @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
end
end # requires
