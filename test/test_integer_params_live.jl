#!/usr/bin/env julia
# test/test_integer_params_live.jl — C++ `unsigned char`, `signed char` and
# `uint8_t` to `int64_t` parameters given any Julia integer, built, wrapped and
# called (2026-12-31).
#
# `ip_of_uchar(200)` was a `MethodError` in a C++ wrapper: a `u8vec4(255, 128, 0,
# 255)` took only `0xff`. Beside an overload that takes integers each keeps the
# calls it had. The dispatch alone, before and after, is unit's
# test_integer_params.jl.
#
# Negative check: `Wrapper._fixed_integer_positions` answering an empty Dict fails
# every case but "beside_an_int" and "beside_a_bool_or_an_enum".

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const IPL_DIR = joinpath(@__DIR__, "integer_params_test")

if requires("a fixed-width integer given any integer, live", :libJLCS, :clangxx)
@testset "a fixed-width integer given any integer, live" begin
    toml_path = joinpath(IPL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "ip"
    root = "$(escape_string(IPL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug", "-I$(escape_string(joinpath(IPL_DIR, "src")))"]
    source_files = ["$(escape_string(joinpath(IPL_DIR, "src", "ip.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [wrap.varargs]
    total = [["Cint"]]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    @test allunique(RepliBuild.Wrapper._method_sig_keys(read(wrapper, String)))

    r = run_isolated(`$(joinpath(IPL_DIR, "probe_integer_params.jl")) $wrapper`; timeout = 900)
    v = probe_verdicts(r.output)
    (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
    cases = ["a_character_type", "out_of_range", "every_width_through_a_thunk", "beside_an_int", "beside_a_bool_or_an_enum",
             "beside_what_takes_no_integer", "a_constructor", "a_variadic_function"]
    for c in cases
        @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
    end
    @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
end
end # requires
