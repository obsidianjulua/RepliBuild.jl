#!/usr/bin/env julia
# test/test_real_params_live.jl — C++ `double` and `float` parameters given
# Julia's other real numbers, built, wrapped and called (2026-12-25).
#
# `rp_half(3)` was a `MethodError`. The fixture's functions are called with
# integers, rationals, `Float16` to `BigFloat` and `pi`, through a plain call and
# through a thunk, each value checked in C++'s own arithmetic; and beside every
# kind of overload, each of which returns a number that says it ran. The dispatch
# alone, before and after, is unit's test_real_params.jl.
#
# Negative check: make `Wrapper._real_levels` ignore `:number` and wrap again:
# "beside_what_takes_numbers" fails (an integer at the enum goes to the `double`).

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const RPL_DIR = joinpath(@__DIR__, "real_params_test")

if requires("a double or float given another real number, live", :libJLCS, :clangxx)
@testset "a double or float given another real number, live" begin
    toml_path = joinpath(RPL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "rp"
    root = "$(escape_string(RPL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-I$(escape_string(joinpath(RPL_DIR, "src")))"]
    source_files = ["$(escape_string(joinpath(RPL_DIR, "src", "rp.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [wrap.varargs]
    add_all = [["Cdouble"]]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)

    @testset "both ways of calling are there" begin
        @test occursin(r"function rp_half\(x::Base\.Real\)::Cdouble\n\s+x_c = Cdouble\(x\)\n\s+return ccall\(", code)
        @test occursin(r"function rp_mixed\(a::Base\.Real, b::Base\.Real, c::Integer\)", code)
        @test occursin("_mlir_ciface__ZN2rp5mixedEdfi_thunk\", Cdouble, Cdouble(a), Cfloat(b), Cint(c))", code)
        @test allunique(RepliBuild.Wrapper._method_sig_keys(code))
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(RPL_DIR, "probe_real_params.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["plain_call", "through_a_thunk", "not_a_real_number", "beside_an_integer", "beside_the_other_floating_type",
                 "beside_a_bool", "beside_what_takes_no_number", "beside_what_takes_numbers", "told_apart_by_another_argument",
                 "made_with_new", "a_factory_class", "a_variadic_function"]
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end
end # requires
