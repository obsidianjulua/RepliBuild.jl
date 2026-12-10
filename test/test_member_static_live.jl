#!/usr/bin/env julia
# test/test_member_static_live.jl — a member function beside a static member
# function of the same name, built, wrapped and called (2026-12-10).
#
# To Julia each is a function of one argument: the object, or what the static
# takes. Both were `name(::Any)`. Where they returned the same kind of thing
# one was dropped and unreachable; where they did not (a class by value beside
# a C string, which brings a `_ptr` function) both were written and the whole
# wrapper was refused. ROOT's Core was refused for one such pair
# (`TDataType::GetTypeName`).
#
# The fixture's `ms::Field` has each kind of pair, and every function returns
# something that says which of the two ran; the probe calls them from compiled
# functions in a child.
#
# Negative check: put `continue` first in the receiver branch of
# `Wrapper._integer_width_overloads` and wrap again: the wrap is REFUSED
# ("defined more than once"), which is the failure this fixes.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const MSL_DIR = joinpath(@__DIR__, "member_static_test")

if requires("a member beside a static of one name, live", :libJLCS, :clangxx)
@testset "a member beside a static of one name, live" begin
    toml_path = joinpath(MSL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "ms"
    root = "$(escape_string(MSL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(MSL_DIR, "src", "field.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "0"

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
    wrapper = RepliBuild.wrap(toml_path)          # refused before the fix
    @test isfile(wrapper)

    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    symbols = Set{String}(String(f["mangled"]) for f in meta["functions"])
    heads(name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)])

    @testset "the library has both functions of each pair" begin
        for (member, static) in (("4nameEv", "4nameENS_4KindE"), ("4sizeEv", "4sizeENS_4KindE"),
                                 ("4rankEv", "4rankEPKNS_5OtherE"), ("4twinEv", "4twinEPS0_"),
                                 ("3rawEv", "3rawEPv"), ("6scaledEi", "6scaledENS_4KindEi"))
            @test (member, "_ZN2ms5Field" * member in symbols) == (member, true)
            @test (static, "_ZN2ms5Field" * static in symbols) == (static, true)
        end
    end

    @testset "told apart by the first argument: both are methods" begin
        @test heads("ms_Field_name") == ["k::Kind", "this::Any"]
        @test heads("ms_Field_name_ptr") == ["k::Kind"]
        @test heads("ms_Field_size") == ["k::Kind", "this::Any"]
        @test heads("ms_Field_scaled") == ["k::Kind, by::Integer", "this::Any, by::Integer"]
        r = heads("ms_Field_rank")
        @test length(r) == 2 && "this::Any" in r && any(h -> occursin("Ptr{Other}", h) && occursin("Ref{Other}", h), r)
    end

    @testset "one signature to Julia stays one method" begin
        @test heads("ms_Field_twin") == ["this::Any"] || heads("ms_Field_twin") == ["f::Any"]
        @test length(heads("ms_Field_raw")) == 1
    end

    @testset "nothing is defined twice" begin
        @test allunique(RepliBuild.Wrapper._method_sig_keys(code))
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(MSL_DIR, "probe_member_static.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["member_returns_object_static_returns_text", "both_return_an_int",
                 "static_takes_another_class", "a_second_argument", "one_signature_stays_one_method"]
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end
end # requires
