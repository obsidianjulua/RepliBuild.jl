#!/usr/bin/env julia
# test/test_base_same_name_live.jl — a class named like its base in another
# namespace (`bsn::exception : std::exception`), built, wrapped and called
# (2026-12-11).
#
# DWARF names the base `exception`, the key of the class itself, and the
# class's `Managed` type was given the conversion to `Ptr{exception}` twice:
# the whole wrapper was refused ("defined more than once"; nlohmann json and
# tinygltf had no wrapper). The build now records the base's scope, and the
# generator takes no key for a base that is another type of its name
# (`_base_struct_key`). The fixture's `bsn::derived : bsn::base` keeps the
# conversion to its base, and the probe calls through it.
#
# Negative check: make `_base_struct_key` return `b` before the `other` test
# and wrap again: the wrap is REFUSED.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const BSNL_DIR = joinpath(@__DIR__, "base_same_name_test")

if requires("a base named like its class, live", :libJLCS, :clangxx)
@testset "a base named like its class, live" begin
    toml_path = joinpath(BSNL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "bsn"
    root = "$(escape_string(BSNL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    include_dirs = ["$(escape_string(joinpath(BSNL_DIR, "src")))"]
    source_files = ["$(escape_string(joinpath(BSNL_DIR, "src", "bsn.cpp")))"]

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
    wref = Ref("")
    out = mktemp() do path, io
        redirect_stdout(io) do
            wref[] = RepliBuild.wrap(toml_path)     # refused before the fix
        end
        close(io)
        read(path, String)
    end
    print(out)
    wrapper = wref[]
    @test isfile(wrapper)

    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    sd = meta["struct_definitions"]

    @testset "the build records where each base is declared" begin
        @test get(sd["exception"], "scope", nothing) == "bsn"
        @test [(b["type"], get(b, "scope", nothing)) for b in sd["exception"]["base_classes"]] == [("exception", "std")]
        @test [(b["type"], get(b, "scope", nothing)) for b in sd["derived"]["base_classes"]] == [("base", "bsn")]
    end

    @testset "one conversion each, and the wrap says which base has none" begin
        convs(m) = sort!([String(x.captures[1]) for x in
                          eachmatch(Regex("unsafe_convert\\(::Type\\{Ptr\\{([^}]+)\\}\\}, obj::$m\\)"), code)])
        @test convs("Managedexception") == ["Cvoid", "exception"]
        @test convs("Managedderived") == ["Cvoid", "base", "derived"]
        @test allunique(RepliBuild.Wrapper._method_sig_keys(code))
        @test occursin("derive from a base named like another type of this module", out)
        @test occursin("exception (base std::exception)", out)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(BSNL_DIR, "probe_base_same_name.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["class_named_like_its_base", "conversion_to_a_base_of_its_scope",
                 "no_conversion_to_the_other_exception"]
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end
end # requires
