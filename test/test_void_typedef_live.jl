#!/usr/bin/env julia
# test/test_void_typedef_live.jl — functions whose return type is a typedef of
# `void`, built, wrapped and called (2026-12-12).
#
# DWARF writes `typedef void nothing;`, an alias template of `void`,
# `std::void_t<…>` and the SFINAE return `enable_if<cond, void>::type` as a
# DW_TAG_typedef with no DW_AT_type. The parser answered such a typedef with its
# own name, so each of these functions read as returning an unknown record
# (`type`, `nothing`, `void_t<int, long>`) and the wrapper refused it with an
# ABI trap: 77 functions of Boost.Multiprecision. A typedef of nothing is now
# `void`, as a pointer or qualifier DIE with no type already was.
#
# The fixture has every shape (a typedef, a typedef of one, a `const` one, a
# typedef of `const void`, an alias template, `std::void_t`, `enable_if` on a
# function template and on a member), a pointer to a typedef of void, and the
# same idiom naming `int` as the control. The probe calls each from a child.
#
# Negative check: make `resolve_type`'s typedef branch answer the typedef's
# name again when it has no target: eight of the eleven cases fail (all but
# `the_control`, `a_pointer_to_a_typedef_of_void` and
# `a_typedef_of_const_void`, whose `const` DIE has no target either), and so
# do the metadata testsets.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const VTL_DIR = joinpath(@__DIR__, "void_typedef_test")

if requires("functions returning a typedef of void, live", :libJLCS, :clangxx)
@testset "functions returning a typedef of void, live" begin
    toml_path = joinpath(VTL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "vt"
    root = "$(escape_string(VTL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O1"]
    source_files = ["$(escape_string(joinpath(VTL_DIR, "src", "vt.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(VTL_DIR, "src")))"]

    [link]
    enable_lto = false
    optimization_level = "1"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"
    shim_headers = ["vt.hpp"]

    [types]
    strictness = "warn"
    allow_unknown_structs = true
    instantiate = ["vt::store<int>", "vt::twice<int>"]

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    by_name = Dict{String,Any}()
    for f in meta["functions"]
        by_name[String(f["name"])] = f
    end

    void_fns = ["store_plain", "store_tt", "store_cq", "store_cv", "store_alias", "store_voidt",
                "store<int>", "set", "add"]

    @testset "the metadata says void, as for a plain void function" begin
        plain = by_name["box_delete"]["return_type"]
        @test (plain["c_type"], plain["julia_type"]) == ("void", "Cvoid")
        checked = 0
        for n in void_fns
            @test (n, haskey(by_name, n)) == (n, true)
            haskey(by_name, n) || continue
            r = by_name[n]["return_type"]
            @test (n, r["c_type"], r["julia_type"], r["size"]) == (n, "void", "Cvoid", plain["size"])
            checked += 1
        end
        @test checked == length(void_fns)
        @test by_name["twice<int>"]["return_type"]["c_type"] == "int"
        q = only(by_name["is_set"]["parameters"])
        @test (q["c_type"], q["julia_type"]) == ("void*", "Ptr{Cvoid}")
        @test by_name["pass_through"]["return_type"]["c_type"] == "void*"
    end

    @testset "no function is refused" begin
        @test !occursin("ABI Safety Trap", code)
        @test !occursin(r"returns `(?:type|nothing|nothing2|cnothing|alias_void<int>|void_t<int, long>)` by value", code)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(VTL_DIR, "probe_void.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["a_typedef_of_void", "a_typedef_of_a_typedef", "a_const_qualified_typedef",
                 "a_typedef_of_const_void", "an_alias_template", "std_void_t", "enable_if_on_a_template",
                 "enable_if_on_a_member", "a_typedef_on_a_member", "a_pointer_to_a_typedef_of_void",
                 "the_control"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
