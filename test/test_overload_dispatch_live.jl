#!/usr/bin/env julia
# test/test_overload_dispatch_live.jl — overloads of one name, built, wrapped
# and called, each call checked against the function C++ calls (2026-12-11).
#
# Two shapes from the Hub, each a call that ran another C++ function with no
# error:
#   * a member function beside a static of one name taking a `std::string`
#     where the member takes its object (POCO's `RegularExpression::match`):
#     the string's spelling also took an untyped pointer, more specifically
#     than the member's `::Any` receiver, so an object made with
#     `Libc.malloc` went to the static and was read as a `std::string`;
#   * two overloads taking different containers (tinygltf's `Value(const
#     Array&)` beside `Value(const Object&)`): both were `::Any`, one was kept,
#     and a `std::map` was read as a `std::vector`. Since containers are Julia
#     values (2026-12-23) a dictionary and a vector each reach their own; what
#     is a value of both (an untyped pointer), and two containers that are one
#     Julia type (`std::vector<Node>` beside `std::deque<Node>`), call neither.
#
# And one call that was an error (2026-12-19): a `const char*` overload and a
# `std::string` overload at one position, beside an enum overload that types
# the `const char*` position strictly (jsoncpp's `Value(const char*)`,
# `Value(const String&)` and `Value(ValueType)`): `Table(this, "x")` was a
# `MethodError`, an ambiguity, and a string now goes to the `std::string`
# overload (`_string_beside_char_pointer`). Where something else tells the two
# apart (`pick(const char*, int)` beside `pick(const std::string&, double)`)
# nothing moves.
#
# Negative checks: in `Wrapper._receiver_overload_positions` return an empty
# Dict and wrap again: "untyped_handle_reaches_the_member" fails (101 comes
# back 200, the static's answer). Make `Wrapper._crossings_differ` return
# `false`: "containers_julia_cannot_tell_apart_call_neither" fails (one of the
# two `tally` takes the other's container). Make
# `Wrapper._container_overlap_stubs` return no stub: the same case fails (the
# null pointer kills the child in `std::vector::size`). Make `Wrapper._string_beside_char_pointer` return an
# empty list without changing its argument and wrap again:
# "string_beside_char_pointer" and "a_kept_string_is_refused_not_ambiguous"
# fail (a `MethodError`, ambiguous).

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const ODL_DIR = joinpath(@__DIR__, "overload_dispatch_test")

if requires("overloads of one name, live", :libJLCS, :clangxx)
@testset "overloads of one name, live" begin
    toml_path = joinpath(ODL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "od"
    root = "$(escape_string(ODL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O1", "-fstandalone-debug"]
    include_dirs = ["$(escape_string(joinpath(ODL_DIR, "src")))"]
    source_files = ["$(escape_string(joinpath(ODL_DIR, "src", "od.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "1"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [wrap.rename]
    "_ZN2od8count_ofERKSt3map*" = "od_count_of_object"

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
    heads(name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)])

    @testset "the static's string takes no untyped pointer where the member's object goes" begin
        h = heads("od_Matcher_match")
        @test length(h) == 4
        statics = filter(s -> !startswith(s, "this::"), h)
        members = filter(s -> startswith(s, "this::Any, "), h)
        @test length(statics) == 2 && length(members) == 2
        # the first argument: a string, or a `CppString`, and no `Ptr{Cvoid}`
        @test all(s -> startswith(s, "subject::Union{AbstractString, RepliBuild.STLWrappers.CppString}, "), statics)
        # every other `std::string` position is what it was
        @test all(s -> occursin("Ptr{Cvoid}", s), h)
    end

    @testset "containers told apart by their Julia values, and what is a value of both" begin
        h = heads("od_size_of")
        @test length(h) == 3
        @test count(s -> occursin("AbstractDict{", s), h) == 1 && count(s -> occursin("AbstractVector{", s), h) == 1
        # What both take, and nothing else, is the refusal.
        @test count(==("arg1::Ptr{Cvoid}"), h) == 1
        @test occursin("FFI Safety Trap: cannot call 'od_size_of'", code)
    end

    @testset "two containers Julia cannot tell apart: neither is bound" begin
        @test heads("od_tally") == ["arg1::Any"]
        @test occursin("FFI Safety Trap: cannot call 'od_tally'", code)
        @test length(heads("od_count_of")) == 1 && length(heads("od_count_of_object")) == 1
        @test !occursin("cannot call 'od_count_of'", code)
        @test allunique(RepliBuild.Wrapper._method_sig_keys(code))
    end

    @testset "a const char* overload takes no string beside a std::string one" begin
        BYTES = RepliBuild.Wrapper._CHAR_POINTER_BYTES
        CU = RepliBuild.Wrapper._CHAR_POINTER_UNION
        STD = RepliBuild.Wrapper._STD_STRING_PARAM
        # The argument types of each method (the names are DWARF's).
        types(name) = sort!([join((strip(last(split(a, "::"; limit = 2))) for a in RepliBuild.Wrapper._split_toplevel_commas(h)), ", ")
                             for h in heads(name)])
        # Beside an enum overload: the const char* one takes bytes, not a string.
        @test types("od_Table_Table") == sort!(["Any, Kind", "Any, $BYTES", "Any, $STD"])
        @test types("_rb_new_Table") == sort!(["Kind", BYTES, STD])
        @test types("od_Table_put") == sort!(["Any, Kind", "Any, $BYTES", "Any, $STD"])
        @test types("od_Keeper_hold") == sort!(["Any, Kind", "Any, $BYTES", "Any, $STD"])
        # With nothing beside them the const char* position is untyped, as before.
        @test types("od_Label_Label") == sort!(["Any, Any", "Any, $STD"])
        # Told apart by the second argument: the const char* one keeps strings.
        @test types("od_pick") == sort!(["Kind, Integer", "$CU, Integer", "$STD, $(RepliBuild.Wrapper._REAL_PARAMS[:noninteger])"])
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(ODL_DIR, "probe_overload_dispatch.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["untyped_handle_reaches_the_member", "typed_pointer_reaches_the_member",
                 "held_object_reaches_the_member", "julia_string_reaches_the_static",
                 "each_container_reaches_its_own", "containers_julia_cannot_tell_apart_call_neither", "a_name_of_its_own_calls_it",
                 "string_beside_char_pointer", "without_an_enum_nothing_changes",
                 "a_kept_string_is_refused_not_ambiguous", "told_apart_by_another_position"]
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end
end # requires
