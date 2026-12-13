#!/usr/bin/env julia
# test/test_member_receivers_live.jl — member functions of different classes
# renamed to one Julia name, built, wrapped and called (2026-12-12).
#
# `[wrap.rename]` gives several functions one name, and they become methods
# told apart by their argument types. A member's object was `this::Any`, so
# the members of different classes renamed to one name were one signature:
# the dedup kept the last, and it ran on the other classes' objects (the
# Hub's Boost.Multiprecision, `get_value(A(1)) == 101` in its reproduction).
# Now each member's receiver is its class's object where members of other
# classes share the name (`_receiver_collision_groups`).
#
# The fixture's `mr::Alpha`, `mr::Beta`, `mr::Held` (not plain data) and
# `mr::Gadget` (a factory class) each have a `get`; `mr::Delta : Alpha` has
# its own, `mr::Gamma : Alpha` none. The TOML renames each operation onto one
# name: `get` (`noexcept`, a plain call), `scaled` (a thunk) and `twice` (a
# class returned by value). Each class answers in its own range, so a value
# says which class's member ran; the probe calls them in a child with each
# kind of object a caller holds.
#
# Negative check: make `_receiver_collision_groups` return no group and wrap
# again: one `get_value` is left, and the probe's "each class its own member"
# fails (an Alpha answered by another class's member).

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const MRL_DIR = joinpath(@__DIR__, "member_receivers_test")

if requires("member functions of different classes under one name, live", :libJLCS, :clangxx)
@testset "member functions of different classes under one name, live" begin
    toml_path = joinpath(MRL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "mr"
    root = "$(escape_string(MRL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(MRL_DIR, "src", "shapes.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [wrap.rename]
    "mr_*_get" = "get_value"
    "Gadget_get" = "get_value"
    "mr_*_scaled" = "scaled_by"
    "mr_*_twice" = "twice"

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
    heads(name) = sort!([String(m.captures[1]) for m in
                         eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)])

    @testset "one method per class, each taking its class's object" begin
        h = heads("get_value")
        @test length(h) == 5                        # Alpha, Beta, Delta, Held, Gadget
        for cls in ("Alpha", "Beta", "Delta", "Held", "Gadget")
            @test (cls, count(x -> startswith(x, "this::Union{Ptr{$cls}, Ref{$cls}"), h)) == (cls, 1)
        end
        # Alpha's object position takes what begins with an Alpha
        ha = only(filter(x -> startswith(x, "this::Union{Ptr{Alpha}"), h))
        @test occursin("Ptr{Gamma}", ha) && occursin("Ref{Gamma}", ha) && occursin("Ptr{Delta}", ha)
        # the owning types: `Managed`, a held object, the factory struct
        hh = only(filter(x -> startswith(x, "this::Union{Ptr{Held}"), h))
        @test occursin("ManagedHeld", hh) && occursin("RepliBuild.CxxObjects.Owned{Held}", hh)
        @test occursin("Gadget}", only(filter(x -> startswith(x, "this::Union{Ptr{Gadget}"), h)))
        @test length(heads("scaled_by")) == 3       # Alpha, Beta, Held
        @test length(heads("twice")) == 2           # Alpha, Beta
        # `get` is the plain call here, `scaled` and `twice` the thunks
        @test occursin(r"function get_value\(this::Union\{Ptr\{Alpha\}[^\n]*\n\s*ccall\(", code)
        @test occursin(r"function scaled_by\(this::Union\{Ptr\{Alpha\}[^\n]*\n[^\n]*\n[^\n]*JITManager\.invoke\(", code)
        # the factory class's method proxy hands the member the object itself
        @test occursin(r"\nget\(obj::Gadget\) = GC\.@preserve obj get_value\(obj\)\n", code)
    end

    @testset "nothing is defined twice, nothing refused" begin
        @test allunique(RepliBuild.Wrapper._method_sig_keys(code))
        @test !occursin("FFI Safety Trap: cannot call 'get_value'", code)
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(MRL_DIR, "probe_member_receivers.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["each_class_its_own_member", "a_typed_pointer", "a_derived_object", "a_derived_member",
                 "managed_and_held", "a_factory_object", "a_thunk_with_an_argument", "a_class_returned_by_value",
                 "an_untyped_handle_is_refused"]
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end
end # requires
