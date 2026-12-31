#!/usr/bin/env julia
# test/test_surface_bases_live.jl — a library wrapped with
# `[wrap] surface_types_only = true` whose classes have bases no signature
# names, built, wrapped and called (2026-12-31).
#
# The base was dropped: `Item`'s inherited `w` was eight bytes of padding, and
# `Item` by value (16 bytes, in two registers) an ABI trap. The record a
# `std::vector<sfb::Pt<long>>` or a `std::shared_ptr<sfb::Held>` holds was
# dropped the same way, being named only inside a spelling that is no key.
# The walk's unit half is test_surface_bases.jl.
#
# Negative check: delete the `base_classes` loop of `_surface_type_keys_impl`,
# or make `_surface_inner_spellings` return `String[]`.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const _SBL_DIR = joinpath(@__DIR__, "surface_bases_test")

if requires("surface_types_only and base classes, live", :libJLCS, :clangxx)
@testset "surface_types_only and base classes, live" begin
    toml = joinpath(_SBL_DIR, "replibuild.toml")
    write(toml, """
    [project]
    name = "surface_bases"
    root = "."

    [compile]
    source_files = ["src/sfb.cpp"]
    include_dirs = ["src"]
    flags = ["-O1", "-fPIC", "-std=c++17", "-fstandalone-debug"]

    [wrap]
    language = "cpp"
    surface_types_only = true

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml)
    wrapper = RepliBuild.wrap(toml)
    @test isfile(wrapper)
    r = run_isolated(`$(joinpath(_SBL_DIR, "probe_surface_bases.jl")) $wrapper`; timeout = 900)
    v = probe_verdicts(r.output)
    (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
    cases = ["item_fields", "item_returned", "item_by_value", "item_by_reference", "item_made_in_julia",
             "leaf_chain", "tagged_by_value", "virtual_base", "vector_of_template", "smart_pointer_member",
             "unused_dropped"]
    for c in cases
        @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
    end
    @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
end
end # requires
