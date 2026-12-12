# =============================================================================
# A held smart pointer where C++ wants the object it points at, live (2026-12-12)
#
# The rules of test_cxx_objects.jl ("an object held as bytes is no object of a
# type the wrapper lays out"), on a library: smart_pointee_test hands a class
# out behind `std::shared_ptr` and `std::unique_ptr`, as spdlog hands out its
# loggers and concurrencpp its executors. Given to the class's methods as
# `this`, or to a function taking a `Box*`, the held smart pointer was read as
# a `Box` (the Hub's concurrencpp: a wrong value, a hang, a crash). Built and
# wrapped here, and called from Julia in a child (probe_pointee.jl), against
# the values C++ gives for the same calls.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SPT_LIVE_DIR = joinpath(@__DIR__, "smart_pointee_test")

if requires("A held smart pointer where C++ wants the object, live", :libJLCS, :clangxx)
@testset "A held smart pointer where C++ wants the object, live" begin
    toml_path = joinpath(SPT_LIVE_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "smart_pointee"
    root = "$(escape_string(SPT_LIVE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(SPT_LIVE_DIR, "src", "pointee.cpp")))"]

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
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(SPT_LIVE_DIR, "probe_pointee.jl")) $wrapper`; timeout = 600)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["a_held_object_at_its_own_type", "the_smart_pointer_by_reference",
                 "a_managed_object_and_a_typed_pointer", "a_smart_pointer_is_no_box"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", keys(v)) == length(names)
    end
end
end # requires
